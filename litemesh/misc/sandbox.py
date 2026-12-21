"""Shared sandbox lifecycle for the terminal Verifiers environments."""

from contextlib import asynccontextmanager

import verifiers.v1 as vf

from ..environment import MeshEnv
from ..mesh import Mesh
from ..storage import MemoryStore


class SandboxMesh(Mesh):
    """One reusable fleet connection, one sandbox session per task."""

    sandbox_type: type
    episode_type: type

    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config, store_factory=store_factory)
        self.clients = self.sandbox_type(config.podman_registry)

    @asynccontextmanager
    async def launch(self, task):
        async with (
            self.clients.session(task.data.row) as terminal,
            self.episode_type(
                terminal,
                self.config,
                store=self.store_factory(),
                budgets=self.config.budgets,
                prompts=self.prompts,
            ) as episode,
        ):
            await episode.create_agents(task)
            yield episode


class SandboxLifecycle(MeshEnv):
    """Record terminal verification results before the task container closes."""

    @property
    def podman(self):
        return self.mesh.clients

    async def record_result(self, task, episode, result, group_id):
        owner = result.get("submitted_by") or next(iter(episode.agents))
        episode.agents[owner].record_trace_info(
            "team",
            {
                **result,
                "terminal": episode.terminal.result(),
                "events": episode.recorder.snapshot(),
                "scheduling_group_id": group_id,
            },
        )

    async def finalize(self, task: vf.Task, episode: vf.Episode) -> None:
        root = next(t for t in episode.traces if "team" in t.info)
        terminal = root.info["team"]["terminal"]
        score = float(terminal["score"] or 0.0)
        for trace in episode.traces:
            exhausted = trace.stop_condition == "context_length"
            trace.record_reward(
                "success", score - self.config.context_exhaustion_penalty * exhausted
            )
            trace.record_metric("context_exhausted", float(exhausted))
            trace.record_metric("team_score", score)
            trace.record_metric("graded", float(terminal["graded"]))
            trace.record_metric("participant_count", float(len(episode.traces)))
