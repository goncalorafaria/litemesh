"""Shared sandbox lifecycle for the terminal Verifiers environments."""

from contextlib import asynccontextmanager

import verifiers.v1 as vf

from ..environment import MeshEnv
from ..storage import MemoryStore


class SandboxLifecycle(MeshEnv):
    """One reusable fleet connection, one sandbox session per task."""

    sandbox_type: type
    mesh_type: type

    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config, store_factory=store_factory)
        self.podman = self.sandbox_type(config.podman_registry)

    async def start(self):
        await self.podman.open()

    async def stop(self):
        await self.podman.close()

    @asynccontextmanager
    async def create_mesh(self, task):
        async with (
            self.podman.session(task.data.row) as terminal,
            self.mesh_type(
                terminal,
                self.config,
                store=self.store_factory(),
                budgets=self.config.budgets,
                prompts=self.prompts,
            ) as mesh,
        ):
            await mesh.create_agents(task)
            yield mesh

    async def record_result(self, task, mesh, result, group_id):
        owner = result.get("submitted_by") or next(iter(mesh.agents))
        mesh.agents[owner].record_trace_info(
            "team",
            {
                **result,
                "terminal": mesh.terminal.result(),
                "events": mesh.recorder.snapshot(),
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
