"""Shared Verifiers rollout lifecycle for plugin meshes."""

from abc import abstractmethod

import verifiers.v1 as vf

from .mesh import Mesh
from .runner import Runner
from .storage import MemoryStore
from .verifiers import VerifiersTurns


class MeshEnv:
    """Combine with vf.Env[Config] so Verifiers can discover the concrete config."""

    mesh_type: type[Mesh]
    trace_key: str | None = None

    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config)
        self.mesh = self.mesh_type(config, store_factory=store_factory)

    async def start(self):
        await self.mesh.open()

    async def stop(self):
        await self.mesh.close()

    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        async with self.mesh.launch(task) as episode:
            model = VerifiersTurns(task, agents, self.config)
            await Runner(episode, model, trace_key=self.trace_key).run()
            result = await episode.result()
            await self.record_result(task, episode, result, model.group_id)

    @abstractmethod
    async def record_result(self, task, episode, result, group_id):
        """Record domain outcomes while the episode's resources are still open."""
