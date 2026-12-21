"""The environment owns shared resources and creates one live mesh per task."""

from abc import abstractmethod
from contextlib import AbstractAsyncContextManager

import verifiers.v1 as vf

from .mesh import Mesh
from .runner import Runner
from .storage import MemoryStore
from .verifiers import VerifiersTurns


class MeshEnv:
    """Combine with vf.Env[Config] so Verifiers can discover the concrete config."""

    trace_key: str | None = None

    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config)
        self.store_factory = store_factory

    @abstractmethod
    def create_mesh(self, task) -> AbstractAsyncContextManager[Mesh]:
        """Prepare the task and its initial agents, then close them on exit."""

    async def run(self, task: vf.Task, agents: vf.Agents) -> None:
        async with self.create_mesh(task) as mesh:
            model = VerifiersTurns(task, agents, self.config)
            await Runner(mesh, model, trace_key=self.trace_key).run()
            result = await mesh.result()
            await self.record_result(task, mesh, result, model.group_id)

    @abstractmethod
    async def record_result(self, task, mesh, result, group_id):
        """Record domain outcomes while the mesh and its resources are still open."""
