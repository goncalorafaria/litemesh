"""Reusable harness configuration and shared clients."""

from contextlib import asynccontextmanager

from .episode import MeshEpisode
from .storage import MemoryStore


class Mesh:
    """Open once, then run independent episodes concurrently on this mesh."""

    def __init__(
        self,
        config=None,
        *,
        store_factory=MemoryStore,
        plugins=(),
        budgets=None,
        termination=None,
        tool_schemas=None,
    ):
        self.config = config
        self.store_factory = store_factory
        self.clients = None
        self.plugins = tuple(plugins)
        self.budgets = budgets
        self.termination = termination
        self.tool_schemas = tool_schemas

    async def open(self):
        if self.clients is not None:
            await self.clients.open()

    async def close(self):
        if self.clients is not None:
            await self.clients.close()

    async def __aenter__(self):
        await self.open()
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        await self.close()

    @asynccontextmanager
    async def launch(self):
        """Create a tool-only episode. Task meshes also register their initial agents."""
        store = self.store_factory()
        async with MeshEpisode(
            plugins=[factory(store) for factory in self.plugins],
            store=store,
            budgets=self.budgets,
            termination=self.termination,
            tool_schemas=self.tool_schemas,
        ) as episode:
            yield episode
