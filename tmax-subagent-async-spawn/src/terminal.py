"""Per-team command handles on an independent session of the shared Podman client."""

from contextlib import asynccontextmanager
from uuid import uuid4

from literegistry.coop.endpoints import wait_for_endpoint
from literegistry_podman_client import StreamingPodmanClient
from tmax_subagent_async.podman import TerminalCommands
from .inputs import registry_location
from .task_workspace import TaskWorkspace


class PodmanFleet:
    """Environment-owned connection shared by all task containers."""

    def __init__(self, locator):
        self.locator = locator
        self._started = False
        self.client = self._client(locator) if locator.startswith(("http://", "https://")) else None

    @staticmethod
    def _client(gateway):
        return StreamingPodmanClient(gateway, service="podman-native4", workdir="/app", request_timeout=600)

    async def gateway_url(self):
        if self.locator.startswith("head+"):
            # New fleets register the gateway directly alongside Redis in the head.
            try:
                endpoint = await wait_for_endpoint(
                    self.locator[5:], "gateway", timeout=5, healthcheck="http"
                )
                return endpoint.uri
            except TimeoutError:
                pass
        registry = await registry_location(self.locator)
        endpoint = await wait_for_endpoint(registry, "gateway", timeout=60, healthcheck="http")
        return endpoint.uri

    async def open(self):
        if self.client is None:
            self.client = self._client(await self.gateway_url())
        await self.client.open()
        self._started = True

    async def close(self):
        self._started = False
        if self.client is not None:
            await self.client.aclose()
            if not self.locator.startswith(("http://", "https://")):
                self.client = None

    @asynccontextmanager
    async def session(self, row):
        if not self._started:
            raise RuntimeError("Open the Podman fleet before starting a session")
        async with self.client.session(
            image=row["container_image"], client_id=uuid4().hex
        ) as session:
            workspace = TaskWorkspace(row, TerminalCommands(session), drain_commands=session.drain)
            await workspace.prepare_workspace()
            yield workspace
