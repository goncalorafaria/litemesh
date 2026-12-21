"""One store per rollout. Implementations may share a service using a team namespace."""

from typing import Protocol

from ..watchers import Watch
from .collections import Collection


class Storage(Protocol):
    def collection(self, name: str) -> Collection: ...


class TeamStore(Storage, Protocol):
    """All methods are async so remote I/O never blocks the agent loop.

    Delivery and wake-up must be atomic. Broadcast targets other live members.
    Reads consume only the named inbox. Waiting observes existing unread events
    before parking and never consumes them. Cancellation must unregister a wait.
    """

    async def join(self, name: str, watchers: tuple[Watch, ...]) -> None: ...
    async def finish(self, name: str) -> None: ...
    async def active_members(self) -> set[str]: ...
    async def deliver(
        self, queue: str | Collection, recipients: set[str], event: dict, payload: dict
    ) -> None:
        """Queue a private payload and signal its public metadata to each recipient."""
        ...

    async def drain(self, queue: str | Collection, name: str) -> list[dict]: ...
    async def pending_events(
        self,
        name: str,
        *,
        acknowledge: bool = False,
        filters: tuple[Watch, ...] | None = None,
    ) -> list[dict]:
        """Return inbox metadata and tool notices. Acknowledge only matching transient notices."""
        ...

    async def watch(self, name: str, watch: Watch, enabled: bool) -> None: ...
    async def subscriptions(self) -> dict[str, tuple[Watch, ...]]: ...
    async def put_notice(self, name: str, event: dict) -> None: ...
    async def wake(self, name: str, event: dict) -> None: ...
    async def acknowledge(self, name: str, event: str, resource_id: str) -> None: ...
    async def set_pending(self, resource_id: str, pending: bool) -> None: ...
    async def wait(
        self,
        name: str,
        filters: tuple[Watch, ...],
        timeout: float,
    ) -> dict: ...
    async def close(self) -> None: ...
