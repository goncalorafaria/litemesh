"""Atomic in-memory delivery on a single asyncio event loop."""

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field

from ..watchers import Watch, matching_events
from .collections import Collection, MemoryCollection
from .interfaces import Storage


@dataclass
class WaitState:
    watchers: set[Watch] = field(default_factory=set)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    waiting: bool = False
    filters: tuple[Watch, ...] = ()
    deadlock: bool = False

    def watches(self, event):
        return any(w.matches(event) for w in self.watchers)


@dataclass
class MemoryStore:
    """Local wait coordination with independently replaceable rollout stores."""

    storage: Storage | None = None
    data: dict = field(default_factory=dict)
    collections: dict[str, Collection] = field(default_factory=dict)

    def collection(self, name: str) -> Collection:
        if not name or "." in name:
            raise ValueError("Collection names must be nonempty and contain no dots")
        if name not in self.collections:
            self.collections[name] = (
                self.storage.collection(name)
                if self.storage is not None
                else MemoryCollection(self.data, name)
            )
        return self.collections[name]

    def __post_init__(self):
        self.notices = self.collection("notifications")
        self.queues: dict[int, Collection] = {}
        # Serialize read-modify-write operations only for the same recipient.
        self.locks = defaultdict(asyncio.Lock)
        self.inboxes = {}
        self.live = set()
        self.pending = set()
        self.leader = None
        self.idle_reported = False

    async def join(self, name, watchers=()):
        if name in self.inboxes:
            raise ValueError("Duplicate name")
        inbox = WaitState(watchers=set(watchers))
        self.inboxes[name] = inbox
        self.live.add(name)
        self.leader = self.leader or name
        self.idle_reported = False

    async def active_members(self):
        return self.live.copy()

    async def finish(self, name):
        if name in self.live:
            self.live.remove(name)
            self.inboxes[name].wake.set()
            self.check_idle()

    def check_idle(self):
        if self.pending or self.idle_reported or not self.live:
            return
        if any(
            rule.external for name in self.live for rule in self.inboxes[name].filters
        ):
            return
        if all(self.inboxes[name].waiting for name in self.live):
            self.idle_reported = True
            leader = self.leader if self.leader in self.live else min(self.live)
            self.inboxes[leader].deadlock = True
            self.inboxes[leader].wake.set()

    async def deliver(self, queue, recipients, event, payload):
        inbox = self.collection(queue) if isinstance(queue, str) else queue
        # Multiple mesh clients can deliver through the same collection.
        self.queues[id(inbox)] = inbox
        for name in sorted(recipients & self.live):
            async with self.locks[name]:
                items = await inbox.get(name) or []
                items.append((event, payload))
                await inbox.set(name, items)

    async def drain(self, queue, name):
        inbox = self.collection(queue) if isinstance(queue, str) else queue
        async with self.locks[name]:
            items = await inbox.get(name) or []
            await inbox.delete(name)
            return [payload for _, payload in items]

    async def pending_events(self, name, *, acknowledge=False, filters=None):
        # Checking notifications never consumes private messages or reports.
        async with self.locks[name]:
            events = []
            for inbox in tuple(self.queues.values()):
                items = await inbox.get(name) or []
                events.extend(event for event, _ in items)
            notices = await self.notices.get(name) or []
            events.extend(notices)
            if acknowledge and notices:
                remaining = [
                    event
                    for event in notices
                    if filters is not None
                    and not any(rule.matches(event) for rule in filters)
                ]
                if remaining:
                    await self.notices.set(name, remaining)
                else:
                    await self.notices.delete(name)
            return events

    async def put_notice(self, name, event):
        async with self.locks[name]:
            notices = await self.notices.get(name) or []
            for i, old in enumerate(notices):
                if (
                    old["event"] == event["event"]
                    and old["resource_id"] == event["resource_id"]
                ):
                    notices[i] = event
                    break
            else:
                notices.append(event)
            await self.notices.set(name, notices)

    async def acknowledge(self, name, event, resource_id):
        async with self.locks[name]:
            notices = await self.notices.get(name) or []
            remaining = [
                n
                for n in notices
                if (n["event"], n["resource_id"]) != (event, resource_id)
            ]
            if len(remaining) != len(notices):
                await self.notices.set(name, remaining)

    async def watch(self, name, watch, enabled):
        watchers = self.inboxes[name].watchers
        if enabled:
            watchers.add(watch)
        else:
            watchers.discard(watch)

    async def set_pending(self, resource_id, pending):
        if pending:
            self.pending.add(resource_id)
            self.idle_reported = False
        else:
            self.pending.discard(resource_id)
            self.check_idle()

    async def close(self):
        for inbox in self.inboxes.values():
            inbox.wake.set()
        self.live.clear()
        self.inboxes.clear()
        self.pending.clear()

    async def subscriptions(self):
        return {name: tuple(self.inboxes[name].watchers) for name in sorted(self.live)}

    async def wake(self, name, event):
        inbox = self.inboxes[name]
        if any(rule.matches(event) for rule in inbox.filters):
            inbox.wake.set()
        self.idle_reported = False

    async def wait(self, name, filters, timeout):
        inbox = self.inboxes[name]
        inbox.filters = filters
        try:
            async with asyncio.timeout(timeout):
                while name in self.live:
                    inbox.wake.clear()
                    pending = await self.pending_events(name)
                    watched = (event for event in pending if inbox.watches(event))
                    for event in matching_events(watched, filters):
                        if "resource_id" not in event:
                            return {"reason": "inbox"}
                        return {
                            "reason": event["event"],
                            "resource_id": event["resource_id"],
                        }
                    inbox.waiting = True
                    self.check_idle()
                    if inbox.deadlock:
                        return {
                            "reason": "all_waiting",
                            "waiting_workers": sorted(self.live - {name}),
                        }
                    await inbox.wake.wait()
                return {"reason": "closed"}
        except TimeoutError:
            return {"reason": "timeout"}
        finally:
            inbox.filters = ()
            inbox.waiting = False
            inbox.deadlock = False
