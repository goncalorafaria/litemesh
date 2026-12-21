"""Route calls and propagate tool pushes in breadth-first rounds."""

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .coop import Notifications, Wait
from .plugin import Plugin
from .watchers import Watch

if TYPE_CHECKING:
    from .episode import MeshEpisode


@dataclass(frozen=True)
class Push:
    event: dict
    recipients: frozenset[str] | None = None
    exclude_sender: bool = False


class Dispatcher:
    """Each caller has its own queue so a parked wait never blocks other agents."""

    def __init__(self, mesh: "MeshEpisode"):
        self.mesh = mesh
        self.links: list[tuple[Watch, Plugin]] = []
        self._pending = {}

    def link(self, watch: Watch, receiver: Plugin):
        """Register a passive filter. Linking does not invoke or replay anything."""
        if watch.event not in self.mesh.events:
            raise ValueError(f"Unknown event: {watch.event}")
        self.links.append((watch, receiver))

    async def execute(self, name, tool, args):
        source = self.mesh.agents[name].port.routes.get(tool)
        if source is None:
            return {"error": "Unknown or unavailable tool"}
        task = asyncio.current_task()
        outermost = task not in self._pending
        if outermost:
            self._pending[task] = deque()
        self.mesh.recorder.record("tool_started", agent=name, tool=tool)
        outcome = "interrupted"
        try:
            direct = await self.mesh.budgets.execute(
                self.mesh, source, name, tool, args
            )
            if outermost:
                await self._drain(self._pending[task])
            for plugin in self.mesh.plugins:
                plugin.on_call(self.mesh, name, tool, args, direct)
            outcome = "error" if "error" in direct else "ok"
            return direct
        finally:
            if outermost:
                del self._pending[task]
            self.mesh.recorder.record(
                "tool_finished", agent=name, tool=tool, outcome=outcome
            )

    async def push(self, event, *, recipients=None, exclude_sender=False):
        """Only metadata enters the reaction queue. Payloads stay in the tool store."""
        push = Push(
            dict(event),
            None if recipients is None else frozenset(recipients),
            exclude_sender,
        )
        self.mesh.recorder.record(
            "push",
            metadata=push.event,
            recipients=sorted(push.recipients) if push.recipients is not None else None,
        )
        task = asyncio.current_task()
        if task in self._pending:
            self._pending[task].append(push)
            return
        # A background producer (e.g. a command reader) starts its own round.
        queue = self._pending[task] = deque([push])
        try:
            await self._drain(queue)
        finally:
            del self._pending[task]

    async def _route_to_ports(self, push):
        # The shared store can also contain ports registered by a different MeshEpisode client.
        mesh = self.mesh
        for name, rules in (await mesh.store.subscriptions()).items():
            if push.recipients is not None and name not in push.recipients:
                continue
            if push.exclude_sender and name == push.event["from"]:
                continue
            if not any(rule.matches(push.event) for rule in rules):
                continue
            agent = mesh.agents.get(name)
            port = agent.port if agent else None
            # Queued payloads already have persistent metadata. Only transient
            # events need a separate notice, recorded before waking the waiter.
            if push.recipients is None:
                notices = port.notifications if port else Notifications(rules, name)
                if notices is None or not any(
                    w.matches(push.event) for w in notices.subscriptions
                ):
                    # A wait-only event must still be observable by the store's wait loop.
                    await mesh.store.put_notice(name, push.event)
                else:
                    await notices.on_event(mesh, push.event)
            wait = port.wait if port else Wait(rules, name)
            if wait and any(w.matches(push.event) for w in wait.subscriptions):
                await wait.on_event(mesh, push.event)

    async def _drain(self, queue):
        # A receiver can push more events. Finish the current round before those.
        for _ in range(128):
            if not queue:
                return
            for _ in range(len(queue)):
                push = queue.popleft()
                await self._route_to_ports(push)
                event = push.event
                called = set()
                for watch, receiver in tuple(self.links):
                    if id(receiver) in called or not watch.matches(event):
                        continue
                    called.add(id(receiver))
                    await receiver.on_event(self.mesh, dict(event))
                    if len(queue) > 4096:
                        raise RuntimeError(
                            "Too many pending tool events. Check for feedback loops."
                        )
        if queue:
            raise RuntimeError(
                "Tool events did not settle after 128 rounds. Check for feedback loops."
            )
