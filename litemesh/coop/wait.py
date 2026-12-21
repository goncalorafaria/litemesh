"""Wait for a subset of the agent's watched events."""

from dataclasses import dataclass, replace

from ..plugin import Tool
from ..schemas import load_tool
from ..storage import TeamStore
from ..watchers import Watch


@dataclass(frozen=True)
class Wait(Tool):
    subscriptions: tuple[Watch, ...]
    name: str | None = None

    @property
    def events(self):
        return frozenset(w.event for w in self.subscriptions)

    async def on_event(self, mesh, event):
        await mesh.store.wake(self.name, event)

    @staticmethod
    def get_tool_names():
        return ("wait",)

    def tools(self, paths=None):
        if not self.subscriptions:
            return []
        schema = load_tool("wait", paths=paths)
        params = schema["function"]["parameters"]["properties"]
        params["events"]["items"]["enum"] = sorted(self.events)
        return [schema]

    async def dispatch(self, mesh, name, tool, args):
        try:
            return await self.run(mesh.store, name, **args)
        except (ValueError, TypeError) as error:
            return {"error": str(error)}

    async def run(
        self,
        store: TeamStore,
        name: str,
        timeout_seconds=60,
        events=None,
        resource_id=None,
        sender=None,
    ):
        if type(timeout_seconds) not in (int, float) or not 0 <= timeout_seconds <= 300:
            raise ValueError("timeout_seconds must be between 0 and 300")
        allowed = self.events
        if events is None:
            events = sorted(allowed)
        if not isinstance(events, list) or not events or not set(events) <= allowed:
            raise ValueError(f"Choose from watched events: {sorted(allowed)}")
        # The model may narrow a rule, never broaden it.
        filters = tuple(
            replace(
                w, resource_id=resource_id or w.resource_id, sender=sender or w.sender
            )
            for w in self.subscriptions
            if w.event in events
            and (resource_id is None or w.resource_id in (None, resource_id))
            and (sender is None or w.sender in (None, sender))
        )
        if not filters:
            raise ValueError("No watcher matches this sender or resource")
        return await store.wait(name, filters, timeout_seconds)
