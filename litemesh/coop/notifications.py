"""Collect watched events for tool results."""

from dataclasses import dataclass

from ..plugin import Tool
from ..schemas import load_tool
from ..storage import TeamStore
from ..watchers import Watch, matching_events


@dataclass(frozen=True)
class Notifications(Tool):
    subscriptions: tuple[Watch, ...]
    name: str | None = None

    async def on_event(self, mesh, event):
        await mesh.store.put_notice(self.name, event)

    @staticmethod
    def get_tool_names():
        return ("check_notifications",)

    def tools(self, paths=None):
        return [load_tool("check_notifications", paths=paths)]

    async def dispatch(self, mesh, name, tool, args):
        return await self.read(
            mesh.store, name, acknowledge=True, summaries=mesh.summaries
        )

    async def read(
        self, store: TeamStore, name: str, *, acknowledge=False, summaries=()
    ):
        """Tools can summarize their own events. Others pass through unchanged."""
        pending = await store.pending_events(
            name, acknowledge=acknowledge, filters=self.subscriptions
        )
        events = list(matching_events(pending, self.subscriptions))
        result = {}
        for source in summaries:
            kinds = {w.event for w in source.watchers()}
            if not any(w.event in kinds for w in self.subscriptions):
                continue
            selected = [e for e in events if e["event"] in kinds]
            summary = source.summarize(selected)
            if summary is None:
                continue
            result.update(summary)
            events = [e for e in events if e["event"] not in kinds]
        if events:
            result["notifications"] = [
                {k: v for k, v in event.items() if k != "supersedes"}
                for event in events
            ]
        return result
