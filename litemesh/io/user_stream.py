"""The host sends user input. Agents can watch it and read their own inbox."""

from ..plugin import Plugin, tool
from ..watchers import Watch


class UserStream(Plugin):
    def watch_message(self):
        return Watch("user_message", sender="user", external=True)

    def watchers(self):
        return (self.watch_message(),)

    def summarize(self, events):
        return {"unread_user_messages": len(events)}

    async def send(self, mesh, text: str, *, to: str):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("User message must contain text")
        live = await mesh.store.active_members()
        recipients = live if to == "all" else {to} & live
        if not recipients:
            raise ValueError("No active recipient")
        await mesh.deliver(
            "user_messages",
            recipients,
            {"event": "user_message", "from": "user"},
            {"from": "user", "to": to, "text": text},
        )

    @tool
    async def read_user_messages(self, mesh, agent):
        return {"messages": await mesh.store.drain("user_messages", agent.id)}
