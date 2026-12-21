"""Inbox tools expose the same event filters used by notifications and waits."""

from collections import Counter

from ..plugin import Plugin, tool
from ..storage import Storage
from ..watchers import Watch


class Messaging(Plugin):
    watch_by_default = True
    private_events = True

    def __init__(self, storage: Storage):
        self.messages = storage.collection("messages")
        self.forums = {"all"}

    def watch_dm(self, *, sender=None):
        return Watch("dm", sender=sender)

    def watch_broadcast(self, tag="all", *, sender=None):
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError("Forum tag must be a nonempty string")
        self.forums.add(tag)
        return Watch(f"messaging_{tag}", sender=sender)

    def watchers(self, *, sender=None):
        return (
            self.watch_dm(sender=sender),
            *(self.watch_broadcast(tag, sender=sender) for tag in sorted(self.forums)),
        )

    def tools(self, paths=None):
        message, read = super().tools(paths)
        if len(self.forums) > 1:
            message["function"]["parameters"]["properties"]["tag"] = {
                "type": "string",
                "enum": sorted(self.forums),
                "default": "all",
                "description": "Forum for broadcasts to all. Omit for the all forum.",
            }
        return [message, read]

    def summarize(self, events):
        return {"unread_by_sender": dict(Counter(event["from"] for event in events))}

    @tool
    async def message(self, mesh, agent, to, text, tag=None):
        name = agent.id
        if tag is None:
            tag = "all"
        elif to != "all":
            return {"error": "Forum tags apply only to broadcasts"}
        live = await mesh.store.active_members()
        if name not in live:
            raise ValueError("Inactive sender")
        if not isinstance(text, str) or not text.strip():
            return {"error": "Message must contain text"}
        if not isinstance(to, str) or (to != "all" and to not in live):
            return {"error": "Recipient is unavailable"}
        if not isinstance(tag, str) or tag not in self.forums:
            return {"error": "Unknown forum"}

        recipients = live - {name} if to == "all" else {to}
        event = {"event": f"messaging_{tag}" if to == "all" else "dm", "from": name}
        payload = {"from": name, "text": text, "to": to}
        if tag != "all":
            payload["tag"] = tag
        await mesh.deliver(self.messages, recipients, event, payload)
        return {"sent": True}

    @tool
    async def read_messages(self, mesh, agent):
        return {"messages": await mesh.store.drain(self.messages, agent.id)}
