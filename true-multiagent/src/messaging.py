"""Local team mailboxes and model-facing messaging/wait tools."""

from collections import Counter, deque

from .resources import load_prompt, load_tool


class InMemoryMessaging:
    """One mailbox per member, scoped to one rollout's event loop.

    Operations contain no awaits, so delivery, counts, and reads are atomic
    relative to the team's other coroutines. No external service is needed.
    """

    def __init__(self, names):
        self.mailboxes = {name: deque() for name in names}

    async def send(self, sender, to, text):
        if sender not in self.mailboxes:
            raise ValueError("Unknown sender")
        recipients = list(self.mailboxes) if to == "all" else [to]
        if any(name not in self.mailboxes for name in recipients):
            raise ValueError("Unknown recipient")
        for name in recipients:
            if name != sender:
                self.mailboxes[name].append({"user_id": sender, "text": text})

    async def unread(self, user, *, limit=16):
        mailbox = self.mailboxes[user]
        return [mailbox.popleft() for _ in range(min(max(limit, 0), len(mailbox)))]

    async def unread_counts(self, user):
        return dict(Counter(message["user_id"] for message in self.mailboxes[user]))


class AgentInbox:
    def __init__(
        self,
        name,
        messaging,
        peers,
        *,
        read_limit=16,
        message_chars=4096,
        context_chars=None,
        events=None,
    ):
        self.name = name
        self.messaging = messaging
        self.peers = tuple(peers)
        self.read_limit = read_limit
        self.message_chars = message_chars
        self.context_chars = context_chars
        self.chars_read = 0
        self.read_count = 0
        self.nonempty_read_count = 0
        self.events = events if events is not None else []
        self.sent_messages = []

    async def send_message(self, to, text):
        if not isinstance(to, str) or not isinstance(text, str):
            return {"error": "message needs to and text strings"}
        if to != "all" and to not in self.peers:
            return {"error": "Recipient is not an available partner"}
        text = text[: self.message_chars]
        if not text.strip():
            return {"error": "Message must be nonempty"}
        await self.messaging.send(self.name, to, text)
        self.sent_messages.append({"user_id": self.name, "to": to, "text": text})
        self.events.append(
            {"event": "message", "sender": self.name, "to": to, "text": text}
        )
        return {"sent": True}

    async def unread_counts(self):
        """Inspect counts without consuming any message bodies."""
        return await self.messaging.unread_counts(self.name)

    async def check_notifications(self):
        return {
            "unread_by_sender": await self.unread_counts(),
            "notice": load_prompt("notification_counts"),
        }

    async def read_messages(self):
        received = [
            {"user_id": item["user_id"], "text": item["text"]}
            for item in await self.messaging.unread(self.name, limit=self.read_limit)
            if item["user_id"] != self.name
        ]
        self.read_count += 1
        accepted = []
        for message in received:
            size = len(message["text"])
            if (
                self.context_chars is None
                or self.chars_read + size <= self.context_chars
            ):
                accepted.append(message)
                self.chars_read += size
        self.nonempty_read_count += bool(accepted)
        omitted = len(received) - len(accepted)
        self.events.append(
            {
                "event": "inbox_read",
                "agent": self.name,
                "received": len(accepted),
                "omitted": omitted,
            }
        )
        result = {"messages": accepted}
        if omitted:
            result["notice"] = load_prompt("peer_context_exhausted")
        return result


class MessagingTools:
    """Message delivery wakes members; wait parks them until a wake-up."""

    def __init__(self, team, sent_messages):
        self.team = team
        self.sent_messages = sent_messages
        self.handlers = {
            "message": self.message,
            "read_messages": self.read_messages,
            "check_notifications": self.check_notifications,
            "wait": self.wait,
        }

    def get_tool_names(self):
        return tuple(self.handlers)

    def tools(self):
        return [load_tool(name) for name in self.get_tool_names()]

    async def dispatch(self, name, tool, request):
        return await self.handlers[tool](self.team.members[name], tool, request)

    async def message(self, member, tool, request):
        team = self.team
        inbox = member.inbox
        result = await inbox.send_message(request.get("to"), request.get("text"))
        if result.get("sent"):
            sent = inbox.sent_messages[-1]
            to = sent["to"]
            for recipient in member.inbox.peers if to == "all" else [to]:
                team.wake(recipient)
            self.sent_messages.append(sent)
        return result

    async def wait(self, member, tool, request):
        unread = await member.inbox.unread_counts()
        if unread:
            return {
                "waiting": False,
                "unread_by_sender": unread,
                "notice": load_prompt("wait_unread"),
            }
        member.wait_requested = True
        return {
            "waiting": True,
            "notice": load_prompt("wait_parked"),
        }

    async def check_notifications(self, member, tool, request):
        return await member.inbox.check_notifications()

    async def read_messages(self, member, tool, request):
        return await member.inbox.read_messages()
