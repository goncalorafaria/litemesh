"""Family-independent routing and local mailbox delivery/wake semantics."""

import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

import pytest

from tmax_subagent_async.dispatch import ToolDispatcher
from tmax_subagent_async.messaging import AgentInbox, InMemoryMessaging, MessagingTools
from tmax_subagent_async.state import TeamMemberState, TeamState
from tmax_subagent_async.terminal_tools import TerminalTools


class CustomFamily:
    def __init__(self, name):
        self.name = name
        self.dispatch = AsyncMock(return_value={"ok": True})

    def get_tool_names(self):
        return (self.name,)

    def tools(self):
        return [{"function": {"name": self.name}}]


def test_dispatcher_routes_arbitrary_families_and_rejects_collisions():
    first, second = CustomFamily("first"), CustomFamily("second")
    dispatcher = ToolDispatcher(first, second)
    assert dispatcher.tools() == first.tools() + second.tools()
    assert asyncio.run(dispatcher.dispatch("member", "second", {"x": 1})) == {
        "ok": True
    }
    second.dispatch.assert_awaited_once_with(
        "member", "second", {"x": 1, "tool": "second"}
    )
    first.dispatch.assert_not_awaited()
    assert "error" in asyncio.run(dispatcher.dispatch("member", "missing", {}))
    with pytest.raises(ValueError, match="Duplicate tool"):
        ToolDispatcher(first, first)


class MessagingTests(IsolatedAsyncioTestCase):
    async def test_mailbox_order_broadcast_counts_and_team_isolation(self):
        board = InMemoryMessaging(["leader", "worker", "other"])
        separate = InMemoryMessaging(["leader", "worker", "other"])
        await board.send("leader", "worker", "assignment")
        await board.send("leader", "all", "notice")
        await board.send("other", "worker", "report")
        assert await board.unread_counts("worker") == {"leader": 2, "other": 1}
        assert await board.unread_counts("worker") == {"leader": 2, "other": 1}
        assert await board.unread("worker", limit=1) == [
            {"user_id": "leader", "text": "assignment"}
        ]
        assert await board.unread_counts("worker") == {"leader": 1, "other": 1}
        assert [m["text"] for m in await board.unread("worker")] == ["notice", "report"]
        assert await board.unread("leader") == []
        assert await board.unread("other") == [{"user_id": "leader", "text": "notice"}]
        assert await separate.unread("worker") == []
        with pytest.raises(ValueError, match="Unknown recipient"):
            await board.send("leader", "missing", "bad")

    async def test_message_family_wait_and_targeted_wakeup(self):
        names = ["leader", "worker", "other"]
        board = InMemoryMessaging(names)
        members = {
            name: TeamMemberState(
                name, name, AgentInbox(name, board, [n for n in names if n != name])
            )
            for name in names
        }
        team = TeamState(members, SimpleNamespace())
        family = MessagingTools(team, [])
        dispatcher = ToolDispatcher(family)
        assert (await dispatcher.dispatch("worker", "wait", {}))["waiting"]
        team.settle("worker", "idle")
        team.settle("other", "idle")
        assert (
            await dispatcher.dispatch(
                "leader", "message", {"to": "worker", "text": "go"}
            )
        )["sent"]
        assert members["worker"].wakeup.is_set()
        assert not members["other"].wakeup.is_set()
        assert not (await dispatcher.dispatch("worker", "wait", {}))["waiting"]
        assert (await dispatcher.dispatch("worker", "check_notifications", {}))[
            "unread_by_sender"
        ] == {"leader": 1}
        assert (await dispatcher.dispatch("worker", "read_messages", {}))[
            "messages"
        ] == [{"user_id": "leader", "text": "go"}]


@pytest.mark.parametrize(
    "backend, expected",
    [
        ("concurrent", {"bash", "submit"}),
        ("native_streaming", {"bash_start", "bash_read", "submit"}),
    ],
)
def test_terminal_family_selects_backend_and_advertises_its_tools(backend, expected):
    family = TerminalTools({}, backend, members={}, events=[])
    dispatcher = ToolDispatcher(family)
    assert set(family.get_tool_names()) == expected
    assert {schema["function"]["name"] for schema in dispatcher.tools()} == expected


def test_terminal_family_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unsupported terminal backend"):
        TerminalTools({}, "unknown", members={}, events=[])
