"""Inbox reads consume messages; notification checks do not."""

import asyncio
from unittest.mock import AsyncMock

from tmax_subagent_async.messaging import AgentInbox


def test_notification_checks_do_not_consume_messages():
    async def run():
        board = AsyncMock()
        board.unread_counts.return_value = {"agent_2": 2}
        inbox = AgentInbox("agent_1", board, ["agent_2"])
        assert (await inbox.check_notifications())["unread_by_sender"] == {"agent_2": 2}
        board.unread.assert_not_awaited()
        assert inbox.read_count == 0

    asyncio.run(run())


def test_context_allowance_is_cumulative_and_excludes_own_messages():
    async def run():
        board = AsyncMock()
        board.unread.side_effect = [
            [
                {"user_id": "agent_1", "text": "self"},
                {"user_id": "agent_2", "text": "abc"},
                {"user_id": "agent_2", "text": "too long"},
            ],
            [{"user_id": "agent_2", "text": "de"}],
            [{"user_id": "agent_2", "text": "f"}],
        ]
        inbox = AgentInbox("agent_1", board, ["agent_2"], read_limit=3, context_chars=5)
        first = await inbox.read_messages()
        assert first["messages"] == [{"user_id": "agent_2", "text": "abc"}]
        assert "notice" in first
        assert (await inbox.read_messages())["messages"] == [
            {"user_id": "agent_2", "text": "de"}
        ]
        assert (await inbox.read_messages())["messages"] == []
        assert inbox.chars_read == 5
        assert inbox.read_count == 3
        assert inbox.nonempty_read_count == 2
        board.unread.assert_awaited_with("agent_1", limit=3)
        assert [event["omitted"] for event in inbox.events] == [1, 0, 1]

    asyncio.run(run())


def test_send_validates_and_records_only_delivered_text():
    async def run():
        board = AsyncMock()
        inbox = AgentInbox("agent_1", board, ["agent_2"], message_chars=4)
        assert "error" in await inbox.send_message("agent_1", "self")
        assert "error" in await inbox.send_message("unknown", "text")
        assert "error" in await inbox.send_message("all", "   ")
        board.send.assert_not_awaited()
        assert await inbox.send_message("all", "abcdef") == {"sent": True}
        board.send.assert_awaited_once_with("agent_1", "all", "abcd")
        assert inbox.sent_messages == [
            {"user_id": "agent_1", "to": "all", "text": "abcd"}
        ]
        board.unread_counts.return_value = {}
        assert (await inbox.check_notifications())["unread_by_sender"] == {}

    asyncio.run(run())
