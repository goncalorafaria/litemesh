"""Notifications must keep the role and ID of an actual tool result."""

import json
from unittest import IsolatedAsyncioTestCase

import verifiers.v1 as vf

from tmax_subagent_async.environment import TeamRunner
from tmax_subagent_async.messaging import AgentInbox, InMemoryMessaging
from tmax_subagent_async.state import TeamMemberState, TeamState


class NotificationTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.board = InMemoryMessaging(["leader", "worker"])
        self.member = TeamMemberState(
            "worker", "worker", AgentInbox("worker", self.board, ["leader"])
        )
        self.runner = TeamRunner(None, None, None)
        self.runner.members = {"worker": self.member}
        self.team = TeamState(self.runner.members, None)

    async def test_wait_result_reports_delivery_without_consuming_messages(self):
        self.member.pending.append(
            vf.ToolMessage(
                tool_call_id="wait-123", name="wait", content='{"waiting": true}'
            )
        )
        await self.board.send("leader", "worker", "assignment")
        messages = await self.runner.native_work_prompt("worker")
        self.assertEqual(len(messages), 1)
        message = messages[0]
        self.assertEqual(
            (message.role, message.name, message.tool_call_id),
            ("tool", "wait", "wait-123"),
        )
        result = json.loads(message.content)
        self.assertFalse(result["waiting"])
        self.assertEqual(result["notifications"]["unread_by_sender"], {"leader": 1})
        self.assertEqual(await self.board.unread_counts("worker"), {"leader": 1})

    async def test_completion_attaches_to_real_tool_result(self):
        self.member.pending.append(
            vf.ToolMessage(
                tool_call_id="bash-123", name="bash", content='{"stdout": "ok"}'
            )
        )
        self.team.on_terminal_complete("worker", {"state": "SUBMITTED"})
        messages = await self.runner.native_work_prompt("worker")
        self.assertEqual(len(messages), 1)
        self.assertEqual(
            (messages[0].role, messages[0].tool_call_id), ("tool", "bash-123")
        )
        result = json.loads(messages[0].content)
        self.assertEqual(result["stdout"], "ok")
        self.assertEqual(result["notifications"]["events"], [{"state": "SUBMITTED"}])
        self.assertEqual(self.member.notifications, [])

    async def test_no_tool_call_means_no_invented_message(self):
        await self.board.send("leader", "worker", "assignment")
        self.team.on_terminal_complete("worker", {"state": "SUBMITTED"})
        self.assertEqual(await self.runner.native_work_prompt("worker"), [])
        self.assertEqual(self.member.notifications, [{"state": "SUBMITTED"}])
