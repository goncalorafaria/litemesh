import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from literegistry_podman_client import PodmanGatewayError
from test_terminal import Client, make_session

from tmax_subagent_async.environments.terminal_streaming import StreamingTerminalEpisode
from tmax_subagent_async.podman import TerminalCommands


def ready():
    e = StreamingTerminalEpisode({})
    e.names = ["agent_1", "agent_2"]
    e.calls = dict.fromkeys(e.names, 0)
    e.milestones = {n: [] for n in e.names}
    control = Client()
    transport = SimpleNamespace(start=AsyncMock(), opened=True, close=control.close)
    e.session = make_session(transport)
    e.session.start_command = AsyncMock()
    e.client = TerminalCommands(e.session)
    e.session.run_command = control.execute
    e.control = control
    e.bundle = "private"
    return e


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_teammate_can_consume_output_from_its_own_team(self):
        e = ready()
        job = SimpleNamespace(
            command_id="one",
            read=AsyncMock(
                return_value={
                    "stdout": "one",
                    "stderr": "",
                    "done": False,
                    "running": True,
                    "has_more": False,
                }
            ),
            wait=AsyncMock(return_value={}),
        )
        e.session.start_command.return_value = job
        start = await e.dispatch("agent_1", "bash_start", {"command": "sleep 5"})
        self.assertFalse(job.read.called)
        identifier = start["command_id"]
        self.assertIn(
            "error",
            await ready().dispatch("agent_2", "bash_read", {"command_id": identifier}),
        )
        out = await e.dispatch("agent_2", "bash_read", {"command_id": identifier})
        self.assertEqual(out["stdout"], "one")
        self.assertTrue(out["running"])

    async def test_busy_is_feedback_and_expired_output_is_infrastructure_failure(self):
        e = ready()
        e.session.start_command.side_effect = PodmanGatewayError(
            "busy", status_code=409, response={"detail": {"code": "session_busy"}}
        )
        self.assertEqual(
            (await e.dispatch("agent_1", "bash_start", {"command": "pwd"}))["error"],
            "session_busy",
        )
        self.assertIsNone(e.failure)
        job = SimpleNamespace(
            command_id="one",
            read=AsyncMock(
                side_effect=PodmanGatewayError(
                    "expired", status_code=410, response={"detail": {"code": "output_expired"}}
                )
            )
        )
        e.session.start_command.side_effect = None
        e.session.start_command.return_value = job
        await e.session.start_tracked("pwd")
        with self.assertRaises(PodmanGatewayError):
            await e.dispatch("agent_1", "bash_read", {"command_id": "one"})
        self.assertIsNotNone(e.failure)

    async def test_submit_drains_started_handle_and_grades_once(self):
        e = ready()
        gate = asyncio.Event()
        entered = asyncio.Event()

        async def wait(**kwargs):
            entered.set()
            await gate.wait()
            return {}

        e.session.start_command.return_value = SimpleNamespace(wait=wait, command_id="one")
        await e.dispatch("agent_1", "bash_start", {"command": "sleep 5"})
        submit = asyncio.create_task(
            e.dispatch("agent_1", "submit", {"summary": "done"})
        )
        await entered.wait()
        self.assertFalse(e.control.commands)
        self.assertIn(
            "error", await e.dispatch("agent_2", "bash_start", {"command": "late"})
        )
        duplicate = asyncio.create_task(
            e.dispatch("agent_2", "submit", {"summary": "also done"})
        )
        gate.set()
        await asyncio.gather(submit, duplicate)
        self.assertTrue(e.graded)
        self.assertEqual(
            sum((c == "bash /tests/test.sh" for c, _ in e.control.commands)), 1
        )


if __name__ == "__main__":
    unittest.main()
