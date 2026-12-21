"""Blocking bash calls share the native session and can wait independently."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from literegistry_podman_client import PodmanGatewayError
from test_terminal import make_session
from tmax_subagent_async.podman import TerminalCommands


class NativeJob:
    def __init__(self):
        self.release = asyncio.Event()

    command_id = "test"

    async def output(self):
        await self.release.wait()
        yield {"chunks": []}

    async def wait(self):
        await self.release.wait()
        return {"exit_code": 0}


class NativeCommandsTests(unittest.IsolatedAsyncioTestCase):
    async def test_four_commands_start_before_any_finishes(self):
        jobs = [NativeJob() for _ in range(4)]
        started = asyncio.Event()

        async def launch(command, **options):
            index = int(command)
            if index == 3:
                started.set()
            return jobs[index]

        session = make_session(None)
        session.start_command = AsyncMock(side_effect=launch)
        client = TerminalCommands(session)
        tasks = [asyncio.create_task(client.execute(owner=str(i), command=str(i))) for i in range(4)]
        try:
            await asyncio.wait_for(started.wait(), 2)
            self.assertFalse(any(task.done() for task in tasks))
        finally:
            for job in jobs:
                job.release.set()
            await asyncio.gather(*tasks)

    async def test_session_busy_returns_feedback(self):
        transport = SimpleNamespace(run_command=AsyncMock(side_effect=PodmanGatewayError(
            "busy", status_code=409, response= {"detail": {"code": "session_busy"}}
        )))
        client = TerminalCommands(transport)
        result = await client.execute(owner="agent_1", command="pwd")
        self.assertEqual(result["error"], "session_busy")
        transport.run_command.assert_awaited_once_with(command="pwd", owner="agent_1")
