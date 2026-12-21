"""Shared terminal ownership, private submission, and native Society integration."""

import asyncio
import base64
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import verifiers.v1 as vf
from helpers import Agent, Board, Context

from tmax_subagent_async.environment import TMaxData, TMaxEnv, TMaxEnvConfig, TMaxTask
from tmax_subagent_async.environments.terminal import TerminalEpisode, private_bundle
from literegistry_podman_client import StreamingPodmanSession
from tmax_subagent_async.podman import TerminalCommands


class Client:
    def __init__(self):
        self.opened = True
        self.commands = []
        self.closed = False
        self.block = None
        self.entered = asyncio.Event()

    async def start_command(self, affinity_id, command, **options):
        return FakeCommand(self, command, options)

    async def execute(self, *, command, stdin="", **kwargs):
        self.commands.append((command, stdin))
        if command == "slow":
            self.entered.set()
            await self.block.wait()
        value = (
            "1\n"
            if command == "cat /logs/verifier/reward.txt"
            else "TERMINAL_COMPLETE\n"
            if command == "echo TERMINAL_COMPLETE"
            else "ok\n"
        )
        return {"success": True, "exit_code": 0, "stdout": value, "stderr": ""}

    async def close(self, affinity_id=None):
        self.closed = True
        self.opened = False
        return {"removed": True}


class FakeCommand:
    def __init__(self, client, command, options):
        self.client = client
        self.command_id = command
        self.options = options

    async def output(self):
        self.result = await self.client.execute(command=self.command_id, **self.options)
        yield {"chunks": [{"stream": key, "data": self.result[key]} for key in ("stdout", "stderr")]}

    async def wait(self):
        return self.result


def make_session(transport):
    return StreamingPodmanSession(client=transport, affinity_id="team", container_id="team",
                                  instance_id="worker", image="test")


def ready(client=None):
    e = TerminalEpisode({})
    e.names = ["agent_1", "agent_2", "agent_3", "agent_4"]
    e.calls = dict.fromkeys(e.names, 0)
    e.milestones = {n: [] for n in e.names}
    transport = client or Client()
    e.session = make_session(transport)
    e.client = TerminalCommands(e.session)
    e.bundle = "PRIVATE"
    e.container_id = "shared"
    return e


class TerminalTests(unittest.IsolatedAsyncioTestCase):
    async def test_echo_and_prose_never_submit(self):
        e = ready()
        await e.dispatch("agent_1", "bash", {"command": "echo TERMINAL_COMPLETE"})
        self.assertFalse(e.sealed)
        await e.close()
        self.assertFalse(e.metrics("agent_1")["submitted"])
        self.assertFalse(e.graded)
        self.assertEqual(len(e.session.client.commands), 1)

    async def test_submit_drains_commands_blocks_new_work_and_grades_once(self):
        client = Client()
        client.block = asyncio.Event()
        e = ready(client)
        command = asyncio.create_task(
            e.dispatch("agent_1", "bash", {"command": "slow"})
        )
        await client.entered.wait()
        submission = asyncio.create_task(
            e.dispatch("agent_2", "submit", {"summary": "ready"})
        )
        await asyncio.sleep(0)
        self.assertTrue(e.sealed)
        self.assertFalse(e.graded)
        self.assertIn("error", await e.dispatch("agent_3", "bash", {"command": "late"}))
        duplicate = asyncio.create_task(
            e.dispatch("agent_4", "submit", {"summary": "also ready"})
        )
        client.block.set()
        await command
        result, other = await asyncio.gather(submission, duplicate)
        self.assertEqual(result, other)
        self.assertNotIn("score", result)
        self.assertEqual(
            sum((c == "bash /tests/test.sh" for c, _ in client.commands)), 1
        )
        self.assertTrue(all((e.metrics(n)["win"] == 1 for n in e.names)))
        self.assertTrue(all((e.done(n) for n in e.names)))
        self.assertEqual(client.commands[0][0], "slow")
        await e.close()
        self.assertTrue(client.closed)

    async def test_bad_reward_is_infrastructure_error_not_fake_zero(self):
        e = ready()
        original = e.session.run_command

        async def execute(**kwargs):
            out = await original(**kwargs)
            if kwargs["command"] == "cat /logs/verifier/reward.txt":
                out["stdout"] = "invalid"
            return out

        e.session.run_command = execute
        with self.assertRaisesRegex(RuntimeError, "invalid binary"):
            await e.dispatch("agent_1", "submit", {"summary": "ready"})
        self.assertFalse(e.graded)
        self.assertIsNotNone(e.failure)
        await e.close()

    async def test_nonzero_bash_is_feedback_and_transport_failure_invalidates(self):
        e = ready()
        e.client.execute = AsyncMock(
            return_value={
                "success": False,
                "exit_code": 2,
                "stdout": "",
                "stderr": "syntax error",
            }
        )
        out = await e.dispatch("agent_1", "bash", {"command": "bad syntax"})
        self.assertEqual(out["exit_code"], 2)
        self.assertIsNone(e.failure)
        e.client.execute = AsyncMock(side_effect=RuntimeError("session lost"))
        with self.assertRaisesRegex(RuntimeError, "session lost"):
            await e.dispatch("agent_1", "bash", {"command": "pwd"})
        with self.assertRaises(RuntimeError):
            await e.finalize_episode()
        await e.close()

    async def test_aliases_use_roster_and_private_data_not_in_observation(self):
        e = ready()
        e.names = ["agent_42", "agent_3", "agent_19", "agent_8"]
        e.row = {
            "organization_hint": {
                "prompt": "agent_1 leads agent_2; agent_3 checks agent_4"
            },
            "private_tests": "secret",
        }
        self.assertIn(
            "agent_3 leads agent_8; agent_19 checks agent_42", e.user_prompt_suffix()
        )
        self.assertNotIn("secret", json.dumps(e.observe("agent_3")))
        self.assertEqual({t["function"]["name"] for t in e.tools()}, {"bash", "submit"})

    async def test_private_archive_checks_identity_and_keeps_hidden_assets(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tasks.zip"
            task = "task_000001_abcdef12"
            with zipfile.ZipFile(p, "w") as z:
                z.writestr(task + "/instruction.md", "Do task")
                z.writestr(
                    task + "/task.toml",
                    '[metadata]\ntask_id="'
                    + task
                    + '"\ndocker_image="owner/image:tag"\n',
                )
                z.writestr(task + "/tests/test.sh", "#!/bin/bash\nexit 0")
                z.writestr(task + "/tests/.truth.bin", b"\x00\xff")
            row = {
                "id": task,
                "question": "Do task",
                "container_image": "owner/image:tag",
                "terminal_archive": str(p),
                "terminal_archive_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            archive = tarfile.open(
                fileobj=io.BytesIO(base64.b64decode(private_bundle(row)))
            )
            self.assertEqual(
                archive.extractfile("tests/.truth.bin").read(), b"\x00\xff"
            )
            with self.assertRaisesRegex(ValueError, "image/archive"):
                private_bundle(dict(row, container_image="wrong"))
            with self.assertRaisesRegex(ValueError, "checksum"):
                private_bundle(dict(row, terminal_archive_sha256="bad"))

    async def test_native_four_agent_tools_and_shared_submission(self):

        e = ready()
        completed = set()
        all_commands = asyncio.Event()

        async def begin(names):
            e.names = list(names)
            e.calls = dict.fromkeys(names, 0)
            e.milestones = {n: [] for n in names}

        e.begin = begin
        original = e.client.execute

        async def execute(**kwargs):
            if kwargs["command"].startswith("printf"):
                completed.add(kwargs["command"])
                if len(completed) == 4:
                    all_commands.set()
            return await original(**kwargs)

        e.client.execute = execute

        async def reply(agent, prompt):
            if len(agent.calls) == 1:
                kind = "bash"
                args = {"command": "printf " + agent.trace.agent.name}
            else:
                await all_commands.wait()
                kind = "submit"
                args = {"summary": "team ready"}
            return vf.Segment(
                messages=[
                    vf.AssistantMessage(
                        tool_calls=[
                            vf.ToolCall(
                                id=f"{agent.trace.agent.name}-{len(agent.calls)}",
                                name=kind,
                                arguments=json.dumps(args),
                            )
                        ]
                    )
                ]
            )

        client = SimpleNamespace()
        agents = SimpleNamespace(
            **{
                f"agent_{i}": Agent(f"agent_{i}", vf.Sampling(max_tokens=256), reply)
                for i in range(1, 5)
            }
        )
        for a in vars(agents).values():
            a.ctx = Context(a.ctx.sampling, client)
            a.trace.num_input_tokens = 0
        row = {
            "id": "test",
            "question": "Solve it",
            "organization_hint": {
                "prompt": "agent_1 leads; agent_2 checks agent_3 and agent_4"
            },
        }
        e.row = row
        env = TMaxEnv(
            TMaxEnvConfig(
                taskset={"id": "tmax_subagent_async", "dataset": "/unused"},
                max_agents=4,
                max_concurrent_agents=4,
                max_output_tokens_per_agent=32,
            )
        )
        board = Board()
        board.unread_counts = AsyncMock(return_value={"agent_2": 1})
        with (
            patch(
                "tmax_subagent_async.environments.terminal.TerminalEpisode",
                return_value=e,
            ),
            patch(
                "tmax_subagent_async.environment.InMemoryMessaging",
                return_value=board,
            ),
        ):
            await asyncio.wait_for(
                env.run(TMaxTask(TMaxData(idx=0, name="test", row=row)), agents), 10
            )
        self.assertEqual(len(completed), 4)
        self.assertTrue(e.graded)
        self.assertTrue(e.session.client.closed)
        for a in vars(agents).values():
            self.assertTrue(a.trace.info["tmax"]["terminal"]["submitted"])
            self.assertIn("organization hint", a.task.data.system_prompt)
            self.assertNotIn("PRIVATE", str(a.calls))
            for messages, _ in a.calls:
                if isinstance(messages, list):
                    self.assertFalse(
                        any(
                            (
                                getattr(m, "role", None) == "tool"
                                and getattr(m, "name", None)
                                in ("check_notifications", "environment_event")
                                for m in messages
                            )
                        )
                    )


if __name__ == "__main__":
    unittest.main()
