import asyncio
import json
import unittest

from tmax_async_spawn.direct_runner import DirectSpawnRunner
from tmax_async_spawn.environment import SpawnEnvConfig


class Terminal:
    def __init__(self):
        self.client = self
        self.graded = False
        self.content = ""

    async def bash(self, command, timeout):
        self.content = command
        return {"stdout": self.content}

    async def start_command(self, owner, command, timeout=60):
        self.content = command
        return {"started": True, "command_id": "handle"}

    async def read_command(self, owner, command_id, wait_ms=0):
        return {"done": True, "has_more": False, "stdout": self.content, "command_id": command_id}

    async def submit(self, summary):
        self.graded = True


class Model:
    def __init__(self, mode):
        self.mode = mode
        self.started = asyncio.Event()

    async def complete(self, messages, tools, remaining):
        child = "Your parent is" in messages[0]["content"]
        step = sum(m["role"] == "tool" for m in messages)
        if child:
            await self.started.wait()
            calls = [("message", {"to": "agent_1", "text": "started"})]
            if self.mode == "bash":
                calls.append(("bash", {"command": "test"}))
            else:
                calls.extend([("bash_start", {"command": "test"}), ("bash_read", {"command_id": "handle"})])
            calls.append(("submit", {"summary": "done"}))
        else:
            calls = [("spawn", {"instructions": "work"}), ("wait", {"events": ["submission"]}),
                     ("read_messages", {}), ("read_submissions", {}), ("submit", {"summary": "finished"})]
            if step == 1:
                self.started.set()
        name, args = calls[step]
        assert name in [tool["function"]["name"] for tool in tools]
        return {"output_tokens": 1, "message": {"role": "assistant", "tool_calls": [
            {"id": str(step), "function": {"name": name, "arguments": json.dumps(args)}}]}}


class Tests(unittest.IsolatedAsyncioTestCase):
    async def test_modes(self):
        for mode in ("bash", "streaming"):
            terminal = Terminal()
            runner = DirectSpawnRunner(SpawnEnvConfig(podman_registry="http://test", terminal_mode=mode), Model(mode), terminal)
            result = await asyncio.wait_for(runner.run("task"), 2)
            self.assertTrue(result["submitted"], result)
            self.assertTrue(terminal.graded)
            replies = [json.loads(m["content"]) for m in runner.agents[0].messages if m["role"] == "tool"]
            self.assertEqual(replies[0]["agent_id"], "agent_2")
            self.assertEqual(replies[1]["unread_submissions"], 1)
            self.assertEqual(replies[1]["unread_by_sender"], {"agent_2": 1})
            self.assertEqual(replies[3]["submissions"][0]["summary"], "done")

    async def test_parent_reads_child_command_before_child_submits(self):
        runner = DirectSpawnRunner(SpawnEnvConfig(podman_registry="http://test"), None, Terminal())
        parent = await runner.create("task", None)
        child = await runner.create("work", parent)
        started = await runner.dispatch(child, "bash_start", {"command": "test"})
        reply = await runner.dispatch(parent, "bash_read", {"command_id": started["command_id"]})
        self.assertEqual(reply["stdout"], "test")
        result = await runner.dispatch(child, "submit", {"summary": "finished"})
        self.assertTrue(result["submitted"])

    async def test_wait(self):
        runner = DirectSpawnRunner(SpawnEnvConfig(podman_registry="http://test"), None, Terminal())
        root = await runner.create("task", None)
        worker = await runner.create("work", root)
        self.assertEqual((await runner.wait(root, 0))["reason"], "timeout")
        waiting = asyncio.create_task(runner.wait(root, 1))
        await asyncio.sleep(0)
        worker_wait = asyncio.create_task(runner.wait(worker, 1))
        self.assertEqual((await waiting)["reason"], "all_waiting")
        await runner.dispatch(root, "message", {"to": worker.id, "text": "continue"})
        self.assertEqual((await worker_wait)["reason"], "inbox")
