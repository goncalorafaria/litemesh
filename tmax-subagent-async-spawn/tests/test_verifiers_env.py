import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import verifiers.v1 as vf
from aiohttp import web
from tmax_async_spawn import SpawnEnv, load_environment
from tmax_async_spawn.basic_inference_demo import run
from tmax_async_spawn.mesh import TerminalSpawnEpisode, TerminalSpawnMesh
from tmax_async_spawn.terminal import PodmanFleet

from agent_terminal import TerminalEnv
from agent_terminal import load_environment as load_team
from agent_terminal.mesh import TerminalEpisode


class FakeTerminal:
    instances = 0

    def __init__(self, gateway, row):
        type(self).instances += 1
        self.graded = False

    async def start(self):
        pass

    async def close(self):
        pass

    async def submit(self, summary):
        assert not self.graded, "duplicate grading"
        self.graded = True

    def result(self):
        return {"graded": self.graded, "score": 0.75 if self.graded else None}


@asynccontextmanager
async def fake_session(env, row):
    terminal = FakeTerminal(None, row)
    try:
        yield terminal
    finally:
        await terminal.close()


class ExamplePeers(TerminalEpisode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.peer = replace(
            self.peer,
            starting_messages=[
                self.peer.starting_messages[0],
                {"role": "user", "content": "Inspect the directory."},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "example",
                            "type": "function",
                            "function": {
                                "name": "bash_start",
                                "arguments": '{"command":"pwd"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "example",
                    "name": "bash_start",
                    "content": "started",
                },
                {"role": "assistant", "content": "Started the check."},
                self.peer.starting_messages[-1],
            ],
        )


class ReportsOnly(TerminalSpawnEpisode):
    def watchers_for(self, agent):
        return [] if agent.parent_id else self.submissions.watchers()


class ReportsOnlyMesh(TerminalSpawnMesh):
    episode_type = ReportsOnly


class ReportsOnlyEnv(SpawnEnv):
    mesh_type = ReportsOnlyMesh


class NativeEpisodeTest(unittest.IsolatedAsyncioTestCase):
    async def model_reply(self, request):
        body = await request.json()
        self.requests.append(body)
        child = body["messages"][1]["content"] == "check it"
        step = sum(m["role"] == "tool" for m in body["messages"])
        if self.mode == "peers":
            await self.barrier.wait()
            name, args = "submit", {"summary": "done"}
        elif child:
            name, args = "submit", {"summary": "checked"}
        elif step == 0:
            name, args = "spawn", {"instructions": "check it"}
        elif step == 1 and self.mode == "async":
            name, args = "wait", {"timeout_seconds": 3}
        else:
            name, args = "submit", {"summary": "finished"}
        msg = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": uuid4().hex,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }
        return web.json_response(
            {
                "id": uuid4().hex,
                "model": "test",
                "object": "chat.completion",
                "created": 1,
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 4,
                    "total_tokens": 24,
                },
                "choices": [
                    {"index": 0, "finish_reason": "tool_calls", "message": msg}
                ],
            }
        )

    async def test_fixed_peers(self):
        self.barrier = asyncio.Barrier(4)
        await self.check_episode("peers")

    async def test_peer_chat_template_reaches_model_once(self):
        self.barrier = asyncio.Barrier(4)
        await self.check_episode("peers", examples=True)
        for request in self.requests:
            history = request["messages"]
            self.assertEqual(
                [m["role"] for m in history],
                ["system", "user", "assistant", "tool", "assistant", "user"],
            )
            self.assertEqual(
                history[2]["tool_calls"][0]["id"], history[3]["tool_call_id"]
            )
            self.assertEqual(history[3]["content"], "started")

    async def test_native_spawn_episode(self):
        await self.check_episode("async")

    async def test_native_blocking_spawn_episode(self):
        await self.check_episode("sync")

    async def test_custom_mesh_controls_verifiers_tool_schemas(self):
        await self.check_episode("async", reports_only=True)
        for request in self.requests:
            tools = {
                item["function"]["name"]: item["function"] for item in request["tools"]
            }
            if request["messages"][1]["content"] == "check it":
                self.assertNotIn("wait", tools)
            else:
                events = tools["wait"]["parameters"]["properties"]["events"]
                self.assertEqual(events["items"]["enum"], ["submission"])

    async def check_episode(self, mode, *, reports_only=False, examples=False):
        self.mode = mode
        self.requests = []
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.model_reply)
        server = web.AppRunner(app)
        await server.setup()
        self.addAsyncCleanup(server.cleanup)
        site = web.TCPSite(server, "127.0.0.1", 0)
        await site.start()
        with (
            TemporaryDirectory() as directory,
            patch.object(PodmanFleet, "session", fake_session),
        ):
            path = Path(directory)
            row = {"id": "example", "question": "Check the task"}
            dataset = path / "tasks.jsonl"
            dataset.write_text(json.dumps(row) + "\n")
            config = {
                "model": "test",
                "spawn_mode": mode,
                "input_path": str(dataset),
                "output_path": str(path / "result.json"),
                "model_url": f"http://127.0.0.1:{server.addresses[0][1]}/v1",
                "podman_registry": "http://example",
                "inference_backend": "gvllm",
                "max_agents": 3,
                "max_turns_per_agent": 6,
                "leader_hint": "Delegate.",
                "timeout_seconds": 60,
            }
            env = load_environment(str(dataset), "http://example", max_agents=3)
            self.assertEqual(next(iter(env.taskset.load())).data.row, row)
            FakeTerminal.instances = 0
            if mode == "peers":
                config.pop("spawn_mode")
                config.pop("leader_hint")
                config["max_agents"] = 4
                peer_env = load_team(
                    str(dataset), "http://example", inference_backend="gvllm"
                )
                self.assertIsInstance(vf.load_environment(peer_env.config), TerminalEnv)
                if examples:
                    peer_env.mesh.episode_type = ExamplePeers
                async with peer_env.serving(), asyncio.timeout(25):
                    await run(config, row=row, env=peer_env)
                result = json.loads((path / "result.json").read_bytes())
                self.assertEqual(FakeTerminal.instances, 1)
                self.assertEqual(len(self.requests), 4)
                self.assertEqual(len(result["episode"]["traces"]), 4)
                self.assertNotIn("parent", result)
                for agent in result["agents"]:
                    call, reply = agent["messages"][-2:]
                    self.assertEqual(reply["role"], "tool")
                    self.assertEqual(reply["tool_call_id"], call["tool_calls"][0]["id"])
                self.assertEqual(
                    [a["agent_id"] for a in result["agents"] if a["submitted"]],
                    [result["submitted_by"]],
                )
                for trace in result["episode"]["traces"]:
                    self.assertEqual(trace["rewards"]["success"]["score"], 0.75)
                for request in self.requests:
                    tools = {t["function"]["name"] for t in request["tools"]}
                    self.assertTrue(
                        {"message", "wait", "bash_start", "bash_read", "submit"}
                        <= tools
                    )
                    self.assertFalse({"spawn", "read_submissions"} & tools)
                    self.assertEqual(
                        request["messages"][-1]["content"], row["question"]
                    )
                    self.assertEqual(
                        request["vllm_xargs"]["group_id"], result["scheduling_group_id"]
                    )
                    self.assertEqual(request["vllm_xargs"]["group_size"], 4)
                return
            if not reports_only:
                await run(config, row=row)
            else:
                settings = env.config.model_copy(update={"inference_backend": "gvllm"})
                custom = ReportsOnlyEnv(settings)
                async with custom.serving():
                    await run(config, row=row, env=custom)
            result = json.loads((path / "result.json").read_bytes())
            self.assertTrue(result["episode"]["ok"], result.get("error"))
            self.assertEqual(FakeTerminal.instances, 1)
            self.assertEqual(
                [m["parent_id"] for m in result["agents"]], [None, "agent_1"]
            )
            self.assertEqual(len(result["episode"]["traces"]), 2)
            self.assertEqual(result["terminal"]["score"], 0.75)
            self.assertEqual(
                {r["vllm_xargs"]["group_id"] for r in self.requests},
                {result["scheduling_group_id"]},
            )
            self.assertIn("Delegate.", self.requests[0]["messages"][1]["content"])
            self.assertTrue(
                any(r["vllm_xargs"]["group_progress"] > 0 for r in self.requests)
            )
            if mode == "sync":
                self.assertEqual(len(self.requests), 3)
                report = json.loads(self.requests[-1]["messages"][-1]["content"])
                self.assertEqual(report["summary"], "checked")
                self.assertTrue(report["submitted"])
                tools = {t["function"]["name"] for t in self.requests[0]["tools"]}
                self.assertEqual(tools, {"bash", "submit", "spawn"})
            for trace in result["episode"]["traces"]:
                self.assertEqual(trace["rewards"]["success"]["score"], 0.75)
