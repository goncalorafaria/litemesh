import asyncio
import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

import httpx
import verifiers.v1 as vf
from aiohttp import web
from aiohttp.test_utils import TestServer
from helpers import Agent
from openai import AsyncOpenAI
from vmax import (
    VMaxConfig,
    VMaxJudge,
    VMaxTaskset,
    load_environment,
    rubric_tasks,
)
from vmax.mesh import FINAL_WARNING, load_template


def call(name, **args):
    return {
        "id": name,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def completion(*calls, content=None, reasoning=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    if reasoning:
        message["reasoning_content"] = reasoning
    return httpx.Response(
        200,
        json={
            "id": "r",
            "object": "chat.completion",
            "created": 1,
            "model": "test",
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if calls else "stop",
                }
            ],
        },
    )


def submit(index=0, **kwargs):
    return call(
        "submit", rubric_id=index, label="pass", feedback="Evidence found.", **kwargs
    )


def client(handler):
    return AsyncOpenAI(
        api_key="test",
        base_url="http://model.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


async def vf_reply(policy, prompt):
    c = submit()
    return vf.Segment(
        messages=[
            vf.AssistantMessage(tool_calls=[vf.ToolCall(id=c["id"], **c["function"])])
        ]
    )


class VMaxTests(IsolatedAsyncioTestCase):
    async def test_verifiers(self):
        env = load_environment("unused")
        task = next(rubric_tasks("request", "PRIVATE", ["check"]))
        policy = Agent("agent_1", vf.Sampling(max_tokens=32768), vf_reply)
        await env.start()
        try:
            await env.run(task, SimpleNamespace(agent_1=policy))
            await env.finalize(task, SimpleNamespace(traces=[policy.trace]))
        finally:
            await env.stop()
        self.assertEqual(len(policy.calls), 1)
        self.assertEqual(policy.trace.metrics["accepted"], 1)
        self.assertEqual(policy.trace.info["verdict"]["label"], "pass")
        self.assertNotIn("PRIVATE", str(policy.calls))
        self.assertEqual(
            [t["function"]["name"] for t in policy.task.data.tools],
            ["trace_inspection", "submit"],
        )

    async def test_independent_rollouts(self):
        self.barrier = asyncio.Barrier(2)
        terminal = AsyncMock()
        terminal.execute.return_value = {
            "stdout": "x" * 3020,
            "stderr": "e" * 2400,
            "success": True,
            "private": "hidden",
        }
        async with client(self.inspect_then_submit) as model:
            result = await asyncio.wait_for(
                VMaxJudge(model, terminal=terminal).evaluate(
                    input="test {name}",
                    output="SECRET",
                    rubrics=["alpha", "beta"],
                    model="test",
                ),
                10,
            )
        self.assertEqual([j["rubric_index"] for j in result["judgments"]], [0, 1])
        a, b = terminal.execute.await_args_list
        self.assertIsNot(a.kwargs["asset_store"], b.kwargs["asset_store"])
        for entry in (a, b):
            self.assertEqual(entry.kwargs["contents"], "SECRET")
            self.assertEqual(entry.kwargs["truncation"], 2000)

    async def inspect_then_submit(self, request):
        data = json.loads(request.content)
        self.assertEqual(data["max_tokens"], 32768)
        self.assertTrue(data["chat_template_kwargs"]["enable_thinking"])
        messages = data["messages"]
        self.assertNotIn("SECRET", str(messages))
        prompt = messages[1]["content"]
        self.assertIn("test {name}", prompt)
        index = int("beta" in prompt)
        self.assertIn(f'"rubric_id": "{index}"', prompt)
        if len(messages) == 2:
            await self.barrier.wait()
            return completion(call("trace_inspection", command="head"))
        self.assertEqual(len(messages), 4)
        result = json.loads(messages[-1]["content"])
        self.assertNotIn("private", result)
        self.assertEqual(len(result["stdout"]), 2000)
        self.assertEqual(len(result["stderr"]), 2000)
        return completion(submit(index))

    async def test_retry_failed_only(self):
        attempts = []
        replies = [
            completion(submit()),
            completion(content='{"label":"pass","feedback":"not a submit"}'),
            completion(
                reasoning="<tool_call><function=submit><parameter=rubric_id>1</parameter><parameter=label>fail</parameter><parameter=feedback>Missing proof</parameter></function></tool_call>"
            ),
        ]
        async with client(AsyncMock(side_effect=replies)) as model:
            result = await VMaxJudge(model).evaluate(
                input="q", output="a", rubrics=["a", "b"], model="m", attempts=attempts
            )
        self.assertEqual([a["rubric_indices"] for a in attempts], [[0, 1], [1]])
        self.assertEqual([j["label"] for j in result["judgments"]], ["pass", "fail"])

    async def test_invalid_submission(self):
        env = load_environment("unused")
        task = next(rubric_tasks("q", "a", ["criterion"]))
        async with env.create_mesh(task) as ep:
            for index, label, feedback in [
                (True, "pass", "a"),
                (1, "pass", "a"),
                (0, "PASS", "a"),
                (0, "fail", "  "),
                (0, "fail", 23),
            ]:
                reply = await ep.dispatch(
                    "judge",
                    "submit",
                    {"rubric_id": index, "feedback": feedback, "label": label},
                )
                self.assertIn("error", reply)
                self.assertIsNone((await ep.result())["label"])
            self.assertFalse(ep.judgment.submissions.all_completed)

    async def test_gateway_and_cache(self):
        self.gateway_calls = []
        app = web.Application()
        app.router.add_post("/search", self.gateway)
        app.router.add_post("/terminal", self.gateway)
        async with TestServer(app) as server:
            env = load_environment("unused", tool_server_url=str(server.make_url("/")))
            task = next(rubric_tasks("question", "private answer", ["verify"]))
            async with env.create_mesh(task) as ep:
                await ep.dispatch("judge", "trace_inspection", {"command": "head"})
                await ep.dispatch(
                    "judge",
                    "trace_inspection",
                    {"command": "browse https://example.test | head"},
                )
                key = ep.judgment.assets.get_id_by_url("https://example.test")
                await ep.dispatch(
                    "judge", "trace_inspection", {"command": f"cat {key} | tail"}
                )
        self.assertEqual(
            self.gateway_calls,
            [
                {"command": "head", "contents": "private answer", "truncation": 2000},
                {
                    "mode": "url",
                    "model_path": "localsearch:frontier-science",
                    "url": "https://example.test",
                },
                {"command": "head", "contents": "cached source", "truncation": 2000},
                {"command": "tail", "contents": "cached source", "truncation": 2000},
            ],
        )

    async def gateway(self, request):
        self.gateway_calls.append(await request.json())
        return web.json_response(
            {"success": True, "data": {"content": "cached source"}, "stdout": "ok"}
        )

    async def test_concurrent_inspections_in_call_order(self):
        self.barrier = asyncio.Barrier(2)
        terminal = AsyncMock()
        terminal.execute.side_effect = self.parallel_inspection
        calls = [
            call("trace_inspection", command=command) for command in ("head", "tail")
        ]
        calls[1]["id"] = "second"
        async with client(
            AsyncMock(side_effect=[completion(*calls), completion(submit())])
        ) as model:
            result = await asyncio.wait_for(
                VMaxJudge(model, terminal=terminal).evaluate(
                    input="q", output="a", rubrics=["criterion"], model="judge"
                ),
                5,
            )
        trace = result["judgments"][0]["trace"]["messages"]
        self.assertEqual(
            [json.loads(m["content"])["stdout"] for m in trace[3:5]], ["head", "tail"]
        )

    async def parallel_inspection(self, command, **kwargs):
        await self.barrier.wait()
        if command == "head":
            await asyncio.sleep(0.01)
        return {"stdout": command, "success": True}

    async def test_budget(self):
        terminal = AsyncMock()
        terminal.execute.return_value = {"stdout": "a"}
        inspect = call("trace_inspection", command="head")
        replies = [
            completion(inspect, submit()),
            completion(inspect),
            completion(submit()),
        ]
        task = next(rubric_tasks("q", "a", ["c"]))
        async with client(AsyncMock(side_effect=replies)) as model:
            judge = VMaxJudge(model, VMaxConfig(max_tool_calls=1), terminal=terminal)
            self.assertEqual((await judge.rollout(task, "test"))["route"], "invalid")
            terminal.execute.assert_not_awaited()
            result = await judge.rollout(task, "test")
            self.assertEqual(result["route"], "invalid")
            self.assertTrue(
                result["trace"]["messages"][-2]["content"].endswith(FINAL_WARNING)
            )

    async def test_partial_failure(self):
        for n in [4, 5]:
            replies = [completion(submit(i)) for i in range(n - 1)] + [
                completion(content="no verdict")
            ]
            async with client(AsyncMock(side_effect=replies)) as model:
                judge = VMaxJudge(model, VMaxConfig(rubric_max_retries=0))
                run = judge.evaluate(
                    input="q", output="a", rubrics=["c"] * n, model="test"
                )
                if n == 4:
                    with self.assertRaises(RuntimeError):
                        await run
                else:
                    self.assertEqual((await run)["failed_rubric_indices"], [4])


def test_taskset_and_prompt(tmp_path):
    path = tmp_path / "rows.jsonl"
    row = {"input": "q", "output": "a", "rubrics": ["one", "two"]}
    path.write_text((json.dumps(row) + "\n") * 2)
    env = load_environment(path)
    tasks = list(VMaxTaskset(env.config.taskset).load())
    assert [(t.data.idx, t.data.rubric_index) for t in tasks] == [
        (0, 0),
        (1, 1),
        (2, 0),
        (3, 1),
    ]
    try:
        load_template(path)
    except ValueError:
        return
    raise AssertionError("unrecognized template accepted")
