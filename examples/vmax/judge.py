"""JudgeAPI-style batches over the same LiteMesh episodes as Verifiers."""

import asyncio
import json
import re
from contextlib import nullcontext
from uuid import uuid4

import aiohttp
import httpx
import verifiers.v1 as vf
from openai import APIConnectionError, AsyncOpenAI, InternalServerError

from litemesh.runner import Runner

from .environment import VMaxConfig, rubric_tasks
from .mesh import VMaxMesh, create_terminal, load_template


def qwen_calls(text):
    """Some endpoints leave Qwen tool blocks in content or reasoning."""
    calls = []
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL):
        match = re.fullmatch(r"<function=([^\s>]+)>(.*?)</function>", block, re.DOTALL)
        if match:
            name, body = match.groups()
            args = {
                key.strip(): value.strip()
                for key, value in re.findall(
                    r"<parameter=([^>]+)>(.*?)</parameter>", body, re.DOTALL
                )
            }
        else:
            try:
                payload = json.loads(block)
            except ValueError:
                continue
            if not isinstance(payload, dict) or not isinstance(
                payload.get("name"), str
            ):
                continue
            name, args = payload["name"], payload.get("arguments", {})
        calls.append(
            {
                "id": uuid4().hex,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                },
            }
        )
    return calls


class JudgeTurns:
    def __init__(self, client, model, config):
        self.client = client
        self.model = model
        self.config = config

    def open(self, agent, schemas):
        return nullcontext(schemas)

    async def turn(self, agent, schemas, pending, remaining):
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=agent.messages,
            tools=schemas,
            tool_choice="auto",
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        )
        choice = response.choices[0]
        message = choice.message.model_dump(exclude_none=True)
        if not message.get("tool_calls") and choice.finish_reason != "length":
            text = message.get("content") or message.get("reasoning_content") or ""
            if calls := qwen_calls(text):
                message["tool_calls"] = calls
                message["content"] = ""
                if "reasoning_content" in message:
                    message["reasoning_content"] = message[
                        "reasoning_content"
                    ].partition("<tool_call>")[0]
        agent.record_reply(
            message, response.usage.completion_tokens if response.usage else 0
        )
        if choice.finish_reason == "length":
            return []
        return [
            vf.ToolCall(id=call["id"], **call["function"])
            for call in message.get("tool_calls", [])
        ]

    def record_results(self, agent, pending):
        agent.append_messages(
            {"role": "tool", "tool_call_id": item.tool_call_id, "content": item.content}
            for item in pending
        )


def transient(error):
    if isinstance(error, ExceptionGroup):
        return all(transient(child) for child in error.exceptions)
    if error.__cause__ is not None and transient(error.__cause__):
        return True
    return isinstance(
        error,
        (
            TimeoutError,
            ConnectionError,
            aiohttp.ClientConnectionError,
            APIConnectionError,
            httpx.TransportError,
            InternalServerError,
        ),
    )


class VMaxJudge:
    """Keep the HTTP client shared. Recreate all private state on every attempt."""

    def __init__(self, client, config=None, *, terminal=None):
        self.config = config or VMaxConfig()
        self.terminal = terminal or create_terminal(self.config)
        self.template = load_template(self.config.prompt_template_path)
        self.client = client

    async def rollout(self, task, model):
        for attempt in range(3):
            try:
                async with VMaxMesh(
                    task, self.config, terminal=self.terminal, template=self.template
                ) as mesh:
                    await mesh.create_agents()
                    await Runner(
                        mesh, JudgeTurns(self.client, model, self.config)
                    ).run()
                    result = await mesh.result()
                    agent = mesh.agents["judge"]
                    result["trace"] = {
                        "messages": agent.messages,
                        "status": agent.status,
                        "output_tokens": agent.output_tokens,
                    }
                    return result
            except Exception as error:
                if not transient(error):
                    raise
                if attempt == 2:
                    return {
                        "route": "invalid",
                        "rubric_index": task.data.rubric_index,
                        "trace": {"error": str(error)},
                    }
                await asyncio.sleep(2 * (attempt + 1))

    async def evaluate(
        self, *, input, output, rubrics, model=None, web_pages=None, attempts=None
    ):
        model = model or self.config.served_model
        if not model:
            raise ValueError("Provide model or load a VMAX serving profile")
        record_id = f"judge-{uuid4()}"
        tasks = list(
            rubric_tasks(
                input, output, rubrics, record_id=record_id, web_pages=web_pages
            )
        )
        pending = set(range(len(tasks)))
        accepted = {}
        async with asyncio.timeout(self.config.evaluation_timeout):
            for attempt in range(self.config.rubric_max_retries + 1):
                async with asyncio.TaskGroup() as group:
                    jobs = [
                        group.create_task(self.rollout(tasks[i], model))
                        for i in sorted(pending)
                    ]
                results = [job.result() for job in jobs]
                if attempts is not None:
                    attempts.append(
                        {
                            "attempt": attempt + 1,
                            "rubric_indices": sorted(pending),
                            "judgments": results,
                        }
                    )
                for result in results:
                    if result["route"] == "submit":
                        index = result["rubric_index"]
                        accepted[index] = result
                        pending.remove(index)
                if not pending:
                    break
        if (
            not accepted
            or len(pending) / len(tasks) > self.config.max_failed_rubric_fraction
        ):
            raise RuntimeError(f"Unfinished VMAX rubric indices: {sorted(pending)}")
        return {
            "record_id": record_id,
            "model": model,
            "rubric_mode": "pengin_submit",
            "failed_rubric_indices": sorted(pending),
            "judgments": [accepted[i] for i in sorted(accepted)],
        }


async def judge(
    *,
    base_url,
    model=None,
    input,
    output,
    rubrics,
    config=None,
    api_key="EMPTY",
    **kwargs,
):
    """Run a request against an OpenAI-compatible server. Pass its /v1 URL."""
    config = config or VMaxConfig()
    async with AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=httpx.Timeout(
            config.model_timeout, connect=min(config.model_timeout, 30)
        ),
        max_retries=config.max_retries,
    ) as client:
        return await VMaxJudge(client, config).evaluate(
            input=input, output=output, rubrics=rubrics, model=model, **kwargs
        )
