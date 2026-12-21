"""Inference backends and the Verifiers chat-completion harness."""

from dataclasses import dataclass, field
from typing import Literal
from uuid import uuid4

import httpx
from openai import AsyncOpenAI, BadRequestError
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.harnesses.null import NullHarness, NullHarnessConfig
from verifiers.v1.runtimes import ProgramResult

Backend = Literal["openai", "vllm", "gvllm"]


def new_group_id() -> str:
    return uuid4().hex


class VLLM:
    """Plain OpenAI-compatible requests."""

    group_id = None

    def request_body(self, output_tokens: int, extra_body: dict | None = None) -> dict:
        return dict(extra_body or {})


@dataclass(frozen=True)
class GVLLM:
    """One immutable scheduling group per rollout, shared by all its agents."""

    group_size: int
    group_id: str = field(default_factory=new_group_id)

    def __post_init__(self):
        if not self.group_id or self.group_size < 1:
            raise ValueError("gVLLM requires a group ID and positive group size")

    def request_body(self, output_tokens: int, extra_body: dict | None = None) -> dict:
        body = dict(extra_body or {})
        body["vllm_xargs"] = {
            **(body.get("vllm_xargs") or {}),
            "group_id": self.group_id,
            "group_size": self.group_size,
            "group_progress": output_tokens,
        }
        return body


def get_inference_engine_interface(
    config, *, group_id: str | None = None
) -> VLLM | GVLLM:
    """An explicit ID joins an existing group, otherwise use the configured backend."""
    backend = config.inference_backend
    if backend not in ("openai", "vllm", "gvllm"):
        raise ValueError(f"Unknown inference backend: {backend}")
    if group_id is not None:
        return GVLLM(config.max_agents, group_id)
    if backend == "gvllm":
        return GVLLM(config.max_agents)
    return VLLM()


class ChatCompletionHarness(NullHarness):
    SUPPORTS_MCP = False

    def __init__(self, config: NullHarnessConfig):
        super().__init__(config)
        # A harness can be shared by agents. Keep connections scoped to a trace
        # so cleanup of one finished agent cannot interrupt another's request.
        self._clients = {}

    async def setup(self, runtime):
        pass  # No executable/dependency bootstrap for an in-process driver.

    async def launch(
        self,
        ctx,
        trace,
        runtime,
        endpoint,
        secret,
        mcp_urls,
        data,
        tool_interception_url=None,
    ):
        if mcp_urls:
            raise ValueError("ChatCompletionHarness does not support MCP servers")
        client = self._clients.get(trace.id)
        if client is None:
            # Always use the interception endpoint, never vLLM directly: native
            # rendering, sampled-token masks and training logprobs live there.
            client = AsyncOpenAI(
                base_url=endpoint,
                api_key=secret,
                timeout=httpx.Timeout(None, connect=5.0),
            )
            self._clients[trace.id] = client
        system, prompt = self.resolve_prompt(data)
        messages = [{"role": "system", "content": system}] if system else []
        if isinstance(prompt, str):
            messages.append({"role": "user", "content": prompt})
        elif prompt is not None:
            messages.extend(message_to_wire(message) for message in prompt)
        # Match null/program.py's request. Sampling and token allowance remain
        # native interception settings; a JSON action ends this one segment.
        schemas = data.tools
        try:
            await client.chat.completions.create(
                model=ctx.model, messages=messages, tools=schemas
            )
        except BadRequestError as error:
            # Native interception seals context exhaustion as a budget stop,
            # then returns HTTP 400 to halt the driver. Do not turn that signal
            # back into a HarnessError; unrelated provider 400s still fail.
            if "Prompt length (" in str(
                error
            ) and "exceeds maximum context length" in str(error):
                trace.stop_condition = "context_length"
            elif trace.stop_condition != "context_length":
                raise
        return ProgramResult(exit_code=0, stdout="", stderr="")

    async def cleanup(self, trace, runtime):
        client = self._clients.pop(trace.id, None)
        if client is not None:
            await client.close()
