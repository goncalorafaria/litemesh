"""Verifiers interaction adapter for the shared turn loop."""

import random
from contextlib import asynccontextmanager
from copy import copy
from dataclasses import replace
from typing import Any

import verifiers.v1 as vf
from verifiers.v1.dialects.chat import parse_message

from .inference import get_inference_engine_interface


class AgentTaskData(vf.TaskData):
    tools: list[dict[str, Any]] | None = None


class VerifiersTurns:
    """Bind a policy to an independent trace and sampling state per agent."""

    def __init__(self, task, policies, config, *, group_id=None):
        self.task = task
        self.policies = policies
        self.backend = get_inference_engine_interface(config, group_id=group_id)
        self.group_id = self.backend.group_id

    def record_results(self, agent, pending):
        """Verifiers records these when the next turn starts."""

    @asynccontextmanager
    async def open(self, agent, schemas):
        # Named slots have distinct policies. A shared role needs a private copy.
        policy = (
            getattr(self.policies, agent.slot)
            if agent.slot
            else copy(self.policies.member)
        )
        sampling = policy.ctx.sampling.model_copy(deep=True)
        policy.ctx = replace(policy.ctx, sampling=sampling)
        rng = None
        if agent.slot and getattr(sampling, "seed", None) is not None:
            index = int(agent.slot.removeprefix("agent_"))
            rng = random.Random(sampling.seed ^ index * 1511506077)
        first = agent.messages[0] if agent.messages else {}
        system = first.get("content") if first.get("role") == "system" else None
        agent_task = vf.Task(
            AgentTaskData(
                idx=self.task.data.idx,
                name=agent.id,
                prompt=None,
                system_prompt=system,
                tools=schemas,
            )
        )
        async with policy.interaction(agent_task) as interaction:
            agent.attach_trace(interaction.trace)
            yield interaction, sampling, rng

    async def turn(self, agent, connection, pending, remaining):
        interaction, sampling, rng = connection
        if remaining is not None:
            sampling.max_tokens = remaining
        if rng is not None:
            sampling.seed = rng.randrange(2**31)
        body = self.backend.request_body(
            agent.output_tokens, getattr(sampling, "extra_body", None)
        )
        if body:
            sampling.extra_body = body
        if pending is None:
            history = agent.messages
            if history and history[0].get("role") == "system":
                history = history[1:]
            if not history:
                raise ValueError("An agent needs an opening conversation")
            pending = [parse_message(message) for message in history]
        segment = await interaction.turn(pending)
        agent.update_from_trace(segment.terminated)
        if segment.terminated:
            return []
        return [
            call
            for message in segment.messages
            if isinstance(message, vf.AssistantMessage)
            for call in message.tool_calls or ()
        ]
