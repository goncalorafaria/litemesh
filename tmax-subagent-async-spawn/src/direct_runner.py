"""Runner adapter for callers that supply a chat model directly."""

from contextlib import nullcontext
from dataclasses import dataclass, field

import verifiers.v1 as vf

from litemesh.inference import Backend
from litemesh.runner import Runner

from .mesh import TerminalSpawnEpisode
from .model import ChatCompletionModel


@dataclass
class RunnerConfig:
    model: str
    max_output_tokens_per_agent: int = 65536
    max_turns_per_agent: int = 256
    max_agents: int = 33
    max_depth: int = 1
    temperature: float = 1.0
    output_tokenizer: str | None = None
    parent_prompt_file: str | None = None
    subagent_prompt_file: str | None = None
    spawn_mode: str = "async"
    terminal_mode: str = "streaming"
    inference_backend: Backend = "openai"
    max_tool_calls: int | None = None

    tools: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self):
        if self.max_output_tokens_per_agent < 1:
            raise ValueError("max_output_tokens_per_agent must be positive")
        if self.max_turns_per_agent < 1:
            raise ValueError("max_turns_per_agent must be positive")
        if self.max_agents < 1:
            raise ValueError("max_agents must be positive")
        if self.max_tool_calls is not None and self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be nonnegative")
        if self.max_depth < 0:
            raise ValueError("max_depth must be nonnegative")


class DirectTurns:
    """Adapt a chat client to the same turn loop used by Verifiers."""

    def __init__(self, model):
        self.model = model

    def open(self, agent, schemas):
        return nullcontext(schemas)

    async def turn(self, agent, schemas, pending, remaining):
        # With a shared token cap, request size no longer implies group progress.
        extra = (
            {"generated": agent.output_tokens}
            if isinstance(self.model, ChatCompletionModel)
            else {}
        )
        response = await self.model.complete(
            agent.messages, schemas, remaining, **extra
        )
        message = response["message"]
        agent.record_reply(message, response["output_tokens"])
        return [
            vf.ToolCall(id=call["id"], **call["function"])
            for call in message.get("tool_calls") or ()
        ]

    def record_results(self, agent, pending):
        agent.append_messages(
            {
                "role": "tool",
                "tool_call_id": result.tool_call_id,
                "content": result.content,
            }
            for result in pending
        )


class DirectSpawnRunner:
    """Compatibility API for existing scripted rollouts."""

    def __init__(self, config, model, terminal, *, store=None, budgets=None):
        self.mesh = TerminalSpawnEpisode(terminal, config, store=store, budgets=budgets)
        self.runner = Runner(self.mesh, DirectTurns(model))

    @property
    def agents(self):
        return list(self.mesh.agents.values())

    async def run(self, instruction):
        async with self.mesh:
            leader = await self.mesh.create_leader(instruction)
            [report] = await self.runner.run([leader])
            return report

    async def create(self, instructions, parent):
        if parent is None:
            return await self.mesh.create_leader(instructions)
        return await self.mesh.spawning.create(self.mesh, instructions, parent)

    async def dispatch(self, agent, name, args):
        return await self.mesh.execute(agent.id, name, args)

    async def wait(self, agent, timeout):
        return await self.mesh.wait(agent.id, timeout)

    def snapshot(self):
        return {
            "agents": [
                dict(
                    agent.report(),
                    parent_id=agent.parent_id,
                    depth=agent.depth,
                    messages=agent.messages,
                    output_tokens=agent.output_tokens,
                    turns=agent.turns,
                )
                for agent in self.agents
            ],
            "events": self.mesh.recorder.snapshot(),
        }
