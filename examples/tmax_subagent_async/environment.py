"""One Verifiers episode is one team; each seat has its own model trace.

The environment owns team state, messaging, waits, and terminal tools. Verifiers owns per-seat
model calls, trace capture, and episode persistence. Prime-RL sees all seat
traces from one episode together.
"""

from __future__ import annotations

import asyncio
import json
import random
import secrets
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import Field

from litemesh.names import public_agent_names

from .dispatch import ToolDispatcher
from .messaging import AgentInbox, InMemoryMessaging, MessagingTools
from .resources import load_prompt, render_prompt
from .state import TeamMemberState, TeamState
from .terminal_tools import TerminalTools


class TMaxData(vf.TaskData):
    row: dict[str, Any]
    "Verifier row; only the env sees this, never a seat task."


class TMaxSeatData(vf.TaskData):
    communication_tools: list[dict[str, Any]] | None = None


class TMaxTask(vf.Task[TMaxData]):
    pass


class TMaxTasksetConfig(vf.TasksetConfig):
    dataset: str = Field(min_length=1)
    split: str = "train"


class TMaxTaskset(vf.Taskset[TMaxTask, TMaxTasksetConfig]):
    def load(self):
        path = Path(self.config.dataset)
        if path.is_dir():
            path = path / f"{self.config.split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8") as source:
            for idx, line in enumerate(source):
                if not line.strip():
                    continue
                row = json.loads(line)
                if "question" not in row:
                    raise ValueError(f"{path}:{idx + 1}: missing question or answer")
                yield TMaxTask(
                    TMaxData(
                        idx=idx, name=str(row.get("id", idx)), prompt=None, row=row
                    )
                )


class TMaxEnvConfig(vf.EnvConfig):
    agent_1: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    agent_2: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    agent_3: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    agent_4: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    terminal_execution: Literal["concurrent", "native_streaming"] = "concurrent"
    max_agents: Literal[4] = 4
    agent_name_pool_size: int | None = Field(None, ge=18, le=65536)
    context_exhaustion_penalty: float = Field(0.0, ge=0.0, le=1.0)
    context_tokens: int = Field(131072, ge=512)
    max_output_tokens_per_agent: int = Field(65536, ge=1)
    max_tool_calls: int | None = Field(None, ge=0)
    inbox_limit: int = Field(16, ge=1, le=1000)
    message_chars: int = Field(4096, ge=1, le=65536)
    peer_context_chars: int | None = Field(None, ge=1)
    seed: int = 0


class TMaxEnv(vf.Env[TMaxEnvConfig]):
    async def run(self, task: TMaxTask, agents: vf.Agents) -> None:
        if (
            not isinstance(task.data.row.get("question"), str)
            or not task.data.row["question"].strip()
        ):
            raise ValueError("Task question must be nonempty")
        await TeamRunner(self.config, task, agents).run()

    async def finalize(self, task: TMaxTask, episode: vf.Episode) -> None:
        await self._finalize_team(task, episode)

    async def _finalize_team(self, task: TMaxTask, episode: vf.Episode) -> None:
        by_name = {
            trace.info["tmax"].get("public_name", trace.agent.name): trace
            for trace in episode.traces
        }
        if not by_name or len(by_name) != len(episode.traces):
            raise ValueError("missing or duplicate agent trace")
        facts = next(iter(by_name.values())).info["tmax"]
        roster = facts["members"]
        if any((name not in by_name for name in roster)):
            raise ValueError("team has missing trace")
        grades = {}
        for name, trace in by_name.items():
            grades[name] = trace.info["tmax"]["terminal"]["win"]
            trace.record_metric("individual_correct", float(grades[name]))
        team_success = float(any((grades[name] for name in roster)))
        for name, trace in by_name.items():
            reward = team_success
            context_exhausted = trace.stop_condition == "context_length" or any(
                (
                    event.get("event") == "context_budget_stop"
                    and event.get("agent") == name
                    for event in facts.get("events", [])
                )
            )
            context_penalty = self.config.context_exhaustion_penalty * float(
                context_exhausted
            )
            reward -= context_penalty
            trace.record_metric("context_exhausted", float(context_exhausted))
            trace.record_metric("applied_context_penalty", context_penalty)
            trace.record_reward("success", reward)
            trace.record_metric("team_success", team_success)
            trace.record_metric(
                "mean_agent_correct", sum(grades.values()) / len(grades)
            )
            trace.record_metric("participant_count", float(len(by_name)))
            if facts.get("agent_name_pool_size") is not None:
                trace.record_metric(
                    "agent_name_pool_size", float(facts["agent_name_pool_size"])
                )
            trace.record_metric(
                "voluntary_messages", float(facts["voluntary_messages"])
            )
            trace.record_metric("direct_messages", float(facts["direct_messages"]))
            trace.record_metric("broadcasts", float(facts["broadcasts"]))
            trace.record_metric("tool_calls", float(trace.info["tmax"]["tool_calls"]))
            for key, value in trace.info["tmax"].get("latency", {}).items():
                trace.record_metric(key, float(value))
            for key, value in facts["counters"].items():
                trace.record_metric(key, float(value))
            own_events = [
                event for event in facts.get("events", []) if event.get("agent") == name
            ]
            waits = [event for event in own_events if event["event"] == "agent_wait"]
            trace.record_metric("wait_count", float(len(waits)))


class TeamRunner:
    """Own the state and execution of one fixed team rollout."""

    def __init__(self, config: TMaxEnvConfig, task: TMaxTask, agents: vf.Agents):
        self.config = config
        self.task = task
        self.agents = agents

    async def setup(self) -> None:
        self.row = self.task.data.row
        self.seed = (
            int(self.row["evaluation_seed"])
            if "evaluation_seed" in self.row
            else secrets.randbits(64) ^ self.config.seed
        )
        self.aliases = public_agent_names(
            self.seed, self.config.max_agents, self.config.agent_name_pool_size
        )
        self.slots_by_name = {public: slot for slot, public in self.aliases.items()}
        self.names = tuple(self.aliases.values())
        self.partner_orders = {}
        for index, name in enumerate(self.names):
            peers = [peer for peer in self.names if peer != name]
            random.Random(self.seed ^ (index + 1) * 184843746).shuffle(peers)
            self.partner_orders[name] = peers
        self.messaging = InMemoryMessaging(self.names)
        self.events: list[dict[str, Any]] = []
        self.members = {
            name: TeamMemberState(
                name=name,
                slot=self.slots_by_name[name],
                inbox=AgentInbox(
                    name,
                    self.messaging,
                    [peer for peer in self.names if peer != name],
                    read_limit=self.config.inbox_limit,
                    message_chars=self.config.message_chars,
                    context_chars=self.config.peer_context_chars,
                    events=self.events,
                ),
            )
            for name in self.names
        }
        self.voluntary_messages: list[dict[str, str]] = []
        self.counters = {"inbox_reads": 0, "nonempty_inbox_reads": 0}
        self.terminal_tools = TerminalTools(
            self.row,
            self.config.terminal_execution,
            members=self.members,
            events=self.events,
        )
        self.experiment = self.terminal_tools.episode
        self.team = TeamState(self.members, self.experiment, self.events)
        self.messaging_tools = MessagingTools(self.team, self.voluntary_messages)
        self.dispatcher = ToolDispatcher(self.terminal_tools, self.messaging_tools)
        self.experiment.notify = self.team.on_terminal_complete

    async def run(self) -> None:
        await self.setup()
        try:
            await self.experiment.begin(list(self.names))
            await asyncio.gather(*(self.initialize_member(name) for name in self.names))
            await asyncio.gather(*(self.run_member(name) for name in self.names))
            await asyncio.gather(*(self.final_answer(name) for name in self.names))
            await self.experiment.finalize_episode()
        finally:
            await self.close()
        self.record_traces()

    async def close(self) -> None:
        try:
            await asyncio.gather(
                *(member.stack.aclose() for member in self.members.values())
            )
        finally:
            await self.experiment.close()

    def record_traces(self) -> None:
        self.counters["inbox_reads"] = sum(
            (member.inbox.read_count for member in self.members.values())
        )
        self.counters["nonempty_inbox_reads"] = sum(
            (member.inbox.nonempty_read_count for member in self.members.values())
        )
        participants = [
            name for name in self.names if self.members[name].trace is not None
        ]
        for name in participants:
            self.members[name].trace.info["tmax"] = {
                "answer": self.members[name].answer or "",
                "members": list(self.names),
                "seed": self.seed,
                "events": self.events,
                "public_name": name,
                "agent_aliases": self.aliases,
                "partner_presentation": {
                    seat: self.partners(seat) for seat in participants
                },
                "agent_name_pool_size": self.config.agent_name_pool_size,
                "messaging_backend": "in_memory",
                "voluntary_messages": len(self.voluntary_messages),
                "direct_messages": sum(
                    (message["to"] != "all" for message in self.voluntary_messages)
                ),
                "broadcasts": sum(
                    (message["to"] == "all" for message in self.voluntary_messages)
                ),
                "counters": self.counters,
                "tool_calls": self.members[name].tool_calls,
                "max_output_tokens_per_agent": self.config.max_output_tokens_per_agent,
                "max_tool_calls": self.config.max_tool_calls,
                "latency": self.members[name].latency,
                "terminal": self.experiment.metrics(name),
            }

    async def initialize_member(self, name: str) -> None:
        """Prepare one agent and open its traced model interaction."""
        member = self.members[name]
        question = self.row["question"]
        if not isinstance(question, str) or not question:
            raise ValueError(f"missing prompt for {name}")
        collaboration = load_prompt(
            "centralized_collaboration"
            if self.row.get("organization_hint")
            else "collaboration"
        )
        rules = render_prompt(
            "agent_system",
            collaboration=collaboration,
            terminal=self.experiment.system_prompt(),
            name=name,
            partners=", ".join(self.partners(name)),
            max_output_tokens_per_agent=self.config.max_output_tokens_per_agent,
            context_tokens=self.config.context_tokens,
        )
        if self.config.context_exhaustion_penalty:
            rules += render_prompt(
                "context_penalty", penalty=self.config.context_exhaustion_penalty
            )
        rules += "\n" + load_prompt("harness_directives")
        question = render_prompt(
            "initial_question",
            question=self.row["question"],
            observation=json.dumps(self.experiment.observe(name, full=True)),
        )
        suffix = self.experiment.user_prompt_suffix()
        if suffix:
            question += "\n\n" + suffix
        seat = vf.Task(
            TMaxSeatData(
                idx=self.task.data.idx,
                prompt=None,
                system_prompt=rules,
                communication_tools=self.dispatcher.tools(),
            )
        )
        stack = member.stack
        agent = getattr(self.agents, member.slot)
        agent.ctx = replace(agent.ctx, sampling=agent.ctx.sampling.model_copy())
        member.sampling = agent.ctx.sampling
        base_seed = getattr(member.sampling, "seed", None)
        if base_seed is not None:
            member.sampling_rng = random.Random(
                base_seed ^ int(member.slot.removeprefix("agent_")) * 1511506077
            )
        interaction = await stack.enter_async_context(agent.interaction(seat))
        member.interaction = interaction
        member.trace = interaction.trace
        member.first_question = question

    async def generate_turn(
        self, name: str, prompt: str | vf.Messages, limit: int | None = None
    ) -> str | None:
        member = self.members[name]
        if member.terminated:
            return None
        if limit is not None:
            member.sampling.max_tokens = limit
        if member.sampling_rng is not None:
            member.sampling.seed = member.sampling_rng.randrange(2**31)
        if member.first_question is not None:
            opening = member.first_question
            member.first_question = None
            prompt = list(prompt)
            prompt.insert(0, vf.UserMessage(content=opening))
        started = time.monotonic()
        segment = await member.interaction.turn(prompt)
        member.latency["model_calls"] += 1
        member.latency["model_segment_seconds"] += time.monotonic() - started
        if segment.terminated:
            member.terminated = True
            self.events.append({"event": "agent_terminated", "agent": name})
            return None
        member.native_calls = [
            call
            for message in segment.messages
            if isinstance(message, vf.AssistantMessage)
            for call in message.tool_calls
        ]
        return segment.last_reply

    def partners(self, name: str) -> list[str]:
        if self.config.agent_name_pool_size is not None:
            return self.partner_orders[name]
        return [peer for peer in self.names if peer != name]

    async def final_answer(self, name: str) -> None:
        member = self.members[name]
        if member.answer is not None:
            return
        member.answer = self.experiment.state(name)

    async def native_dispatch(self, name: str) -> None:
        member = self.members[name]
        for call in member.native_calls:
            started = time.monotonic()
            try:
                arguments = json.loads(call.arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be an object")
                if (
                    self.config.max_tool_calls is not None
                    and member.tool_calls >= self.config.max_tool_calls
                ):
                    result = {"error": "Tool-call allowance exhausted"}
                else:
                    member.tool_calls += 1
                    result = await self.dispatcher.dispatch(name, call.name, arguments)
            except (ValueError, TypeError):
                result = {"error": "Tool arguments must be a JSON object"}
            member.latency["tool_execution_seconds"] += time.monotonic() - started
            member.pending.append(
                vf.ToolMessage(
                    tool_call_id=call.id,
                    name=call.name,
                    content=json.dumps(result, ensure_ascii=False),
                )
            )

    async def native_work_prompt(self, name: str) -> vf.Messages:
        """Attach notifications to real, pending tool results only."""
        member = self.members[name]
        messages = member.take_pending()
        if not messages:
            return messages
        unread = await member.inbox.unread_counts()
        # Prefer the wait result so a resumed wait reports why it returned.
        # Otherwise use the last tool result, preserving its call ID and name.
        target = next(
            (message for message in reversed(messages) if message.name == "wait"),
            messages[-1],
        )
        result = json.loads(target.content)
        if target.name == "wait" and result.get("waiting"):
            result["waiting"] = False
            result["notice"] = load_prompt("wait_resumed")
        if unread or member.notifications:
            result["notifications"] = {
                "unread_by_sender": unread,
                "events": member.notifications,
            }
            member.notifications = []
        target.content = json.dumps(result, ensure_ascii=False)
        return messages

    async def run_member(self, name: str) -> None:
        """Run one member until completion, termination, or its output budget."""
        # The output budget covers all model turns for this member, not each call.
        limit = self.config.max_output_tokens_per_agent
        member = self.members[name]
        while (
            not member.terminated
            and member.answer is None
            and (member.trace.num_output_tokens < limit)
        ):
            # A teammate may have submitted and completed the shared task.
            if self.experiment.done(name):
                self.events.append(
                    {
                        "event": "terminal_complete",
                        "agent": name,
                        **self.experiment.metrics(name),
                    }
                )
                break
            remaining = limit - member.trace.num_output_tokens
            # Consume the previous wake-up before preparing tool results.
            # Messages arriving during this turn will set the event again.
            member.wakeup.clear()
            member.status = "running"
            # Feed back tool results with notifications attached to them, then
            # generate with only the output tokens this member has left.
            prompt = await self.native_work_prompt(name)
            reply = await self.generate_turn(name, prompt, remaining)
            if reply is None:
                break
            # Execute this response's tool calls and queue their results for the
            # next turn. A wait() tool call sets wait_requested below.
            await self.native_dispatch(name)
            if self.team.quiescent.is_set():
                break
            if member.wait_requested:
                member.wait_requested = False
                # Do not park if a message arrived while generating or handling
                # tools; continue so the member can read it immediately.
                if member.wakeup.is_set():
                    continue
                # Mark this member idle. If the whole team has become idle or
                # done with no pending work, settle wakes everyone to exit.
                self.team.settle(name, "idle")
                self.events.append({"event": "agent_wait", "agent": name})
                # Suspend this coroutine without blocking teammates. A message
                # or terminal-completion notification can wake it.
                await member.wakeup.wait()
                if self.team.quiescent.is_set():
                    break
                continue
            # A response without tools ends this member's work. It does not
            # submit the task; only the explicit submit tool does that.
            if not member.native_calls:
                self.events.append(
                    {
                        "event": "agent_work_end",
                        "agent": name,
                        "reason": "response_ended_without_tool",
                    }
                )
                break
            continue
        # Retire the member and capture its terminal state for trace reporting.
        self.team.settle(name, "done")
        await self.final_answer(name)
