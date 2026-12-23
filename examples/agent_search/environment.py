"""One search mesh serves independent episodes. Verifiers captures a trace per agent."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import AliasChoices, Field

from litemesh import Budget, MemoryStore, MeshEnv
from litemesh.inference import Backend

from .clients import SearchClients
from .mesh import SearchMesh, search_team
from .resources import prompt_templates
from .rewards import reward_components
from .search_judge import judge_team

__all__ = [
    "SearchData",
    "SearchEnv",
    "SearchEnvConfig",
    "SearchTask",
    "SearchTaskset",
    "SearchTasksetConfig",
    "search_team",
]


class SearchData(vf.TaskData):
    row: dict[str, Any]
    "Verifier row; only the env sees this, never an agent task."


class SearchTask(vf.Task[SearchData]):
    pass


class SearchTasksetConfig(vf.TasksetConfig):
    dataset: str = Field(min_length=1)
    split: str = "train"


class SearchTaskset(vf.Taskset[SearchTask, SearchTasksetConfig]):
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
                yield SearchTask(
                    SearchData(
                        idx=idx, name=str(row.get("id", idx)), prompt=None, row=row
                    )
                )


class SearchEnvConfig(vf.EnvConfig):
    agent_1: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    agent_2: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    agent_3: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    agent_4: vf.AgentConfig = vf.AgentConfig(harness={"id": "null"})
    gateway_registry: str | None = Field(
        None,
        min_length=1,
        validation_alias=AliasChoices("gateway_registry", "judge_registry"),
    )
    max_agents: Literal[4] = 4
    inference_backend: Backend = "openai"
    agent_name_pool_size: int | None = Field(64, ge=18, le=65536)
    context_exhaustion_penalty: float = Field(0.0, ge=0.0, le=1.0)
    context_tokens: int = Field(131072, ge=512)
    max_output_tokens_per_agent: int = Field(65536, ge=1)
    max_turns_per_agent: int | None = Field(None, ge=1)
    max_tool_calls: int | None = Field(None, ge=0)
    tools: dict[str, dict[str, str]] = Field(default_factory=dict)
    budgets: dict[str, Budget] = Field(default_factory=dict)
    inbox_limit: int = Field(16, ge=1, le=1000)
    message_chars: int = Field(4096, ge=1, le=65536)
    peer_context_chars: int | None = Field(None, ge=1)
    success_token_cost: float = Field(0.05, ge=0, le=1)
    nontermination_cost: float = Field(0.2, ge=0)
    no_submission_cost: float = Field(0.2, ge=0)
    seed: int = 0


class SearchEnv(MeshEnv, vf.Env[SearchEnvConfig]):
    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config, store_factory=store_factory)
        self.clients = SearchClients(config.gateway_registry)
        self.templates = prompt_templates()

    async def start(self):
        await self.clients.open()

    async def stop(self):
        await self.clients.close()

    @asynccontextmanager
    async def create_mesh(self, task):
        question = task.data.row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Task question must be nonempty")
        async with SearchMesh(
            self.config,
            self.store_factory(),
            row=task.data.row,
            clients=self.clients,
            templates=self.templates,
        ) as mesh:
            await mesh.create_agents()
            yield mesh

    async def record_result(self, task, mesh, result, group_id):
        row = task.data.row
        judgments = {}
        if row.get("search_judge") is not None:
            client = self.clients.judge(row)
            judgments = await judge_team(row, mesh.names, result["answers"], client)
        mesh.metrics.record_traces(mesh, judgments)

    async def finalize(self, task: SearchTask, episode: vf.Episode) -> None:
        await self._finalize_team(task, episode)

    async def _finalize_team(self, task: SearchTask, episode: vf.Episode) -> None:
        by_name = {
            trace.info["search"].get("public_name", trace.agent.name): trace
            for trace in episode.traces
        }
        if not by_name or len(by_name) != len(episode.traces):
            raise ValueError("missing or duplicate agent trace")
        facts = next(iter(by_name.values())).info["search"]
        roster = facts["members"]
        if any(name not in by_name for name in roster):
            raise ValueError("team has missing trace")
        grades = {}
        for name, trace in by_name.items():
            grades[name] = trace.info["search"]["research"]["win"]
            trace.record_metric("individual_correct", float(grades[name]))
        team_success = float(any(grades[name] for name in roster))
        for name, trace in by_name.items():
            research = trace.info["search"]["research"]
            components = (
                reward_components(
                    team_success=team_success,
                    submitted=bool(research["submitted"]),
                    any_submitted=any(
                        t.info["search"]["research"]["submitted"]
                        for t in by_name.values()
                    ),
                    tokens=trace.num_output_tokens,
                    budget=self.config.max_output_tokens_per_agent,
                    token_cost=self.config.success_token_cost,
                    nontermination_cost=self.config.nontermination_cost,
                    no_submission_cost=self.config.no_submission_cost,
                )
                if research["graded"]
                else {"reward": 0.0}
            )
            for key, value in components.items():
                trace.record_metric(key, float(value))
            reward = components["reward"]
            context_exhausted = trace.stop_condition == "context_length" or any(
                event.get("event") == "context_budget_stop"
                and event.get("agent") == name
                for event in facts.get("events", [])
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
            trace.record_metric("tool_calls", float(trace.info["search"]["tool_calls"]))
            for key, value in trace.info["search"].get("latency", {}).items():
                trace.record_metric(key, float(value))
            for key, value in facts["counters"].items():
                trace.record_metric(key, float(value))
            own_events = [
                event for event in facts.get("events", []) if event.get("agent") == name
            ]
            waits = [event for event in own_events if event["event"] == "agent_wait"]
            trace.record_metric("wait_count", float(len(waits)))
