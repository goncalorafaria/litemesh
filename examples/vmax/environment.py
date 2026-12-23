"""Verifiers taskset and environment for single-rubric judging."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator

from litemesh import MemoryStore, MeshEnv
from litemesh.inference import Backend

from .mesh import BINARY_SCORES, VMaxMesh, create_terminal, load_template


class VMaxData(vf.TaskData):
    input: str
    output: str
    rubric_index: int = Field(ge=0)
    criteria: str = Field(min_length=1)
    scores: dict[str, Any] = Field(
        default_factory=lambda: BINARY_SCORES.copy(), min_length=1
    )
    web_pages: dict[str, str] | None = None


class VMaxTask(vf.Task[VMaxData]):
    pass


def rubric_tasks(
    input, output, rubrics, *, web_pages=None, record_id="judge", offset=0
):
    if not isinstance(rubrics, (list, tuple)) or not rubrics:
        raise ValueError("Provide at least one rubric")
    for index, rubric in enumerate(rubrics):
        if isinstance(rubric, str):
            rubric = {"criteria": rubric}
        if not rubric["criteria"].strip():
            raise ValueError("Blank rubric criterion")
        yield VMaxTask(
            VMaxData(
                idx=offset + index,
                name=f"{record_id}/{index}",
                input=input,
                output=output,
                rubric_index=index,
                criteria=rubric["criteria"],
                scores=rubric.get("scores", BINARY_SCORES),
                web_pages=web_pages,
            )
        )


class VMaxTasksetConfig(vf.TasksetConfig):
    dataset: str


class VMaxTaskset(vf.Taskset[VMaxTask, VMaxTasksetConfig]):
    def load(self):
        offset = 0
        with Path(self.config.dataset).open(encoding="utf-8") as rows:
            for i, line in enumerate(rows):
                if not line.strip():
                    continue
                row = json.loads(line)
                yield from rubric_tasks(
                    row["input"],
                    row["output"],
                    row["rubrics"],
                    record_id=row.get("id", i),
                    web_pages=row.get("web_pages"),
                    offset=offset,
                )
                offset += len(row["rubrics"])


class VMaxConfig(vf.EnvConfig):
    served_model: str | None = None
    max_agents: Literal[1] = 1
    inference_backend: Backend = "openai"
    tool_server_url: str = "http://127.0.0.1:1213"
    local_search_model_path: str = Field("localsearch:frontier-science", min_length=1)
    prompt_template_path: str | None = None
    max_turns: int = Field(65, ge=1)
    max_tool_calls: int = Field(64, ge=1)
    max_tokens: int = Field(32768, ge=1)
    temperature: float = 1.0
    model_timeout: float = Field(900, gt=0)
    max_retries: int = Field(10, ge=0)
    rubric_max_retries: int = Field(2, ge=0)
    rollout_timeout: float = Field(1800, gt=0)
    evaluation_timeout: float = Field(6000, gt=0)
    max_failed_rubric_fraction: float = Field(0.2, ge=0, le=1)

    agent_1: vf.AgentConfig = vf.AgentConfig(
        runtime={"type": "subprocess"},
        sampling={
            "temperature": 1.0,
            "max_tokens": 32768,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
        },
    )

    @model_validator(mode="after")
    def sync_sampling(self):
        if "agent_1" not in self.model_fields_set:
            self.agent_1.sampling.temperature = self.temperature
            self.agent_1.sampling.max_tokens = self.max_tokens
        return self

    @classmethod
    def from_profile(cls, path, **overrides):
        """Read an existing Pengin JudgeAPI profile without embedding model paths."""
        profile = json.loads(Path(path).read_text())
        if profile.pop("rubric_mode") != "pengin_submit":
            raise ValueError("Expected a pengin_submit profile")
        if set(profile.pop("tools")) != {"webterminal", "submit"}:
            raise ValueError("VMAX requires webterminal and submit")
        if profile.pop("terminal_truncation", 2000) != 2000:
            raise ValueError("VMAX requires 2000-character terminal truncation")
        profile["served_model"] = profile.pop("model")
        profile["model_timeout"] = profile.pop("timeout", 900)
        profile.update(overrides)
        return cls(**profile)


class VMaxEnv(MeshEnv, vf.Env[VMaxConfig]):
    trace_key = "judge"

    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config, store_factory=store_factory)
        self.terminal = create_terminal(config)
        self.template = load_template(config.prompt_template_path)

    def bind_gateway(self, gateway):
        self.terminal = create_terminal(self.config, gateway=gateway)

    @asynccontextmanager
    async def create_mesh(self, task):
        async with VMaxMesh(
            task,
            self.config,
            terminal=self.terminal,
            template=self.template,
            store=self.store_factory(),
        ) as mesh:
            await mesh.create_agents()
            yield mesh

    async def record_result(self, task, mesh, result, group_id):
        mesh.agents["judge"].record_trace_info("verdict", result)

    async def finalize(self, task, episode):
        for trace in episode.traces:
            trace.record_metric(
                "accepted", float(trace.info["verdict"]["route"] == "submit")
            )


def load_environment(dataset: str, **kwargs):
    return VMaxEnv(
        VMaxConfig(
            id="vmax",
            taskset={"id": "vmax", "dataset": str(dataset)},
            **kwargs,
        )
    )
