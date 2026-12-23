"""One Verifiers episode per shared container, one interaction per spawned agent."""

import json
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field
from tmax_subagent_async.environment import TMaxData, TMaxTask, TMaxTasksetConfig

from litemesh import Budget, MemoryStore
from litemesh.inference import Backend
from litemesh.misc.sandbox import SandboxLifecycle

from .inputs import task_row
from .mesh import TerminalSpawnMesh, spawn_prompts
from .terminal import PodmanFleet


class SpawnTaskset(vf.Taskset[TMaxTask, TMaxTasksetConfig]):
    def load(self):
        path = Path(self.config.dataset)
        if path.is_dir():
            path /= f"{self.config.split}.jsonl"
        with path.open() as stream:
            for idx, line in enumerate(stream):
                if line.strip():
                    row = json.loads(line)
                    if "user_question" in row:
                        row = task_row(row, {})
                    yield TMaxTask(TMaxData(idx=idx, name=row["id"], row=row))


class TerminalConfig(vf.EnvConfig):
    member: vf.AgentConfig = vf.AgentConfig(
        harness={"id": "tmax_subagent_async"}, runtime={"type": "subprocess"}
    )
    max_concurrent_agents: int | None = Field(None, ge=1)
    podman_registry: str = Field(min_length=1)
    max_output_tokens_per_agent: int = Field(65536, ge=1)
    max_turns_per_agent: int = Field(256, ge=1)
    max_tool_calls: int | None = Field(None, ge=0)
    tools: dict[str, dict[str, str]] = Field(default_factory=dict)
    budgets: dict[str, Budget] = Field(default_factory=dict)
    inference_backend: Backend = "openai"
    output_tokenizer: str | None = None
    context_exhaustion_penalty: float = Field(0.0, ge=0.0, le=1.0)


class SpawnEnvConfig(TerminalConfig):
    max_agents: int = Field(33, ge=1)
    max_depth: int = Field(1, ge=0)
    spawn_mode: Literal["async", "sync"] = "async"
    terminal_mode: Literal["streaming", "bash"] = Field(
        default_factory=lambda data: (
            "bash" if data["spawn_mode"] == "sync" else "streaming"
        )
    )
    parent_prompt_file: str | None = None
    subagent_prompt_file: str | None = None
    leader_hint: str | None = None


class SpawnEnv(SandboxLifecycle, vf.Env[SpawnEnvConfig]):
    sandbox_type = PodmanFleet
    mesh_type = TerminalSpawnMesh
    trace_key = "spawn"

    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config, store_factory=store_factory)
        self.prompts = spawn_prompts(config)


def load_environment(
    dataset: str,
    podman_registry: str,
    *,
    split: str = "train",
    store_factory=MemoryStore,
    **kwargs,
) -> SpawnEnv:
    """Load the native environment with a prepared JSONL file or split directory."""
    config = SpawnEnvConfig(
        id="tmax_async_spawn",
        podman_registry=podman_registry,
        taskset={"id": "tmax_async_spawn", "dataset": dataset, "split": split},
        **kwargs,
    )
    return SpawnEnv(config, store_factory=store_factory)
