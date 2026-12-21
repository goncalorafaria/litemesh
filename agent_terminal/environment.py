"""Verifiers environment for a fixed roster of equal terminal peers."""

from typing import Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator
from tmax_async_spawn.environment import TerminalConfig

from litemesh import MemoryStore
from litemesh.misc.sandbox import SandboxLifecycle

from .mesh import TerminalMesh


class TerminalEnvConfig(TerminalConfig):
    max_agents: int = Field(4, ge=1)
    agent_name_pool_size: int | None = Field(64, ge=18, le=65536)
    seed: int = 0
    terminal_mode: Literal["streaming", "bash"] = "streaming"

    @model_validator(mode="after")
    def check_capacity(self):
        if (
            self.agent_name_pool_size is not None
            and self.max_agents > self.agent_name_pool_size
        ):
            raise ValueError("Agent name pool must cover the entire team")
        if (
            self.max_concurrent_agents is not None
            and self.max_concurrent_agents < self.max_agents
        ):
            raise ValueError("All fixed peers need concurrent interaction slots")
        return self


class TerminalEnv(SandboxLifecycle, vf.Env[TerminalEnvConfig]):
    mesh_type = TerminalMesh
    trace_key = "peer"

    async def record_result(self, task, episode, result, group_id):
        # Fixed peers must all leave their turns before private verification.
        if result["submitted_by"] is not None:
            await episode.terminal.submit(
                episode.agents[result["submitted_by"]].summary
            )
        await super().record_result(task, episode, result, group_id)


def load_environment(
    dataset: str,
    podman_registry: str,
    *,
    split="train",
    store_factory=MemoryStore,
    **kwargs,
):
    config = TerminalEnvConfig(
        id="agent_terminal",
        podman_registry=podman_registry,
        taskset={"id": "tmax_async_spawn", "dataset": dataset, "split": split},
        **kwargs,
    )
    return TerminalEnv(config, store_factory=store_factory)
