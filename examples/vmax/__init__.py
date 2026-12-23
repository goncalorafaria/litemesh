"""VMAX single-rubric judge."""

from litemesh.inference import ChatCompletionHarness

from .environment import (
    VMaxConfig,
    VMaxEnv,
    VMaxTaskset,
    load_environment,
    rubric_tasks,
)
from .judge import VMaxJudge, judge
from .mesh import VMaxMesh

__all__ = [
    "ChatCompletionHarness",
    "VMaxConfig",
    "VMaxEnv",
    "VMaxJudge",
    "VMaxMesh",
    "VMaxTaskset",
    "judge",
    "load_environment",
    "rubric_tasks",
]


def serving_config(gateway_url: str) -> dict:
    return {"taskset": {"dataset": "inline"}}


def build_task(env, *, idx, prompt, answer, info, gateway_url):
    """Reuse the same single-rubric task builder as batch judging."""
    if not isinstance(prompt, str) or answer is None:
        raise ValueError("VMax requires a text prompt and a candidate answer")
    criteria = info.get("criteria")
    if not isinstance(criteria, str) or not criteria.strip():
        raise ValueError("VMax requires info.criteria")
    return next(rubric_tasks(prompt, answer, [criteria], offset=idx))
