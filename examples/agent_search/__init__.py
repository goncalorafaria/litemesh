"""Verifiers plugin for fixed-team research."""

from litemesh.inference import ChatCompletionHarness

from .environment import SearchData, SearchEnv, SearchEnvConfig, SearchTask, SearchTaskset

__all__ = [
    "ChatCompletionHarness",
    "SearchEnv",
    "SearchEnvConfig",
    "SearchTaskset",
]


def serving_config(gateway_url: str) -> dict:
    config = {"taskset": {"dataset": "inline"}, "max_concurrent_agents": 4}
    for seat in range(1, 5):
        config[f"agent_{seat}"] = {
            "runtime": {"type": "subprocess"},
            "harness": {"id": "agent_search"},
        }
    return config


def build_task(env, *, idx, prompt, answer, info, gateway_url) -> SearchTask:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Search requires a nonempty text prompt")
    row = {"question": prompt, "answer": answer}
    return SearchTask(SearchData(idx=idx, row=row), env.config.taskset.task)
