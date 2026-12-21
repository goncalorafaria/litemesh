"""Load editable prompts and tool schemas from the installed package."""

import json
from importlib.resources import files


def load_prompt(name: str) -> str:
    return (
        files("tmax_subagent_async")
        .joinpath("prompts", name + ".txt")
        .read_text(encoding="utf-8")
    )


def render_prompt(template: str, **values) -> str:
    return load_prompt(template).format(**values)


def load_tool(name: str) -> dict:
    # Parse a fresh object: per-team schema changes must not affect other teams.
    return json.loads(
        files("tmax_subagent_async")
        .joinpath("tools", name + ".json")
        .read_text(encoding="utf-8")
    )
