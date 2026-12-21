"""Editable prompt files and JSON tool schemas."""

from functools import cache
from importlib.resources import files
from pathlib import Path

from litemesh.schemas import load_tool as load_schema


@cache
def load_prompt(name, override=None):
    if override is not None:
        return Path(override).read_text(encoding="utf-8")
    return (
        files("tmax_async_spawn")
        .joinpath("prompts", name + ".txt")
        .read_text(encoding="utf-8")
    )


def load_tool(name):
    return load_schema(name, package=__package__)
