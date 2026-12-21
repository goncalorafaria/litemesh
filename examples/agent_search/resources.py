"""Load editable prompts from the installed package."""

import re
from functools import cache
from importlib.resources import files
from types import MappingProxyType


@cache
def prompt_templates():
    """Read the immutable formats once per process. Never cache task content."""
    return MappingProxyType(
        {
            path.name.removesuffix(".txt"): path.read_text(encoding="utf-8")
            for path in files(__package__).joinpath("prompts").iterdir()
            if path.name.endswith(".txt")
        }
    )


def user_prompt_suffix(row, names):
    hint = row.get("organization_hint")
    if not hint:
        return ""
    if len(names) != 4:
        raise ValueError("The search organization catalog requires four agents")
    names = sorted(names, key=lambda name: int(name.rsplit("_", 1)[1]))
    text = re.sub(
        r"\bagents 2 and 3\b",
        "agent_2 and agent_3",
        hint["prompt"],
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bagent_([1-4])\b", lambda match: names[int(match[1]) - 1], text)
    return "<organization_hint>\n" + text + "\n</organization_hint>"
