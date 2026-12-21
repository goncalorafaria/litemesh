"""Reusable agent prompts and permissions within one mesh."""

import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass

from .agent import Agent
from .episode import Port
from .plugin import Plugin
from .watchers import Watch


def render(text, fields):
    """Replace named slots once. Leave JSON, shell syntax and inserted text intact."""
    parts = re.split(r"((?<!\$)\{[a-zA-Z_]\w*\})", text)
    for index in range(1, len(parts), 2):
        key = parts[index][1:-1]
        if key in fields:
            parts[index] = str(fields[key])
    return "".join(parts)


@dataclass(frozen=True, kw_only=True)
class Role:
    """Build independent conversations and ports using shared plugin instances."""

    starting_messages: Sequence[dict]
    tools: Sequence[Plugin] = ()
    watchers: Sequence[Watch] | Callable[[Agent], Sequence[Watch]] | None = None

    def create(self, name, *, parent=None, slot=None, **fields):
        parent_id = parent.id if parent else None
        fields.update(name=name, parent_id=parent_id)
        history = deepcopy(list(self.starting_messages))
        for message in history:
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = render(content, fields)
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        part["text"] = render(part["text"], fields)
        agent = Agent(name, starting_messages=history, parent_id=parent_id, slot=slot)
        watches = self.watchers(agent) if callable(self.watchers) else self.watchers
        agent.set_port(Port(tools=self.tools, watchers=watches))
        return agent
