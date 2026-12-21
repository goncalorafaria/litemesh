"""Route tool calls to already initialized tool families."""

from typing import Any, Protocol


class ToolFamily(Protocol):
    def get_tool_names(self) -> tuple[str, ...]: ...

    def tools(self) -> list[dict[str, Any]]: ...

    async def dispatch(self, name: str, tool: str, request: dict) -> dict: ...


class ToolDispatcher:
    def __init__(self, *families: ToolFamily):
        self.families = families
        self.routes = {}
        for family in families:
            for name in family.get_tool_names():
                if name in self.routes:
                    raise ValueError(f"Duplicate tool name: {name}")
                self.routes[name] = family

    def tools(self):
        return [schema for family in self.families for schema in family.tools()]

    async def dispatch(self, name, tool, arguments):
        family = self.routes.get(tool)
        if family is None:
            return {"error": "Tool unavailable"}
        return await family.dispatch(name, tool, {**arguments, "tool": tool})
