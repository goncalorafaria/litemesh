"""Shared contract for model calls and optional event reactions."""

from inspect import iscoroutinefunction, signature
from typing import TYPE_CHECKING, ClassVar

from .schemas import check_inputs, load_tool
from .watchers import Watch

if TYPE_CHECKING:
    from .episode import MeshEpisode


def tool(method):
    """Expose an async method. The mesh supplies (agent) or (mesh, agent)."""
    if not iscoroutinefunction(method):
        raise TypeError("@tool requires an async method")
    params = list(signature(method).parameters.values())
    names = [p.name for p in params]
    inject_mesh = names[:3] == ["self", "mesh", "agent"]
    if not inject_mesh and names[:2] != ["self", "agent"]:
        raise TypeError("@tool expects (self, agent, ...) or (self, mesh, agent, ...)")
    inputs = params[3 if inject_mesh else 2 :]
    if any(
        p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) or p.name == "mesh"
        for p in inputs
    ):
        raise TypeError("@tool inputs must be named arguments")
    method.tool_inputs = signature(method).replace(parameters=inputs)
    method.inject_mesh = inject_mesh
    return method


class Plugin:
    """Declare passive watchers for outgoing events and subscriptions for incoming ones."""

    subscriptions: tuple[Watch, ...] = ()

    watch_by_default = False
    private_events = False

    async def on_finish(self, mesh: "MeshEpisode", name, parent, report):
        """Observe an agent leaving before its inbox closes."""

    async def close(self):
        """Release background work before the team store closes."""

    def watchers(self) -> tuple[Watch, ...]:
        return ()

    def on_call(
        self, mesh: "MeshEpisode", name: str, tool: str, args: dict, result: dict
    ) -> None:
        """Observe a completed tool call before notifications are attached."""

    async def on_event(self, mesh: "MeshEpisode", event: dict) -> None:
        """Override only for plugins that react to matching pushes."""

    schema_package = __package__
    handlers: ClassVar[dict] = {}

    def __init_subclass__(cls):
        super().__init_subclass__()
        cls.handlers = {}
        for base in reversed(cls.__mro__):
            for name, method in vars(base).items():
                if hasattr(method, "tool_inputs"):
                    cls.handlers[name] = method
                else:
                    cls.handlers.pop(name, None)

    @classmethod
    def get_tool_names(cls):
        return tuple(cls.handlers)

    def tools(self, paths=None):
        return [
            load_tool(name, package=self.schema_package, paths=paths)
            for name in self.get_tool_names()
        ]

    def tools_for(self, agent, paths=None):
        return self.tools(paths) if paths else self.tools()

    def bound_schemas(self, agent, overrides):
        group = type(self).__name__.lower()
        paths = overrides.get(group, {})
        if unknown := paths.keys() - set(self.get_tool_names()):
            raise ValueError(f"Unknown tools in {group}: {sorted(unknown)}")
        schemas = self.tools_for(agent, paths)
        for schema in schemas:
            fn = schema["function"]
            handler = self.handlers.get(fn["name"])
            if handler:
                check_inputs(fn, handler.tool_inputs)
        return schemas

    def validate(self, tool, args):
        """Return a domain error before a call spends its allowance."""

    def input_error(self, tool, args):
        error = self.validate(tool, args)
        if error or tool not in self.handlers:
            return error
        try:
            self.handlers[tool].tool_inputs.bind(**args)
        except TypeError as error:
            return str(error)
        return None

    async def dispatch(self, mesh, name, tool, args):
        method = self.handlers[tool]
        agent = mesh.agents[name]
        if method.inject_mesh:
            return await method(self, mesh, agent, **args)
        return await method(self, agent, **args)


class Tool(Plugin):
    """Dynamic tools may supply their own schema list and dispatch logic."""

    def tools(self, paths=None):
        return super().tools(paths) if self.handlers else []
