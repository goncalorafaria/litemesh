from litemesh import Tool
from litemesh.schemas import load_tool

__all__ = ["TerminalActions", "run_bash"]


async def run_bash(terminal, arguments):
    command = arguments.get("command")
    timeout = arguments.get("timeout", 60)
    if isinstance(command, str) and len(command) > 16384:
        raise ValueError(
            "command exceeds 16384 characters; split the work into smaller bash calls"
        )
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a nonempty string")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0.1 <= timeout <= 60
    ):
        raise ValueError("timeout must be between 0.1 and 60 seconds")
    # Await the transport's completed execution response; no launch/read protocol.
    return await terminal.bash(command, timeout)


async def submit_agent(terminal, agent, arguments):
    summary = arguments.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("summary must be a nonempty string")
    if agent.parent_id is None:
        await terminal.submit(summary)
    agent.submit(summary)
    return {"submitted": True}


class TerminalActions(Tool):
    """Terminal actions for a leader or worker."""

    def __init__(self, config, *, child):
        self.schemas = {}
        if config.terminal_mode == "bash":
            self.schemas["bash"] = "bash"
        self.schemas["submit"] = "submit" if child else "parent_submit"

    def get_tool_names(self):
        return tuple(self.schemas)

    def tools(self, paths=None):
        return [
            load_tool(key, package=__package__, paths=paths, function=name)
            for name, key in self.schemas.items()
        ]

    async def dispatch(self, mesh, name, tool, args):
        agent = mesh.agents[name]
        config = mesh.config
        if tool == "submit":
            running = [
                a.id
                for a in mesh.active_agents()
                if a is not agent
                and (agent.parent_id is None or a.parent_id == agent.id)
            ]
            commands = await mesh.commands.store.unread(agent.id)
            if running or commands:
                return {
                    "error": "Finish outstanding work before submitting",
                    "workers": running,
                    "command_ids": sorted(commands),
                }
            return await submit_agent(mesh.terminal, agent, args)
        if tool == "bash" and config.terminal_mode == "bash":
            return await run_bash(mesh.terminal, args)
        return {"error": "Unknown or unavailable tool"}
