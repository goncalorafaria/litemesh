"""Create and bind one participant before handing it to the scheduler."""

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from ..plugin import Plugin, tool
from ..schemas import load_tool

if TYPE_CHECKING:
    from ..role import Role


class Spawn(Plugin):
    """Give callers one delegation target, with its own prompts and permissions."""

    def __init__(
        self, role: "Role", *, max_agents, max_depth, blocking=False, recursive=False
    ):
        if max_agents < 1 or max_depth < 0:
            raise ValueError("Spawn needs a leader and a nonnegative depth")
        self.role = role
        self.recursive = recursive
        self.max_agents = max_agents
        self.max_depth = max_depth
        self.blocking = blocking
        self.lock = asyncio.Lock()

    def tools(self, paths=None):
        return [
            load_tool(
                "sync_spawn" if self.blocking else "spawn",
                paths=paths,
                function="spawn",
            )
        ]

    def tools_for(self, agent, paths=None):
        return self.tools(paths) if agent.depth < self.max_depth else []

    def validate(self, tool, args):
        if (
            not isinstance(args.get("instructions"), str)
            or not args["instructions"].strip()
        ):
            return "Provide instructions"
        return None

    async def create(self, mesh, instructions, parent):
        # Registration may await external storage. Allocate IDs and check capacity
        # together, then release the lock before running even a blocking child.
        async with self.lock:
            if len(mesh.agents) >= self.max_agents or parent.depth >= self.max_depth:
                raise ValueError(
                    "Spawn limit reached: depth or total agent allowance exhausted"
                )
            if mesh.agents.get(parent.id) is not parent:
                raise ValueError("Parent must belong to this mesh")
            if not parent.is_running():
                raise ValueError("Parent is no longer running")
            role = self.role
            if self.recursive and parent.depth + 1 < self.max_depth:
                role = replace(role, tools=[*role.tools, self])
            agent = role.create(
                mesh.next_agent_id(), instructions=instructions, parent=parent
            )
            return await mesh.add_agent(agent)

    @tool
    async def spawn(self, mesh, agent, instructions):
        if mesh.schedule is None:
            return {"error": "Spawn requires an active scheduler"}
        try:
            child = await self.create(mesh, instructions, agent)
        except ValueError as error:
            return {"error": str(error)}
        return await mesh.schedule(child, inline=self.blocking)
