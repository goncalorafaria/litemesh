"""Fixed peers share a shell, a message forum and one final submission."""

from functools import cache
from importlib.resources import files

from tmax_async_spawn.commands import Commands
from tmax_async_spawn.terminal import PodmanFleet
from tmax_async_spawn.terminal_actions import run_bash

from litemesh import (
    FirstSubmission,
    MemoryStore,
    MeshEpisode,
    Messaging,
    Plugin,
    Role,
    tool,
)
from litemesh.misc.sandbox import SandboxMesh
from litemesh.names import team_names
from litemesh.schemas import load_tool


@cache
def peer_prompt():
    return (
        files("agent_terminal").joinpath("prompts/peer.txt").read_text(encoding="utf-8")
    )


class Bash(Plugin):
    schema_package = "tmax_async_spawn"

    @tool
    async def bash(self, mesh, agent, command, timeout=60):
        return await run_bash(mesh.terminal, {"command": command, "timeout": timeout})


class TeamSubmit(Plugin):
    def tools(self, paths=None):
        return [
            load_tool(
                "parent_submit",
                package="tmax_async_spawn",
                function="submit",
                paths=paths,
            )
        ]

    @tool
    async def submit(self, mesh, agent, summary):
        name = agent.id
        if not isinstance(summary, str) or not summary.strip():
            return {"error": "Provide a nonempty summary"}

        agent.submit(summary)
        return {"submitted": True, "submitted_by": name}


class TerminalEpisode(MeshEpisode):
    def __init__(
        self, terminal, config, *, prompts=None, store=None, budgets=None, recorder=None
    ):
        self.config = config
        self.terminal = terminal
        self.commands = Commands(terminal, config.output_tokenizer)
        self.streaming = config.terminal_mode == "streaming"
        shell = self.commands if self.streaming else Bash()
        store = MemoryStore() if store is None else store
        self.messaging = Messaging(store)
        super().__init__(
            termination=FirstSubmission(),
            tool_schemas=config.tools,
            plugins=[self.messaging, shell, TeamSubmit()],
            store=store,
            budgets=budgets,
            recorder=recorder,
        )
        self.budgets.configure(config)
        self.peer = Role(
            starting_messages=[
                {
                    "role": "system",
                    "content": peer_prompt() if prompts is None else prompts,
                },
                {"role": "user", "content": "{question}"},
            ],
            tools=self.tools,
            watchers=self.watchers_for,
        )

    async def create_agents(self, task):
        row = task.data.row
        self.seed, self.aliases, self.partner_orders = team_names(row, self.config)
        for name, partners in self.partner_orders.items():
            await self.add_agent(
                self.peer.create(
                    name, question=row["question"], peers=", ".join(partners)
                )
            )
        return list(self.agents.values())

    async def result(self):
        return {
            "submitted_by": self.submitted_by,
            "seed": self.seed,
            "agent_aliases": self.aliases,
            "partner_presentation": self.partner_orders,
            "agent_name_pool_size": self.config.agent_name_pool_size,
        }

    def watchers_for(self, agent):
        watchers = [self.messaging.watch_broadcast(), self.messaging.watch_dm()]
        if self.streaming:
            watchers.extend(self.commands.watchers(owner=agent.id))
        return watchers

    @property
    def submitted_by(self):
        return self.outcome.submitted_by if self.outcome else None


class TerminalMesh(SandboxMesh):
    sandbox_type = PodmanFleet
    episode_type = TerminalEpisode

    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config, store_factory=store_factory)
        self.prompts = peer_prompt()
