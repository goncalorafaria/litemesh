"""Each spawned agent joins the same mesh and container."""

from litemesh import (
    LeaderSubmission,
    MemoryStore,
    MeshEpisode,
    Messaging,
    Role,
    Submissions,
)
from litemesh.coop import Spawn
from litemesh.misc.sandbox import SandboxMesh

from .commands import Commands
from .resources import load_prompt
from .terminal import PodmanFleet
from .terminal_actions import TerminalActions


def spawn_prompts(config):
    prefix = "sync_" if config.spawn_mode == "sync" else ""
    parent = load_prompt(prefix + "parent", config.parent_prompt_file)
    child = load_prompt(prefix + "subagent", config.subagent_prompt_file)
    if config.spawn_mode != "sync":
        parent += "\nYour agent ID is {name}."
        child += "\nYour agent ID is {name}. Your parent is {parent_id}."
    return parent, child


class TerminalSpawnEpisode(MeshEpisode):
    def __init__(
        self, terminal, config, *, prompts=None, store=None, budgets=None, recorder=None
    ):
        self.config = config
        self.terminal = terminal
        self.streaming = config.terminal_mode == "streaming"
        self.blocking_spawn = config.spawn_mode == "sync"
        self.commands = Commands(terminal, config.output_tokenizer)
        parent_prompt, child_prompt = (
            spawn_prompts(config) if prompts is None else prompts
        )
        store = MemoryStore() if store is None else store
        plugins = []
        if not self.blocking_spawn:
            self.messaging = Messaging(store)
            self.submissions = Submissions(store, recipient="parent")
            plugins.extend([self.messaging, self.submissions])
        if self.streaming:
            plugins.append(self.commands)
        watchers = None if self.blocking_spawn else self.watchers_for
        self.worker = Role(
            starting_messages=[
                {"role": "system", "content": child_prompt},
                {"role": "user", "content": "{instructions}"},
            ],
            watchers=watchers,
            tools=[*plugins, TerminalActions(config, child=True)],
        )

        self.spawning = Spawn(
            role=self.worker,
            max_agents=config.max_agents,
            max_depth=config.max_depth,
            blocking=self.blocking_spawn,
            recursive=True,
        )
        plugins.append(self.spawning)
        super().__init__(
            termination=LeaderSubmission(),
            tool_schemas=config.tools,
            plugins=plugins,
            store=store,
            budgets=budgets,
            recorder=recorder,
        )
        self.budgets.configure(config)
        self.leader = Role(
            starting_messages=[
                {"role": "system", "content": parent_prompt},
                {"role": "user", "content": "{instructions}"},
            ],
            watchers=watchers,
            tools=[*self.tools, TerminalActions(config, child=False)],
        )

    async def create_agents(self, task):
        row = task.data.row
        instruction = row["question"]
        hint = row.get("leader_hint", self.config.leader_hint)
        if hint:
            instruction += "\n\nOrganization hint:\n" + hint
        return [await self.create_leader(instruction)]

    async def create_leader(self, instruction):
        if len(self.agents) >= self.config.max_agents:
            raise ValueError("No capacity for another leader")
        leader = self.leader.create(self.next_agent_id(), instructions=instruction)
        return await self.add_agent(leader)

    async def result(self):
        return {"leader": next(iter(self.agents.values())).report()}

    def watchers_for(self, agent):
        watchers = [*self.messaging.watchers(), *self.submissions.watchers()]
        if self.streaming:
            watchers.extend(self.commands.watchers(owner=agent.id))
        return watchers


class TerminalSpawnMesh(SandboxMesh):
    sandbox_type = PodmanFleet
    episode_type = TerminalSpawnEpisode

    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config, store_factory=store_factory)
        self.prompts = spawn_prompts(config)
