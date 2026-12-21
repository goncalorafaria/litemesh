"""Search peers, their prompt identities and their shared plugins."""

from contextlib import asynccontextmanager

from literegistry_tool_client import WebTerminalExecutionClient

from litemesh import (
    AllSubmissions,
    MemoryStore,
    Mesh,
    MeshEpisode,
    Messaging,
    Role,
    Submissions,
    ToolBudget,
)
from litemesh.libraries import EvidenceLibrary
from litemesh.misc.search import Search, WebTerminal
from litemesh.names import team_names

from .assets import WebAssets
from .clients import GatewayPages, GatewaySearch, SearchClients
from .metrics import SearchMetrics
from .resources import prompt_templates, user_prompt_suffix


class SearchEpisode(MeshEpisode):
    def __init__(
        self,
        config,
        storage,
        *,
        clients=None,
        templates=None,
        budgets=None,
        recorder=None,
    ):
        self.config = config
        self.templates = prompt_templates() if templates is None else templates
        self.clients = clients if clients is not None else SearchClients()
        self.search = GatewaySearch()
        self.pages = GatewayPages()
        self.evidence = EvidenceLibrary(storage)
        self.metrics = SearchMetrics()
        self.messaging = Messaging(storage)
        self.submissions = Submissions(storage)
        actions = [
            self.messaging,
            Search(self.search),
            WebTerminal(self.pages),
            self.evidence,
            self.submissions,
        ]
        super().__init__(
            termination=AllSubmissions(),
            tool_schemas=config.tools if config is not None else None,
            plugins=[*actions, self.metrics],
            budgets=config.budgets if config is not None else budgets,
            store=storage,
            recorder=recorder,
        )
        self.researcher = Role(
            starting_messages=[
                {"role": "system", "content": "{rules}"},
                {"role": "user", "content": "{question}"},
            ]
            if config is not None
            else [],
            tools=actions,
            watchers=[
                self.messaging.watch_broadcast(),
                self.evidence.watch_published(),
                self.submissions.watch_submitted(),
                self.messaging.watch_dm(),
            ],
        )
        if config is not None:
            self.budgets.configure(config)

    @property
    def names(self):
        return list(self.agents)

    def prepare(self, row):
        if self.agents:
            raise RuntimeError("Create a fresh episode for each task")
        self.row = row
        search, fetch, terminal = self.clients.for_row(row)
        self.search.client = search
        self.pages.client = WebTerminalExecutionClient(
            terminal, WebAssets(self.store, fetch)
        )
        if "research" not in self.budgets.rules:
            self.budgets.rules["research"] = ToolBudget(
                limit=row.get("research_tool_budget", 150),
                tools=("search", "webterminal"),
                scope=row.get("research_budget_scope", "agent"),
                warn_at=row.get("research_warn_at", 0),
            )

    async def create_agents(self, task):
        row = task.data.row
        self.seed, self.aliases, self.partner_orders = team_names(row, self.config)
        self.prepare(row)
        question = self.templates["initial_question"].format(question=row["question"])
        suffix = user_prompt_suffix(row, list(self.aliases.values()))
        if suffix:
            question += "\n\n" + suffix
        for slot, name in self.aliases.items():
            await self.add_agent(
                self.researcher.create(
                    name,
                    slot=slot,
                    rules=self.system_prompt(name),
                    question=question,
                )
            )
        return list(self.agents.values())

    async def result(self):
        return {
            "answers": dict(self.submissions.answers),
            "evidence": list(self.evidence.records),
        }

    def system_prompt(self, name):
        formats = self.templates
        collaboration = (
            "organized_collaboration"
            if self.row.get("organization_hint")
            else "collaboration"
        )
        research = self.budgets["research"]
        rules = formats["agent_system"].format(
            collaboration=formats[collaboration],
            research=formats["research"].format(
                research_tool_budget=research.limit,
                budget_owner="Each participant has"
                if research.scope == "agent"
                else "The entire team shares",
            ),
            name=name,
            partners=", ".join(self.partner_orders[name]),
            max_output_tokens_per_agent=self.config.max_output_tokens_per_agent,
            context_tokens=self.config.context_tokens,
        )
        if self.config.context_exhaustion_penalty:
            rules += formats["context_penalty"].format(
                penalty=self.config.context_exhaustion_penalty
            )
        return rules + "\n" + formats["harness_directives"]


class SearchMesh(Mesh):
    """Reuse the HTTP pool and immutable formats for every search task."""

    def __init__(self, config, *, store_factory=MemoryStore):
        super().__init__(config, store_factory=store_factory)
        self.clients = SearchClients()
        self.templates = prompt_templates()

    @asynccontextmanager
    async def launch(self, task):
        question = task.data.row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Task question must be nonempty")
        async with SearchEpisode(
            self.config,
            self.store_factory(),
            clients=self.clients,
            templates=self.templates,
        ) as episode:
            await episode.create_agents(task)
            yield episode


async def search_team(row, names, *, store=None, budgets=None):
    """Register peers for tool-only replays without model prompts."""
    mesh = SearchEpisode(
        None, MemoryStore() if store is None else store, budgets=budgets
    )
    try:
        mesh.prepare(row)
        for name in names:
            await mesh.add_agent(mesh.researcher.create(name))
        return mesh
    except BaseException:
        await mesh.close()
        raise
