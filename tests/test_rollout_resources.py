"""Exercise spawning, rollout budgets and client reuse without a model or cluster."""

import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from agent_search.environment import SearchData, SearchEnv, SearchEnvConfig, SearchTask
from agent_search.mesh import SearchMesh
from litemesh import (
    Budget,
    MemoryStore,
    Mesh,
    MeshEpisode,
    Messaging,
    Port,
    Role,
    Tool,
    Watch,
)
from litemesh.budget import BudgetExhausted
from litemesh.coop import Spawn
from litemesh.runner import Agent


def parent_messages(agent):
    return [Watch("dm", sender=agent.parent_id)]


worker = Role(
    starting_messages=[
        {"role": "system", "content": "Report to {parent_id}."},
        {"role": "user", "content": "{instructions}"},
    ],
    watchers=parent_messages,
)


class SlowTool(Tool):
    def get_tool_names(self):
        return ("slow",)

    async def dispatch(self, team, name, tool, args):
        await asyncio.sleep(5)


class RolloutTests(IsolatedAsyncioTestCase):
    async def schedule(self, agent, *, inline):
        self.assertIn(agent.id, self.mesh.ports)
        return {"agent_id": agent.id}

    async def test_spawn_is_an_ordinary_tool_with_fresh_ports(self):
        spawn = Spawn(role=worker, max_agents=3, max_depth=1)
        self.mesh = MeshEpisode(plugins=[Messaging(MemoryStore()), spawn])
        self.addAsyncCleanup(self.mesh.close)
        await self.mesh.join("agent_1")
        self.mesh.schedule = self.schedule
        responses = await asyncio.gather(
            *(
                self.mesh.dispatch("agent_1", "spawn", {"instructions": str(i)})
                for i in range(8)
            )
        )
        self.assertEqual(sum("agent_id" in r for r in responses), 2)
        self.assertEqual(set(self.mesh.ports), {"agent_1", "agent_2", "agent_3"})
        self.assertEqual(
            self.mesh.ports["agent_2"].watchers, (Watch("dm", sender="agent_1"),)
        )
        self.assertNotIn(
            "spawn", [t["function"]["name"] for t in self.mesh.schemas("agent_2")]
        )
        self.assertIn(
            "error",
            await self.mesh.dispatch("agent_2", "spawn", {"instructions": "no"}),
        )

    async def test_spawn_uses_only_the_configured_role(self):
        chat = Messaging(MemoryStore())
        spawn = Spawn(role=worker, max_agents=4, max_depth=3)
        self.mesh = MeshEpisode(chat, spawn)
        self.addAsyncCleanup(self.mesh.close)
        await self.mesh.join("lead")
        self.mesh.schedule = self.schedule
        question = "Check {name} without changing it"
        result = await self.mesh.dispatch("lead", "spawn", {"instructions": question})
        child = self.mesh.agents[result["agent_id"]]
        self.assertEqual(child.starting_messages[0]["content"], "Report to lead.")
        self.assertEqual(child.starting_messages[1]["content"], question)
        self.assertEqual(set(child.port.routes), {"wait", "check_notifications"})
        self.assertIn("message", self.mesh.agents["lead"].port.routes)
        rejected = await self.mesh.dispatch(
            "lead", "spawn", {"instructions": "x", "role": "lead"}
        )
        self.assertIn("error", rejected)
        self.assertEqual(len(self.mesh.agents), 2)

    async def test_registry_owns_fixed_and_spawned_agents(self):
        spawn = Spawn(role=worker, max_agents=3, max_depth=2, recursive=True)
        storage = MemoryStore()
        mesh = MeshEpisode(plugins=[Messaging(storage), spawn], store=storage)
        self.addAsyncCleanup(mesh.close)
        root = await mesh.add_agent(Agent("agent_2", starting_messages=[], port=Port()))
        child = await spawn.create(mesh, "one", root)
        grandchild = await spawn.create(mesh, "two", child)
        self.assertIs(mesh.agents["agent_2"], root)
        self.assertIsNone(mesh.parent_of(root.id))
        self.assertIs(mesh.parent_of(child.id), root)
        self.assertIs(mesh.parent_of(grandchild.id), child)
        self.assertEqual(mesh.children_of(root.id), [child])
        self.assertEqual(mesh.children_of(child.id), [grandchild])
        self.assertEqual(grandchild.depth, 2)
        self.assertIs(child.port.routes["spawn"], spawn)
        self.assertNotIn("spawn", grandchild.port.routes)
        self.assertEqual(worker.tools, ())
        self.assertEqual(child.messages[1]["content"], "one")
        self.assertEqual(child.port.name, child.id)
        self.assertEqual(mesh.active_agents(), [root, child, grandchild])
        grandchild.submit("done")
        await mesh.finish(grandchild.id)
        self.assertEqual(mesh.active_agents(), [root, child])
        self.assertIs(mesh.children_of(child.id)[0], grandchild)
        with self.assertRaisesRegex(ValueError, "Spawn limit"):
            await spawn.create(mesh, "over limit", root)

    async def test_bad_registration_leaves_registry_and_inboxes_intact(self):
        mesh = MeshEpisode()
        self.addAsyncCleanup(mesh.close)
        first = await mesh.add_agent(
            Agent("lead", starting_messages=[], port=Port(tools=[]))
        )
        for invalid in [
            Agent("lead", starting_messages=[]),
            Agent("orphan", starting_messages=[], parent_id="missing"),
            Agent("other", starting_messages=[], port=Port(name="mismatch")),
            Agent("watcher", starting_messages=[], port=Port([Watch("unknown")])),
        ]:
            with self.subTest(name=invalid.id), self.assertRaises(ValueError):
                await mesh.add_agent(invalid)
        self.assertEqual(mesh.agents, {"lead": first})
        self.assertEqual(await mesh.store.active_members(), {"lead"})
        self.assertEqual(mesh.schemas("lead"), [])

    async def test_shared_definition_isolates_messages_budgets_and_cleanup(self):
        mesh = Mesh(plugins=[Messaging], budgets={"chat": Budget(1)})
        async with mesh, mesh.launch() as first:
            async with mesh.launch() as second:
                for episode in (first, second):
                    await episode.join("alice")
                    await episode.join("bob")
                self.assertIsNot(first.plugins[0], second.plugins[0])
                await first.dispatch(
                    "alice", "message", {"to": "bob", "text": "private"}
                )
                self.assertEqual(
                    (await second.notifications("bob"))["unread_by_sender"], {}
                )
                self.assertEqual(
                    second.budgets.snapshot("alice")["chat"]["remaining"], 1
                )
                self.assertEqual(
                    first.budgets.snapshot("alice")["chat"]["remaining"], 0
                )
            self.assertFalse(await second.store.active_members())
            self.assertEqual(await first.store.active_members(), {"alice", "bob"})
            self.assertEqual(
                (await first.notifications("bob"))["unread_by_sender"], {"alice": 1}
            )

    async def test_environment_shares_clients_only(self):
        config = SearchEnvConfig(taskset={"id": "agent_search", "dataset": "/unused"})
        env = SearchEnv(config)
        await env.start()
        self.addAsyncCleanup(env.stop)
        session = env.mesh.clients.session
        row = {
            "question": "test",
            "search_gateway_url": "http://unused",
            "search_model_path": "localsearch:one",
        }
        task = SearchTask(SearchData(idx=0, row=row))
        async with env.mesh.launch(task) as a, env.mesh.launch(task) as b:
            self.assertIsNot(a.messaging, b.messaging)
            self.assertIsNot(a.recorder, b.recorder)
            self.assertIsNot(a.agents, b.agents)
            self.assertIs(a.templates, b.templates)
            self.assertIs(a.search.client, b.search.client)
            self.assertIs(
                a.pages.client.terminal_client, b.pages.client.terminal_client
            )
            self.assertIs(
                a.pages.client.fetch_client.fetch, b.pages.client.fetch_client.fetch
            )
            self.assertTrue(
                all(c._http_session is session for c in env.mesh.clients.for_row(row))
            )
            self.assertIsNot(
                a.search.client,
                env.mesh.clients.for_row(
                    dict(row, search_model_path="localsearch:two")
                )[0],
            )
            self.assertIsNot(a.pages.assets, b.pages.assets)
            self.assertIsNot(a.budgets, b.budgets)
            await a.store.collection("web_assets").set("url", "secret")
            self.assertIsNone(await b.store.collection("web_assets").get("url"))
        await env.stop()
        self.assertTrue(session.closed)

    async def test_search_templates_preloaded_without_caching_questions(self):
        config = SearchEnvConfig(taskset={"id": "agent_search", "dataset": "/unused"})
        mesh = SearchMesh(config)
        await mesh.open()
        self.addAsyncCleanup(mesh.close)
        with (
            patch(
                "agent_search.mesh.prompt_templates",
                side_effect=AssertionError("late template load"),
            ),
            patch(
                "agent_search.resources.files",
                side_effect=AssertionError("late file access"),
            ),
        ):
            for question in ["a {raw}", "b {other}"]:
                row = {"question": question, "search_gateway_url": "http://unused"}
                async with mesh.launch(
                    SearchTask(SearchData(idx=0, row=row))
                ) as episode:
                    self.assertEqual(
                        [
                            agent.messages[1]["content"]
                            for agent in episode.agents.values()
                        ],
                        [question] * 4,
                    )

    async def test_timeout_cancels_tool(self):
        mesh = MeshEpisode(
            SlowTool(),
            Messaging(MemoryStore()),
            budgets={"time": Budget(0.03, resource="seconds")},
        )
        self.addAsyncCleanup(mesh.close)
        await mesh.join("a")
        result = await asyncio.wait_for(mesh.dispatch("a", "slow", {}), 1)
        self.assertIn("exhausted", result["error"])
        self.assertIn(
            "error", await mesh.dispatch("a", "message", {"to": "a", "text": "late"})
        )

    async def turn(self, agent, connection, pending, allowance):
        self.allowances.append(allowance)
        await asyncio.sleep(0)
        agent.output_tokens += 1
        return []

    async def test_model_and_tools_share_compute(self):
        mesh = MeshEpisode(
            plugins=[Messaging(MemoryStore())],
            budgets={
                "work": Budget(
                    5, resource="compute", costs={"model": 3, "message": 2}, warn_at=2
                ),
                "tokens": Budget(10, resource="output_tokens", warn_at=9),
            },
        )
        self.addAsyncCleanup(mesh.close)
        agent = await mesh.add_agent(Agent("a", starting_messages=[]))
        self.allowances = []
        ledger = mesh.budgets
        async with ledger.track(agent):
            await ledger.turn(agent, self, None, [], 1)
            result = await mesh.dispatch("a", "message", {"to": "a", "text": "ok"})
            self.assertIn("0 compute", result["budget_warning"])
            self.assertIn("9 output_tokens", result["budget_warning"])
            with self.assertRaises(BudgetExhausted):
                await ledger.turn(agent, self, None, [], 1)
        self.assertEqual(agent.turns, 1)
        self.assertEqual(agent.tool_calls, 1)
        self.assertEqual(ledger.reserved, 0)

    async def test_concurrent_token_reservations_are_settled(self):
        mesh = MeshEpisode(budgets={"shared": Budget(3, resource="output_tokens")})
        self.addAsyncCleanup(mesh.close)
        ledger = mesh.budgets
        ledger.configure(
            SimpleNamespace(
                max_output_tokens_per_agent=8,
                max_tool_calls=None,
                max_turns_per_agent=None,
            )
        )
        self.allowances = []
        agents = [Agent(str(i), starting_messages=[]) for i in range(5)]
        results = await asyncio.gather(
            *(ledger.turn(a, self, None, [], 2) for a in agents), return_exceptions=True
        )
        self.assertEqual(sum(isinstance(r, BudgetExhausted) for r in results), 2)
        self.assertEqual(sum(a.output_tokens for a in agents), 3)
        self.assertEqual(ledger.reserved, 0)
