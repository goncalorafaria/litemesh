import asyncio
from unittest import IsolatedAsyncioTestCase

from agent_search.mesh import search_team
from roster import fixed_mesh

from litemesh import MemoryStore, Messaging, Port, ToolBudget
from litemesh.misc.search import Search


class MeteredCalls(IsolatedAsyncioTestCase):
    async def execute(self, *, query, num_results):
        self.started.append(query)
        await asyncio.sleep(0)
        return {"data": {"results": []}}

    async def team(self, budgets):
        self.started = []
        team = await fixed_mesh(
            [Port(name="a"), Port(name="b")],
            Search(self),
            Messaging(MemoryStore()),
            budgets=budgets,
        )
        self.addAsyncCleanup(team.close)
        return team

    async def test_shared_limit_under_concurrency(self):
        config = {"lookups": ToolBudget(3, ("search",), warn_at=1)}
        team = await self.team(config)
        results = await asyncio.gather(
            *(team.dispatch(name, "search", {"query": "q"}) for name in ("a", "b") * 10)
        )
        self.assertEqual(len(self.started), 3)
        self.assertEqual(sum("error" in r for r in results), 17)
        self.assertEqual(sum("budget_warning" in r for r in results), 2)
        fresh = await self.team(config)
        self.assertEqual(fresh.budgets["lookups"].remaining("a"), 3)

    async def test_overlapping_allowances(self):
        team = await self.team(
            {
                "shared": ToolBudget(2, ("search", "message")),
                "per_agent": ToolBudget(1, ("search",), scope="agent"),
            }
        )
        await team.dispatch("a", "search", {"query": " "})
        await team.dispatch("a", "search", {"query": "ok"})
        blocked = await team.dispatch("a", "search", {"query": "too many"})
        self.assertIn("per_agent", blocked["error"])
        self.assertEqual(team.budgets["shared"].remaining("a"), 1)
        await team.dispatch("b", "message", {"to": "a", "text": "last"})
        self.assertIn("error", await team.dispatch("b", "search", {"query": "over"}))
        self.assertEqual(team.budgets["per_agent"].remaining("b"), 1)
        self.assertEqual(
            len((await team.dispatch("a", "read_messages", {}))["messages"]), 1
        )

    async def test_zero_budget_does_not_block_submission(self):
        team = await search_team(
            {"search_gateway_url": "http://unused", "research_tool_budget": 0}, ["a"]
        )
        self.addAsyncCleanup(team.close)
        self.assertIn("error", await team.dispatch("a", "search", {"query": "blocked"}))
        self.assertTrue(
            (await team.dispatch("a", "submit", {"answer": "done"}))["accepted"]
        )
