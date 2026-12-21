"""Four Verifiers seats with local model, gateway and judge fixtures."""

import asyncio
import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import verifiers.v1 as vf
from helpers import Agent

from agent_search.environment import (
    SearchData,
    SearchEnv,
    SearchEnvConfig,
    SearchTask,
    search_team,
)
from agent_search.mesh import SearchEpisode
from agent_search.metrics import SearchMetrics
from litemesh import MemoryStore
from litemesh.names import public_agent_names


async def reply(agent, prompt):
    turn = len(agent.calls)
    if turn > 1:
        assert len(prompt) == 1 and prompt[0].tool_call_id == str(turn - 1)
    calls = [
        ("message", {"to": "all", "text": "checking"}),
        ("search", {"query": "example"}),
        ("webterminal", {"command": "browse https://example.test"}),
        (
            "publish_evidence",
            {
                "url": "https://example.test",
                "claim": "Example",
                "quote": "The answer is Example.",
            },
        ),
        ("wait", {"events": ["evidence_published"], "timeout_seconds": 1}),
        ("evidence_library", {}),
        ("read_messages", {}),
        ("submit", {"answer": "Example"}),
    ]
    tool, args = calls[turn - 1]
    await asyncio.sleep(0)
    return vf.Segment(
        messages=[
            vf.AssistantMessage(
                tool_calls=[
                    vf.ToolCall(id=str(turn), name=tool, arguments=json.dumps(args))
                ]
            )
        ]
    )


class SearchTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        client = AsyncMock()
        client.execute.return_value = {"data": {"results": []}}
        self.enterContext(
            patch("agent_search.clients.SearchClient", return_value=client)
        )
        self.enterContext(
            patch(
                "agent_search.clients.TerminalExecutionClient.execute",
                return_value={"success": True, "stdout": "The answer is Example."},
            )
        )
        self.storage = MemoryStore()
        await self.storage.collection("web_assets").set(
            "https://example.test", "The answer is Example."
        )
        self.row = {
            "question": "Find the answer",
            "answer": "PRIVATE-GOLD",
            "search_gateway_url": "http://unused",
            "evaluation_seed": 42,
        }

    async def test_shared_assets_and_private_answers(self):
        team = await search_team(self.row, ["a", "b"])
        self.addAsyncCleanup(team.close)
        args = {
            "url": "https://example.test",
            "quote": "The answer is Example.",
            "claim": "Example",
        }
        self.assertIn("error", await team.dispatch("b", "publish_evidence", args))
        await team.store.collection("web_assets").set(args["url"], args["quote"])
        await team.dispatch(
            "a", "webterminal", {"command": "browse https://example.test"}
        )
        self.assertIn(
            "error",
            await team.dispatch("b", "publish_evidence", {**args, "quote": "invented"}),
        )
        self.assertTrue((await team.dispatch("b", "publish_evidence", args))["success"])
        self.assertTrue(
            (await team.dispatch("a", "evidence_library", {}))["evidence"][0][
                "quote_verified"
            ]
        )
        await team.dispatch("a", "submit", {"answer": "mine"})
        self.assertNotIn("b", team.submissions.answers)

    async def test_search_and_browse_share_one_budget_per_peer(self):
        team = await search_team(
            dict(self.row, research_tool_budget=2), ["a", "b"], store=self.storage
        )
        self.addAsyncCleanup(team.close)
        await team.dispatch("a", "search", {"query": ""})
        first = await team.dispatch("a", "search", {"query": "example"})
        self.assertNotIn("budget_warning", first)
        last = await team.dispatch(
            "a", "webterminal", {"command": "browse https://example.test"}
        )
        self.assertIn("budget_warning", last)
        self.assertIn("error", await team.dispatch("a", "search", {"query": "over"}))
        self.assertIn("results", await team.dispatch("b", "search", {"query": "own"}))
        self.assertEqual(team.budgets["research"].calls, {"a": 2, "b": 1})

    async def test_shared_verifiers_budget(self):
        config = SearchEnvConfig(
            taskset={"id": "agent_search", "dataset": "/unused"},
            budgets={
                "research": {
                    "limit": 2,
                    "tools": ["search", "webterminal"],
                    "scope": "rollout",
                    "warn_at": 1,
                }
            },
        )
        team = SearchEpisode(config, self.storage)
        self.addAsyncCleanup(team.close)
        peers = await team.create_agents(SearchTask(SearchData(idx=0, row=self.row)))
        self.assertIn("entire team shares 2", str(peers[0].messages))
        first = await team.dispatch(peers[0].id, "search", {"query": "example"})
        self.assertIn("1 call remaining", first["budget_warning"])
        last = await team.dispatch(
            peers[1].id, "webterminal", {"command": "browse https://example.test"}
        )
        self.assertIn("0 calls remaining", last["budget_warning"])
        blocked = await team.dispatch(peers[2].id, "search", {"query": "over"})
        self.assertIn("exhausted", blocked["error"])
        self.assertTrue(
            (await team.dispatch(peers[2].id, "submit", {"answer": "done"}))["accepted"]
        )

    async def test_four_agent_episode(self):
        agents = SimpleNamespace(
            **{
                f"agent_{i}": Agent(f"agent_{i}", vf.Sampling(max_tokens=64), reply)
                for i in range(1, 5)
            }
        )
        for agent in vars(agents).values():
            agent.trace.num_input_tokens = 0
            agent.trace.stop_condition = "user_closed"
        config = SearchEnvConfig(
            taskset={"id": "agent_search", "dataset": "/unused"},
            **{name: {"harness": {"id": "agent_search"}} for name in vars(agents)},
        )
        env = SearchEnv(config, store_factory=lambda: self.storage)
        self.row["search_judge"] = {"model": "fixture"}
        self.row["organization_hint"] = {"prompt": "agent_1 coordinates."}
        task = SearchTask(SearchData(idx=0, row=self.row))
        with patch(
            "agent_search.search_judge.judge_answer", return_value={"correct": 1}
        ) as judge:
            await asyncio.wait_for(env.run(task, agents), 5)
        self.assertEqual(judge.await_count, 4)
        await env.finalize(
            task, SimpleNamespace(traces=[a.trace for a in vars(agents).values()])
        )
        for agent in vars(agents).values():
            facts = agent.trace.info["search"]
            self.assertEqual(facts["research"]["answer"], "Example")
            self.assertEqual(facts["broadcasts"], 4)
            self.assertEqual(
                facts["counters"], {"inbox_reads": 4, "nonempty_inbox_reads": 4}
            )
            self.assertEqual(facts["tool_calls"], 8)
            self.assertEqual(facts["latency"]["model_calls"], 8)
            self.assertGreater(
                facts["research"]["milestones"][-1]["team_output_tokens"], 0
            )
            self.assertEqual(facts["seed"], 42)
            self.assertEqual(
                len(facts["partner_presentation"][facts["public_name"]]), 3
            )
            self.assertEqual(len(facts["research"]["evidence"]), 4)
            self.assertNotIn(
                "PRIVATE-GOLD", agent.task.data.system_prompt + str(agent.calls)
            )
            self.assertEqual(agent.trace.metrics["team_success"], 1)

    async def test_mesh_submission_is_independent_of_metrics(self):
        config = SearchEnvConfig(taskset={"id": "agent_search", "dataset": "/unused"})
        team = SearchEpisode(config, MemoryStore())
        self.addAsyncCleanup(team.close)
        peers = await team.create_agents(SearchTask(SearchData(idx=0, row=self.row)))
        self.assertEqual(
            [p.id for p in peers], list(public_agent_names(42, 4, 64).values())
        )
        self.assertIn(team.metrics, team.plugins)
        self.assertEqual(set(team.ports), {p.id for p in peers})
        with patch.object(SearchMetrics, "on_call", return_value=None):
            await team.dispatch(peers[0].id, "submit", {"answer": ""})
            self.assertEqual(peers[0].status, "running")
            await team.dispatch(peers[0].id, "submit", {"answer": "Example"})
        self.assertEqual(peers[0].status, "submitted")
        self.assertTrue(all(peer.status == "running" for peer in peers[1:]))
        self.assertNotIn(
            "research_tool", [e["event"] for e in team.recorder.snapshot()]
        )

    def test_names_scale_past_sixteen(self):
        aliases = public_agent_names(42, 64, 64)
        self.assertEqual(len(aliases), 64)
        self.assertEqual(set(aliases.values()), {f"agent_{i}" for i in range(1, 65)})
        self.assertEqual(aliases, public_agent_names(42, 64, 64))

    async def test_peer_submission_is_private_and_wakes_waiter(self):
        team = await search_team(
            self.row, ["agent_19", "agent_27", "agent_33", "agent_64"]
        )
        self.addAsyncCleanup(team.store.close)
        waiting = asyncio.create_task(
            team.wait("agent_27", 2, ["peer_submitted"], sender="agent_19")
        )
        await asyncio.sleep(0)
        await team.dispatch("agent_19", "submit", {"answer": ""})
        await team.dispatch("agent_33", "submit", {"answer": "other"})
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        result = await team.dispatch(
            "agent_19", "submit", {"answer": "my private answer"}
        )
        self.assertEqual((await waiting)["resource_id"], "agent_19")
        self.assertEqual([n["from"] for n in result["notifications"]], ["agent_33"])
        notices = await team.dispatch("agent_27", "check_notifications", {})
        self.assertEqual(
            notices["notifications"],
            [
                {"event": "peer_submitted", "from": name, "resource_id": name}
                for name in ("agent_33", "agent_19")
            ],
        )
        self.assertEqual(
            await team.wait("agent_27", 0, ["peer_submitted"]), {"reason": "timeout"}
        )
