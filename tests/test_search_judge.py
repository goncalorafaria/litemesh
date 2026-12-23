"""Exercise the real JudgeClient against a local HTTP gateway."""

import asyncio
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from agent_search.clients import SearchClients
from agent_search.environment import SearchEnv, SearchEnvConfig
from agent_search.search_judge import judge_team
from aiohttp import web
from aiohttp.test_utils import TestServer
from literegistry.coop.endpoints import get_endpoint_registry, wait_for_endpoint


class GatewayGrading(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.label = "pass"
        app = web.Application()
        app.router.add_get("/health", self.health)
        app.router.add_post("/judge", self.grade)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        self.server = server
        self.row = {
            "search_gateway_url": str(server.make_url("/")),
            "search_judge": {"model": "grader", "service": "custom-pool"},
            "question": "What is the capital of France?",
            "answer": "Paris",
        }

    async def health(self, request):
        return web.Response(text="healthy")

    async def tool(self, request):
        body = await request.json()
        return web.json_response({"path": request.path, "body": body})

    async def grade(self, request):
        self.requests.append(await request.json())
        return web.json_response({"judgments": [{"label": self.label}]})

    async def test_ungraded_environment_skips_judge_setup(self):
        env = SearchEnv(
            SearchEnvConfig(taskset={"id": "agent_search", "dataset": "/unused"})
        )
        task, mesh = Mock(), Mock()
        task.data.row = {"question": "Ungraded"}
        with patch.object(env.clients, "judge") as judge:
            await env.record_result(task, mesh, {"answers": {}}, "group")
        judge.assert_not_called()
        mesh.metrics.record_traces.assert_called_once_with(mesh, {})

    async def test_gateway_selects_pool_separately_from_model(self):
        clients = SearchClients()
        await clients.open()
        self.addAsyncCleanup(clients.close)
        results = await judge_team(
            self.row,
            ["a", "b", "c"],
            {"a": "Paris", "b": "Paris, France"},
            clients.judge(self.row),
        )
        self.assertEqual([r["correct"] for r in results.values()], [1, 1, 0])
        self.assertCountEqual(
            [r["output"] for r in self.requests], ["Paris", "Paris, France"]
        )
        for request in self.requests:
            self.assertEqual(request["model_path"], "custom-pool")
            self.assertEqual(request["model"], "grader")
            self.assertEqual(request["input"], self.row["question"])
            self.assertIn("Paris", request["rubrics"][0])

    async def test_invalid_judgment_does_not_become_a_negative_reward(self):
        del self.row["search_judge"]["service"]
        self.label = "error"
        with self.assertRaisesRegex(RuntimeError, "Invalid judge label"):
            await judge_team(
                self.row, ["a"], {"a": "Paris"}, SearchClients().judge(self.row)
            )
        self.assertEqual(self.requests[0]["model_path"], "judge")

    async def test_rediscover_after_cached_gateway_disappears(self):
        directory = self.enterContext(TemporaryDirectory())
        location = f"sqlite://{directory}/head.sqlite3"
        registry = get_endpoint_registry(location)
        self.addAsyncCleanup(registry.close)
        del self.row["search_gateway_url"]
        await registry.publish(
            "gateway", str(self.server.make_url("/")), publisher_id="primary"
        )
        lookup = self.enterContext(
            patch(
                "literegistry_tool_client.gateway.wait_for_endpoint",
                wraps=wait_for_endpoint,
            )
        )
        env = SearchEnv(
            SearchEnvConfig(
                taskset={"id": "agent_search", "dataset": "/unused"},
                gateway_registry="head+" + location,
            )
        )
        await env.start()
        self.addAsyncCleanup(env.stop)
        clients = env.clients
        judge = clients.judge(self.row)
        lookup.assert_awaited_once_with(
            location, "gateway", timeout=30, healthcheck="http"
        )
        await judge_team(self.row, ["a"], {"a": "Paris"}, judge)
        lookup.assert_awaited_once_with(
            location, "gateway", timeout=30, healthcheck="http"
        )
        search, fetch, terminal = clients.for_row(self.row)
        await self.server.close()

        app = web.Application()
        app.router.add_get("/health", self.health)
        app.router.add_post("/judge", self.grade)
        app.router.add_post("/search", self.tool)
        app.router.add_post("/terminal", self.tool)
        replacement = TestServer(app)
        await replacement.start_server()
        self.addAsyncCleanup(replacement.close)
        await registry.publish(
            "gateway", str(replacement.make_url("/")), publisher_id="primary"
        )
        answers = {"a": "Paris", "b": "Paris"}
        results, links, page, pipeline = await asyncio.gather(
            judge_team(self.row, list(answers), answers, judge),
            search.execute(query="Paris"),
            fetch.execute(url="https://example.org"),
            terminal.execute(command="head", contents="Paris"),
        )
        self.assertEqual((links["path"], links["body"]["mode"]), ("/search", "query"))
        self.assertEqual((page["path"], page["body"]["mode"]), ("/search", "url"))
        self.assertEqual(pipeline["path"], "/terminal")
        self.assertIs(clients.for_row(self.row)[0], search)
        self.assertIs(clients.judge(self.row), judge)
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(lookup.await_count, 2)
        await judge_team(self.row, list(answers), answers, judge)
        self.assertEqual(lookup.await_count, 2)
        for result in results.values():
            self.assertEqual(result["endpoint"], str(replacement.make_url("/judge")))
            self.assertEqual(result["correct"], 1)
