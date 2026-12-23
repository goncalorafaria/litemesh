"""Named collections in a search rollout, using preloaded page bodies."""

import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agent_search.mesh import search_team

from litemesh import MemoryCollection, MemoryStore

URL = "https://example.test/page"
QUOTE = "a shared page"


class AssetTests(IsolatedAsyncioTestCase):
    async def team(self, store=None):
        team = await search_team(
            {"search_gateway_url": "http://unused"}, ["a", "b"], store=store
        )
        self.addAsyncCleanup(team.close)
        return team

    async def fetch_page(self, *, url):
        await self.fetch_barrier.wait()
        return {"success": True, "data": {"content": url}}

    async def run_command(self, *, command, contents, truncation):
        await self.command_barrier.wait()
        return {"success": True, "stdout": contents}

    async def test_concurrent_browsing_only_shares_the_fetch(self):
        team = await search_team(
            {"search_gateway_url": "http://unused"}, ["a", "b", "c"]
        )
        self.addAsyncCleanup(team.close)
        self.fetch_barrier = asyncio.Barrier(2)
        self.command_barrier = asyncio.Barrier(3)
        client = team.pages.client
        fetch = client.fetch_client.fetch
        fetch.execute = AsyncMock(side_effect=self.fetch_page)
        client.terminal_client.execute = AsyncMock(side_effect=self.run_command)
        urls = [URL, URL, URL + "/other"]
        async with asyncio.timeout(3):
            replies = await asyncio.gather(
                *(
                    team.dispatch(
                        name, "webterminal", {"command": f"browse {url} | head"}
                    )
                    for name, url in zip(team.names, urls, strict=True)
                )
            )
        self.assertEqual([reply["stdout"] for reply in replies], urls)
        self.assertEqual(fetch.execute.await_count, 2)

    async def test_failed_fetch_can_be_retried(self):
        team = await self.team()
        client = team.pages.client
        client.fetch_client.fetch.execute = AsyncMock(
            side_effect=[
                {"success": False, "error": "busy"},
                {"success": True, "data": {"content": QUOTE}},
            ]
        )
        client.terminal_client.execute = AsyncMock(return_value={"stdout": QUOTE})
        args = {"command": f"browse {URL} | head"}
        self.assertIn("busy", (await team.dispatch("a", "webterminal", args))["stderr"])
        self.assertEqual(
            (await team.dispatch("b", "webterminal", args))["stdout"], QUOTE
        )

    async def test_direct_dictionary_access(self):
        storage = MemoryStore()
        storage.collection("evidence")["records"] = []
        storage.collection("evidence")["records"].append({"id": 1})
        self.assertEqual(storage.data["evidence.records"], [{"id": 1}])
        await storage.collection("evidence").set("records", [{"id": 2}])
        self.assertEqual(storage.collection("evidence")["records"], [{"id": 2}])
        del storage.collection("evidence")["records"]
        with self.assertRaises(KeyError):
            storage.collection("evidence")["records"]

    async def test_flat_dictionary(self):
        data = {}
        storage = MemoryStore(data=data)
        await storage.collection("web_assets").set(URL, QUOTE)
        self.assertEqual(data, {f"web_assets.{URL}": QUOTE})
        self.assertEqual(await storage.collection("web_assets").get(URL), QUOTE)
        with self.assertRaises(ValueError):
            storage.collection("web_assets.https")
        await storage.collection("web_assets").delete(URL)
        self.assertEqual(data, {})

    async def test_isolation_and_snapshots(self):
        team = await self.team()
        pages = team.store.collection("web_assets")
        await pages.set(URL, QUOTE)
        self.assertIsNone(await team.store.collection("evidence").get(URL))
        other = await self.team()
        self.assertIsNone(await other.store.collection("web_assets").get(URL))
        await pages.delete(URL)
        self.assertIsNone(await pages.get(URL))

    async def test_concurrent_publish_uses_one_backend(self):
        backend = MemoryStore()
        team = await self.team(MemoryStore(storage=backend))
        await backend.collection("web_assets").set(URL, QUOTE)
        args = {"url": URL, "quote": QUOTE, "claim": "shared"}
        results = await asyncio.gather(
            *(team.dispatch(name, "publish_evidence", args) for name in ("a", "b"))
        )
        self.assertEqual({r["id"] for r in results}, {"evidence_1", "evidence_2"})
        records = await backend.collection("evidence").get("records")
        self.assertEqual({r["author"] for r in records}, {"a", "b"})
        records.clear()
        self.assertEqual(
            len((await team.dispatch("a", "evidence_library", {}))["evidence"]), 2
        )
        await team.dispatch("a", "message", {"to": "b", "text": "check"})
        self.assertTrue(await backend.collection("messages").get("b"))
        await team.dispatch("a", "submit", {"answer": "private"})
        self.assertEqual(await backend.collection("answers").get("a"), "private")

    async def test_override_only_web_assets(self):
        pages = MemoryCollection()
        team = await self.team(MemoryStore(collections={"web_assets": pages}))
        await pages.set(URL, QUOTE)
        result = await team.dispatch(
            "b", "publish_evidence", {"url": URL, "quote": QUOTE, "claim": "shared"}
        )
        self.assertTrue(result["success"])
        self.assertIsNone(await pages.get("records"))
