from unittest import IsolatedAsyncioTestCase

from roster import add_peer

from litemesh import MemoryStore, Mesh
from litemesh.libraries import EvidenceLibrary, SharedLibrary


def issue_tool(name, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"priority": {"type": "integer", "minimum": 1}},
                "required": required,
            },
        },
    }


class Issues(SharedLibrary):
    def should_notify(self, record):
        return record["priority"] == 1


class LibraryTests(IsolatedAsyncioTestCase):
    async def test_conditional_notifications(self):
        storage = MemoryStore()
        issues = Issues(
            storage,
            "issues",
            write=issue_tool("report", ["priority"]),
            query=issue_tool("find", []),
            event="urgent_issue",
        )
        team = Mesh(issues, store=storage)
        self.addAsyncCleanup(team.close)
        await add_peer(team, "a")
        await add_peer(team, "b", issues.watchers())
        await team.dispatch("a", "report", {"priority": 2})
        self.assertEqual(await team.wait("b", 0), {"reason": "timeout"})
        await team.dispatch("a", "report", {"priority": 1})
        self.assertEqual(
            await team.wait("b", 0),
            {"reason": "urgent_issue", "resource_id": "issues_2"},
        )
        self.assertEqual(len((await team.dispatch("b", "find", {}))["issues"]), 2)

    async def test_invalid_writes_are_silent(self):
        storage = MemoryStore()
        library = EvidenceLibrary(storage)
        team = Mesh(library, store=storage)
        self.addAsyncCleanup(team.close)
        await add_peer(team, "a")
        await add_peer(team, "b", library.watchers())
        storage.collection("web_assets")["url"] = "proof"
        valid = {"url": "url", "quote": "proof", "claim": "test"}
        for change in (
            {"author": "b"},
            {"quote": 1},
            {"claim": "  "},
            {"quote_verified": True},
            {"claim": "x" * 2001},
        ):
            result = await team.dispatch("a", "publish_evidence", valid | change)
            self.assertIn("error", result)
        self.assertEqual(await team.wait("b", 0), {"reason": "timeout"})
        self.assertIsNone(await storage.collection("evidence").get("records"))

    async def test_query_acknowledges_only_matches(self):
        storage = MemoryStore()
        library = EvidenceLibrary(storage)
        team = Mesh(library, store=storage)
        self.addAsyncCleanup(team.close)
        await add_peer(team, "a")
        await add_peer(team, "b", library.watchers())
        for url in ("first", "second"):
            storage.collection("web_assets")[url] = "proof"
            await team.dispatch(
                "a",
                "publish_evidence",
                {"url": url, "claim": "claim", "quote": "proof"},
            )
        self.assertIn(
            "error", await team.dispatch("b", "evidence_library", {"unknown": 1})
        )
        self.assertEqual(len((await team.notifications("b"))["notifications"]), 2)
        result = await team.dispatch(
            "b", "evidence_library", {"url": "first", "author": "a"}
        )
        self.assertEqual([r["id"] for r in result["evidence"]], ["evidence_1"])
        self.assertEqual(
            [n["resource_id"] for n in result["notifications"]], ["evidence_2"]
        )
