from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from tmax_async_spawn.direct_runner import RunnerConfig
from tmax_async_spawn.mesh import TerminalSpawnEpisode

from agent_terminal.environment import TerminalEnvConfig
from agent_terminal.mesh import TerminalEpisode
from litemesh import (
    MemoryStore,
    MeshEpisode,
    Messaging,
    Notifications,
    Port,
    Submissions,
    Wait,
)
from litemesh.libraries import EvidenceLibrary
from litemesh.storage import CacheStorage


class PortTests(IsolatedAsyncioTestCase):
    async def test_port_with_shared_watchers_limits_tools(self):
        store = MemoryStore()
        chat = Messaging(store)
        async with MeshEpisode(chat, Submissions(store), store=store) as mesh:
            await mesh.bind(Port(name="lead", tools=[chat], watchers=[chat.watch_dm()]))
            self.assertIs(mesh.ports["lead"], mesh.agents["lead"].port)
            self.assertEqual(
                set(mesh.ports["lead"].routes),
                {"message", "read_messages", "wait", "check_notifications"},
            )
            with self.assertRaisesRegex(ValueError, "explicit Wait"):
                Port(tools=[Wait([])], watchers=[chat.watch_dm()])

    async def test_explicit_interfaces_control_dispatch_and_notifications(self):
        storage = MemoryStore()
        messaging = Messaging(storage)
        evidence = EvidenceLibrary(storage)
        submissions = Submissions(storage)
        mesh = MeshEpisode(plugins=[messaging, evidence, submissions], budgets={})
        self.addAsyncCleanup(mesh.close)
        watchers = [
            messaging.watch_dm(),
            messaging.watch_broadcast(),
            evidence.watch_published(),
            submissions.watch_submitted(),
        ]
        await mesh.bind(
            Port(
                name="lead",
                tools=[
                    messaging,
                    evidence,
                    Wait(watchers),
                    Notifications(watchers),
                    submissions,
                ],
            )
        )
        await mesh.bind(Port(name="worker", tools=[messaging]))
        self.assertEqual(
            {s["function"]["name"] for s in mesh.schemas("worker")},
            {"message", "read_messages"},
        )
        with self.assertRaises(ValueError):
            mesh.schemas()
        for key in ("wait", "check_notifications", "submit", "publish_evidence"):
            self.assertIn(
                "error", await mesh.dispatch("worker", key, {"answer": "blocked"})
            )
        self.assertEqual(submissions.answers, {})
        self.assertEqual(
            await mesh.dispatch("worker", "message", {"to": "lead", "text": "done"}),
            {"sent": True},
        )
        self.assertEqual(
            (await mesh.dispatch("lead", "wait", {"timeout_seconds": 0}))[
                "unread_by_sender"
            ],
            {"worker": 1},
        )
        await mesh.dispatch("lead", "submit", {"answer": "ok"})
        self.assertEqual(storage.collection("answers")["lead"], "ok")

    async def test_wait_and_notification_filters_are_independent(self):
        messages = Messaging(MemoryStore())
        mesh = MeshEpisode(plugins=[messages])
        self.addAsyncCleanup(mesh.close)
        await mesh.join(
            "a",
            tools=[
                Wait([messages.watch_dm()]),
                Notifications([messages.watch_broadcast()]),
            ],
        )
        await mesh.join("b", tools=[messages])
        await mesh.dispatch("b", "message", {"to": "all", "text": "hello"})
        self.assertEqual(await mesh.wait("a", 0), {"reason": "timeout"})
        self.assertEqual((await mesh.notifications("a"))["unread_by_sender"], {"b": 1})
        await mesh.dispatch("b", "message", {"to": "a", "text": "direct"})
        self.assertEqual(await mesh.wait("a", 0), {"reason": "inbox"})
        self.assertEqual((await mesh.notifications("a"))["unread_by_sender"], {"b": 1})

    async def test_check_notifications_preserves_wait_only_events(self):
        storage = MemoryStore()
        evidence = EvidenceLibrary(storage)
        messages = Messaging(storage)
        mesh = MeshEpisode(plugins=[evidence, messages], store=storage)
        self.addAsyncCleanup(mesh.close)
        await mesh.join(
            "a",
            tools=[
                Wait([evidence.watch_published()]),
                Notifications([messages.watch_dm()]),
            ],
        )
        await mesh.publish("evidence_published", "b", "record")
        result = await mesh.dispatch("a", "check_notifications", {})
        self.assertNotIn("notifications", result)
        self.assertEqual((await mesh.wait("a", 0))["resource_id"], "record")

    async def test_empty_mesh_has_no_implicit_messaging(self):
        mesh = MeshEpisode(plugins=[])
        self.addAsyncCleanup(mesh.close)
        await mesh.join("solo", tools=[])
        self.assertEqual(mesh.schemas("solo"), [])
        self.assertIn("error", await mesh.dispatch("solo", "message", {}))

    async def test_terminal_templates_and_schemas_reused_across_rollouts(self):
        cfg = RunnerConfig(
            model="test", max_agents=2, output_tokenizer="fake-tokenizer-for-test"
        )
        fixed_config = TerminalEnvConfig(
            podman_registry="http://test",
            max_agents=2,
            output_tokenizer=cfg.output_tokenizer,
        )
        with patch("tmax_async_spawn.commands.Tokenizer") as tokenizer:
            first = TerminalSpawnEpisode(AsyncMock(), cfg)
            fixed = TerminalEpisode(AsyncMock(), fixed_config)
            self.addAsyncCleanup(first.close)
            self.addAsyncCleanup(fixed.close)
            leader = await first.create_leader("first")
            await first.spawning.create(first, "first child", leader)
            schemas = first.schemas(leader.id)
            first.schemas("agent_2")
            peers = await fixed.create_agents(
                SimpleNamespace(data=SimpleNamespace(row={"question": "one"}))
            )
            fixed.schemas(peers[0].id)
            schemas[0]["function"]["name"] = "mutated"
            with patch(
                "pathlib.Path.read_text",
                side_effect=AssertionError("unexpected file read"),
            ):
                second = TerminalSpawnEpisode(AsyncMock(), cfg)
                other = TerminalEpisode(AsyncMock(), fixed_config)
                self.addAsyncCleanup(second.close)
                self.addAsyncCleanup(other.close)
                await other.create_agents(
                    SimpleNamespace(data=SimpleNamespace(row={"question": "two"}))
                )
                root = await second.create_leader("second")
                with patch(
                    "tmax_async_spawn.mesh.load_prompt",
                    side_effect=AssertionError("child prompt read"),
                ):
                    child = await second.spawning.create(second, "different", root)
                self.assertEqual(child.messages[-1]["content"], "different")
                self.assertNotEqual(
                    second.schemas(root.id)[0]["function"]["name"], "mutated"
                )
                self.assertIsNot(first.commands.store, second.commands.store)
                self.assertIsNot(first.ports[root.id], second.ports[root.id])
                self.assertIs(first.commands.tokenizer, second.commands.tokenizer)
                self.assertIsNot(first.store, second.store)
                self.assertIsNot(first.budgets, second.budgets)
                self.assertIs(
                    fixed.peer.starting_messages[0]["content"],
                    other.peer.starting_messages[0]["content"],
                )
                tokenizer.from_file.assert_called_once()

    async def test_cache_namespaces_share_only_connection(self):
        client = AsyncMock()
        a, b = (CacheStorage(client).collection("answers") for _ in range(2))
        self.assertIs(a.client, b.client)
        self.assertNotEqual(a.key("agent_1"), b.key("agent_1"))
