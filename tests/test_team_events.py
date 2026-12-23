import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from roster import add_peer, fixed_mesh
from tmax_async_spawn.commands import Commands

from litemesh import (
    MemoryCollection,
    MemoryStore,
    Mesh,
    Messaging,
    Port,
    Submissions,
    Watch,
)
from litemesh.libraries import EvidenceLibrary
from litemesh.misc.search import Search, WebTerminal


class TeamTests(IsolatedAsyncioTestCase):
    async def test_private_and_forum_delivery(self):
        storage = MemoryStore()
        team = Mesh(
            plugins=[Messaging(storage), Submissions(storage, recipient="parent")],
            store=storage,
        )
        for name in ("a", "b", "c"):
            await add_peer(team, name)
        await team.dispatch("a", "message", {"to": "b", "text": "private"})
        await team.dispatch("a", "message", {"to": "all", "text": "public"})
        self.assertEqual(
            [m["text"] for m in await team.store.drain("messages", "c")], ["public"]
        )
        self.assertEqual(await team.store.drain("messages", "a"), [])
        self.assertEqual(await team.wait("b", 0, ["submission"]), {"reason": "timeout"})
        await team.finish("c", "b", {"agent_id": "c", "summary": "done"})
        self.assertEqual(
            await team.wait("b", 0, ["submission"], sender="c"), {"reason": "inbox"}
        )
        self.assertEqual(len(await team.store.drain("messages", "b")), 2)
        self.assertEqual(await team.store.drain("submissions", "a"), [])

    async def test_private_answer_only_announces_sender(self):
        submissions = Submissions(MemoryStore())
        team = Mesh(plugins=[submissions])
        self.addAsyncCleanup(team.close)
        await add_peer(team, "a")
        await add_peer(team, "b")
        self.assertNotIn("read_submissions", team.routes)
        await team.dispatch("a", "submit", {"answer": "secret"})
        notices = await team.notifications("b", acknowledge=True)
        self.assertEqual(
            notices["notifications"],
            [{"event": "peer_submitted", "from": "a", "resource_id": "a"}],
        )
        duplicate = await team.dispatch("a", "submit", {"answer": "replacement"})
        self.assertIn("error", duplicate)
        self.assertEqual(submissions.answers, {"a": "secret"})
        self.assertNotIn("notifications", await team.notifications("b"))

    async def test_only_parent_reads_failed_worker_report(self):
        storage = MemoryStore()
        team = Mesh(
            plugins=[Messaging(storage), Submissions(storage, recipient="parent")],
            store=storage,
        )
        self.addAsyncCleanup(team.close)
        for name in ("lead", "worker", "other"):
            await add_peer(team, name)
        await team.finish("worker", "lead", {"status": "failed"})
        self.assertEqual((await team.notifications("lead"))["unread_submissions"], 1)
        for name, expected in (
            ("other", []),
            ("lead", [{"agent_id": "worker", "status": "failed"}]),
            ("lead", []),
        ):
            reply = await team.dispatch(name, "read_submissions", {})
            self.assertEqual(reply["submissions"], expected)

    async def test_evidence_wakes_only_subscribers(self):
        storage = MemoryStore()
        storage.collection("web_assets")["url"] = "proof"
        team = Mesh(
            plugins=[Messaging(storage), EvidenceLibrary(storage)], store=storage
        )
        await add_peer(team, "a")
        await add_peer(team, "b", [Watch("evidence_published", sender="a")])
        await add_peer(team, "c")
        waiting = asyncio.create_task(team.wait("b", 1, ["evidence_published"]))
        await asyncio.sleep(0)
        await team.dispatch(
            "a", "publish_evidence", {"quote": "invalid", "url": "url", "claim": "test"}
        )
        await team.dispatch("a", "message", {"to": "b", "text": "hi"})
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        await team.dispatch(
            "a", "publish_evidence", {"quote": "proof", "url": "url", "claim": "test"}
        )
        self.assertEqual((await waiting)["resource_id"], "evidence_1")
        self.assertFalse((await team.notifications("c")).get("notifications"))
        self.assertEqual(
            (await team.dispatch("b", "check_notifications", {}))["notifications"][0][
                "from"
            ],
            "a",
        )
        self.assertFalse((await team.notifications("b")).get("notifications"))

    async def test_output_and_completion_are_distinct(self):
        terminal = Mock()
        terminal.client.start_command = AsyncMock(
            return_value={"command_id": "k", "started": True}
        )
        terminal.client.read_command = self.read
        self.responses = asyncio.Queue()
        commands = Commands(terminal)
        self.addAsyncCleanup(commands.close)
        team = Mesh(commands)
        await add_peer(team, "a", commands.watchers(owner="a"))
        await add_peer(team, "b")
        await team.watch("b", commands.watch_finished(command_id="k"))
        await team.dispatch("a", "bash_start", {"command": "task"})
        waiting = asyncio.create_task(team.wait("b", 1, ["command_finished"], "k"))
        await self.responses.put({"command_id": "k", "stdout": "abc", "done": False})
        self.assertEqual(
            (await team.wait("a", 1, ["command_output"]))["reason"], "command_output"
        )
        self.assertFalse(waiting.done())
        await self.responses.put({"command_id": "k", "done": True, "exit_code": 3})
        self.assertEqual((await waiting)["reason"], "command_finished")
        notices = (await team.notifications("b"))["notifications"]
        self.assertEqual(len(notices), 1)
        self.assertEqual(notices[0]["output_chars"], 3)
        self.assertEqual(
            (await team.dispatch("b", "bash_read", {"command_id": "k"}))["stdout"],
            "abc",
        )
        self.assertEqual(
            (await team.dispatch("a", "bash_read", {"command_id": "k"}))["exit_code"], 3
        )
        self.assertEqual(await commands.store.unread("a"), [])

    async def read(self, owner, key, wait_ms):
        return await self.responses.get()

    async def test_two_clients_one_backend(self):
        storage = MemoryStore()
        writer = Mesh(plugins=[Messaging(storage)], store=storage)
        reader = Mesh(plugins=[Messaging(storage)], store=writer.store)
        await add_peer(writer, "leader")
        await add_peer(reader, "worker")
        waiting = asyncio.create_task(reader.wait("worker", 1, ["dm"], sender="leader"))
        await asyncio.sleep(0)
        await writer.dispatch("leader", "message", {"to": "worker", "text": "check"})
        self.assertEqual((await waiting)["reason"], "inbox")
        self.assertEqual(
            (await reader.dispatch("worker", "read_messages", {}))["messages"][0][
                "text"
            ],
            "check",
        )
        self.assertEqual(await writer.store.drain("messages", "worker"), [])
        await writer.store.close()

    async def test_cancellation_unsubscribing_and_close(self):
        storage = MemoryStore()
        team = Mesh(
            plugins=[Messaging(storage), EvidenceLibrary(storage)], store=storage
        )
        await add_peer(team, "a")
        await add_peer(team, "b")
        await team.watch("b", Watch("evidence_published"))
        await team.watch("b", Watch("evidence_published"), enabled=False)
        await team.publish("evidence_published", "a", "e1")
        self.assertEqual(await team.wait("b", 0), {"reason": "timeout"})
        waiting = asyncio.create_task(team.wait("b"))
        await asyncio.sleep(0)
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        self.assertEqual(await team.wait("a", 0), {"reason": "timeout"})
        waiting = asyncio.create_task(team.wait("b"))
        await asyncio.sleep(0)
        await team.store.close()
        self.assertEqual(await waiting, {"reason": "closed"})

    async def test_watch_is_harness_only_and_wait_cannot_subscribe(self):
        storage = MemoryStore()
        team = Mesh(
            plugins=[Messaging(storage), EvidenceLibrary(storage)], store=storage
        )
        await add_peer(team, "a")
        await add_peer(team, "b")
        self.assertNotIn("watch", [s["function"]["name"] for s in team.schemas()])
        self.assertIn(
            "error", await team.dispatch("b", "watch", {"event": "evidence_published"})
        )
        self.assertIn(
            "error",
            await team.dispatch("b", "wait", {"events": ["evidence_published"]}),
        )
        await team.publish("evidence_published", "a", "e1")
        self.assertNotIn("notifications", await team.notifications("b"))
        self.assertEqual(await team.wait("b", 0), {"reason": "timeout"})

    async def test_named_collections_preserve_unread_items(self):
        notices = MemoryCollection()
        storage = MemoryStore(collections={"notifications": notices})
        await storage.join("reader")
        event = {"event": "dm", "from": "sender"}
        await asyncio.gather(
            *(
                storage.deliver("messages", {"reader"}, event, {"id": i})
                for i in range(20)
            )
        )
        progress = {"event": "command_output", "resource_id": "cmd"}
        await storage.put_notice("reader", dict(progress, output_chars=10))
        await storage.put_notice("reader", dict(progress, output_chars=20))
        self.assertEqual(await notices.get("reader"), [dict(progress, output_chars=20)])
        events = await storage.pending_events("reader", acknowledge=True)
        self.assertEqual(len(events), 21)
        self.assertIsNone(await notices.get("reader"))
        self.assertEqual(len(storage.data["messages.reader"]), 20)
        items = await storage.drain("messages", "reader")
        self.assertEqual({item["id"] for item in items}, set(range(20)))
        self.assertEqual(await storage.pending_events("reader"), [])

    async def test_messaging_owns_its_collection(self):
        storage = MemoryStore()
        messaging = Messaging(storage)
        team = Mesh(messaging, store=storage)
        self.addAsyncCleanup(team.close)
        self.assertIs(messaging.messages, storage.collection("messages"))
        await add_peer(team, "writer")
        await add_peer(team, "reader")
        await team.dispatch("writer", "message", {"to": "reader", "text": "hello"})
        self.assertEqual(len(storage.data["messages.reader"]), 1)
        self.assertEqual(await team.wait("reader", 0, ["dm"]), {"reason": "inbox"})
        reply = await team.dispatch("reader", "read_messages", {})
        self.assertEqual(reply["messages"][0]["text"], "hello")
        self.assertNotIn("messages.reader", storage.data)
        self.assertEqual(await team.wait("reader", 0, ["dm"]), {"reason": "timeout"})

    async def test_separate_stores(self):
        messages = MemoryCollection()
        storage = MemoryStore(collections={"messages": messages})
        storage.collection("web_assets")["url"] = "proof"
        team = Mesh(
            plugins=[
                Messaging(storage),
                EvidenceLibrary(storage),
                Submissions(storage, recipient="parent"),
            ],
            store=storage,
        )
        self.assertIs(team.routes["message"].messages, messages)
        await add_peer(
            team,
            "lead",
            [Watch("evidence_published"), Watch("dm"), Watch("submission")],
        )
        await add_peer(team, "worker")
        await team.dispatch("worker", "message", {"to": "lead", "text": "hello"})
        await team.dispatch(
            "worker",
            "publish_evidence",
            {"quote": "proof", "url": "url", "claim": "test"},
        )
        await team.finish("worker", "lead", {"summary": "ok"})
        self.assertEqual(len(await messages.get("lead")), 1)
        result = await team.dispatch("lead", "evidence_library", {})
        self.assertEqual(result["evidence"][0]["author"], "worker")
        self.assertEqual(result["evidence"], storage.collection("evidence")["records"])
        self.assertEqual(
            await team.notifications("lead"),
            {"unread_by_sender": {"worker": 1}, "unread_submissions": 1},
        )

    async def test_fixed_roster_independent_watchers(self):
        storage = MemoryStore()
        watchers = [Watch("evidence_published")]
        agents = [Port(watchers) for _ in range(4)]
        watchers.clear()
        team = await fixed_mesh(agents, EvidenceLibrary(storage), store=storage)
        self.addAsyncCleanup(team.store.close)
        self.assertEqual(list(team.ports), [f"agent_{i}" for i in range(1, 5)])
        await team.watch("agent_2", Watch("evidence_published"), enabled=False)
        await team.publish("evidence_published", "agent_1", "e1")
        self.assertEqual((await team.wait("agent_3", 0))["resource_id"], "e1")
        self.assertNotIn(
            "wait", [s["function"]["name"] for s in team.schemas("agent_2")]
        )
        schemas = {
            s["function"]["name"]: s["function"] for s in team.schemas("agent_3")
        }
        self.assertNotIn("read_submissions", schemas)
        self.assertNotIn("watch", schemas)
        self.assertNotIn(
            "submission",
            schemas["wait"]["parameters"]["properties"]["events"]["items"]["enum"],
        )
        self.assertNotIn(
            "unread_submissions",
            await team.dispatch("agent_3", "check_notifications", {}),
        )

    async def test_dm_and_broadcast_have_separate_permissions(self):
        storage = MemoryStore()
        team = await fixed_mesh(
            [
                Port([Watch("dm", sender="agent_2")]),
                Port([Watch("messaging_all")]),
                Port(),
            ],
            plugins=[Messaging(storage)],
            store=storage,
        )
        self.addAsyncCleanup(team.store.close)
        await team.dispatch("agent_3", "message", {"to": "all", "text": "broadcast"})
        await team.dispatch("agent_3", "message", {"to": "agent_1", "text": "ignored"})
        self.assertEqual((await team.wait("agent_1", 0))["reason"], "timeout")
        self.assertEqual((await team.wait("agent_2", 0))["reason"], "inbox")
        self.assertEqual((await team.notifications("agent_1"))["unread_by_sender"], {})
        for args in [{"events": ["messaging_all"]}, {"sender": "agent_3"}]:
            self.assertIn("error", await team.dispatch("agent_1", "wait", args))
        await team.dispatch("agent_2", "message", {"to": "agent_1", "text": "direct"})
        self.assertEqual((await team.wait("agent_1", 0))["reason"], "inbox")
        self.assertEqual(
            (await team.notifications("agent_1"))["unread_by_sender"],
            {"agent_2": 1},
        )
        self.assertEqual(len(await team.store.drain("messages", "agent_1")), 3)

    async def test_tools_supply_wait_permissions(self):
        storage = MemoryStore()
        search = EvidenceLibrary(storage)
        messaging = Messaging(storage)
        commands = Commands(Mock())
        agents = [
            Port([*messaging.watchers(), search.watch_published()]),
            Port(
                [
                    messaging.watch_dm(sender="agent_1"),
                    commands.watch_finished(command_id="k"),
                ]
            ),
        ]
        team = await fixed_mesh(agents, search, commands, messaging, store=storage)
        self.addAsyncCleanup(team.store.close)
        self.assertIs(team.routes["message"], messaging)
        schemas = {
            f["function"]["name"]: f["function"] for f in team.schemas("agent_2")
        }
        self.assertEqual(
            schemas["wait"]["parameters"]["properties"]["events"]["items"]["enum"],
            ["command_finished", "dm"],
        )
        await team.publish("command_finished", "agent_1", "other")
        self.assertEqual(await team.wait("agent_2", 0), {"reason": "timeout"})
        await team.publish("command_finished", "agent_1", "k")
        self.assertEqual((await team.wait("agent_2", 0))["resource_id"], "k")
        await team.dispatch("agent_1", "message", {"to": "agent_2", "text": "hello"})
        self.assertEqual((await team.wait("agent_2", 0, ["dm"]))["reason"], "inbox")

    async def test_independent_search_tools(self):
        provider, pages = AsyncMock(), AsyncMock()
        provider.execute.return_value = {"data": {"results": []}}
        pages.execute.return_value = {"stdout": "quoted"}
        storage = MemoryStore()
        storage.collection("web_assets")["url"] = "quoted"
        evidence = EvidenceLibrary(storage)
        team = await fixed_mesh(
            [Port(), Port([evidence.watch_published()])],
            Search(provider),
            WebTerminal(pages),
            evidence,
            Submissions(storage),
            store=storage,
        )
        self.addAsyncCleanup(team.store.close)
        names = [s["function"]["name"] for s in team.schemas("agent_2")]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(
            set(team.routes) - {"message", "read_messages"},
            {"search", "webterminal", "evidence_library", "publish_evidence", "submit"},
        )
        await team.dispatch("agent_1", "search", {"query": "test"})
        await team.dispatch("agent_1", "webterminal", {"command": "browse url"})
        await team.dispatch(
            "agent_1",
            "publish_evidence",
            {"quote": "quoted", "url": "url", "claim": "test"},
        )
        await team.dispatch("agent_1", "submit", {"answer": "private"})
        provider.execute.assert_awaited_once_with(query="test", num_results=10)
        pages.execute.assert_awaited_once_with(
            asset_store=team.routes["webterminal"].assets, command="browse url"
        )
        self.assertEqual(
            storage.collection("evidence")["records"][0]["quote"], "quoted"
        )
        self.assertEqual(storage.collection("answers")["agent_1"], "private")
        self.assertEqual((await team.wait("agent_2", 0))["resource_id"], "evidence_1")
        self.assertEqual(await team.store.drain("submissions", "agent_2"), [])
        limited = await fixed_mesh([Port()], Search(provider))
        self.addAsyncCleanup(limited.store.close)
        self.assertIn("error", await limited.dispatch("agent_1", "submit", {}))
        self.assertNotIn("evidence_published", limited.events)

    async def test_forum_tags_filter_notifications_and_waits(self):
        storage = MemoryStore()
        messaging = Messaging(storage)
        self.assertNotIn(
            "tag", messaging.tools()[0]["function"]["parameters"]["properties"]
        )
        agents = [
            Port(),
            Port([messaging.watch_broadcast()]),
            Port([messaging.watch_broadcast(tag="general")]),
        ]
        team = await fixed_mesh(agents, messaging, store=storage)
        self.addAsyncCleanup(team.store.close)
        await team.dispatch("agent_1", "message", {"to": "all", "text": "news"})
        self.assertEqual(await team.wait("agent_2", 0), {"reason": "inbox"})
        self.assertEqual(await team.wait("agent_3", 0), {"reason": "timeout"})
        await team.dispatch(
            "agent_1", "message", {"to": "all", "tag": "general", "text": "topic"}
        )
        self.assertEqual(await team.wait("agent_3", 0), {"reason": "inbox"})
        for name in ("agent_2", "agent_3"):
            self.assertEqual(
                (await team.notifications(name))["unread_by_sender"],
                {"agent_1": 1},
            )
        self.assertIn(
            "error",
            await team.dispatch("agent_2", "wait", {"events": ["messaging_general"]}),
        )
        self.assertIn(
            "error",
            await team.dispatch(
                "agent_1",
                "message",
                {"to": "agent_3", "tag": "general", "text": "private"},
            ),
        )

    async def test_streaming_counts_and_completed_commands(self):
        terminal = Mock()
        terminal.client.start_command = AsyncMock(
            side_effect=[
                {"command_id": key, "started": True}
                for key in ("build", "test", "silent", "failed")
            ]
        )
        self.streams = {
            key: asyncio.Queue() for key in ("build", "test", "silent", "failed")
        }
        terminal.client.read_command = self.read_stream
        commands = Commands(terminal)
        team = Mesh(commands)
        self.addAsyncCleanup(team.store.close)
        self.addAsyncCleanup(commands.close)
        await add_peer(team, "owner", commands.watchers(owner="owner"))
        await add_peer(team, "observer", [commands.watch_output(command_id="test")])
        for key in self.streams:
            await team.dispatch("owner", "bash_start", {"command": key})
        await self.streams["build"].put({"stdout": "abc", "done": False})
        await team.wait("owner", 1, ["command_output"], "build")
        await team.dispatch("owner", "bash_read", {"command_id": "build"})
        await self.streams["build"].put({"stderr": "é!", "done": False})
        await self.streams["test"].put(
            {"stdout": "test", "done": True, "has_more": True}
        )
        await self.streams["test"].put({"stderr": "!", "done": True, "exit_code": 1})
        await self.streams["silent"].put({"done": True, "exit_code": 0})
        await self.streams["failed"].put({"stdout": "abc", "done": False})
        await self.streams["failed"].put({"error": "reader failed"})
        for key in ("test", "silent", "failed"):
            result = await team.wait("owner", 1, ["command_finished"], key)
            self.assertEqual(result["reason"], "command_finished")
        result = await team.dispatch(
            "owner",
            "wait",
            {
                "events": ["command_output"],
                "resource_id": "build",
                "timeout_seconds": 1,
            },
        )
        notices = result["notifications"]
        self.assertEqual(len(notices), 4)
        by_id = {item["command_id"]: item for item in notices}
        self.assertEqual(by_id["build"]["event"], "command_output")
        self.assertEqual(by_id["build"]["output_chars"], 5)
        self.assertEqual(by_id["test"]["event"], "command_finished")
        self.assertEqual(by_id["test"]["exit_code"], 1)
        self.assertEqual(by_id["test"]["output_chars"], 5)
        self.assertEqual(by_id["silent"]["output_chars"], 0)
        self.assertEqual(by_id["failed"]["output_chars"], 3)
        self.assertEqual(by_id["failed"]["error"], "reader failed")
        self.assertEqual(
            (await team.wait("owner", 0, resource_id="test"))["reason"],
            "command_finished",
        )
        self.assertEqual(
            (await team.wait("owner", 0, ["command_output"], "test"))["reason"],
            "command_output",
        )
        observer = await team.notifications("observer")
        self.assertEqual(observer["notifications"][0]["event"], "command_output")
        self.assertEqual(observer["notifications"][0]["output_chars"], 5)
        await team.dispatch("owner", "check_notifications", {})
        self.assertNotIn("notifications", await team.notifications("owner"))
        self.assertEqual(
            (await team.dispatch("owner", "bash_read", {"command_id": "test"}))[
                "stdout"
            ],
            "test",
        )

    async def read_stream(self, owner, key, wait_ms):
        return await self.streams[key].get()

    async def test_direct_output_and_watched_update_share_one_result(self):
        storage = MemoryStore()
        messaging = Messaging(storage)
        provider = AsyncMock()
        terminal = WebTerminal(provider)
        provider.execute.return_value = {"stdout": "source"}
        team = await fixed_mesh(
            [Port(messaging.watchers()), Port()],
            terminal,
            messaging,
            store=storage,
        )
        self.addAsyncCleanup(team.store.close)
        self.assertEqual(terminal.watchers(), ())
        await team.dispatch("agent_2", "message", {"to": "agent_1", "text": "found it"})
        reply = await team.dispatch("agent_1", "webterminal", {"command": "example"})
        self.assertEqual(
            reply, {"stdout": "source", "unread_by_sender": {"agent_2": 1}}
        )
        provider.execute.return_value = {"unread_by_sender": "source field"}
        reply = await team.dispatch("agent_1", "webterminal", {"command": "example"})
        self.assertEqual(reply["result"], provider.execute.return_value)
        self.assertEqual(reply["unread_by_sender"], {"agent_2": 1})
        self.assertEqual(
            (await team.dispatch("agent_1", "read_messages", {}))["unread_by_sender"],
            {},
        )
