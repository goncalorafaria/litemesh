"""Only tool code generates content. Watches select which tool receives an event."""

import asyncio
from unittest import IsolatedAsyncioTestCase

from litemesh import MemoryStore, MeshEpisode, Messaging, Plugin, Port, Watch
from litemesh.libraries import EvidenceLibrary


class Stage(Plugin):
    """Record a reaction and optionally publish a new event."""

    def __init__(self, label, log, output=None):
        self.label = label
        self.log = log
        self.output = output

    def watchers(self):
        return (Watch(self.output),) if self.output else ()

    async def on_event(self, team, event):
        self.log.append((self.label, event))
        if self.output:
            await team.publish(self.output, self.label, event["resource_id"])


class DispatcherTests(IsolatedAsyncioTestCase):
    async def test_three_rounds_one_tool_reply(self):
        storage = MemoryStore()
        storage.collection("web_assets")["url"] = "private source text"
        evidence = EvidenceLibrary(storage)
        log = []
        index = Stage("index", log, "indexed")
        audit = Stage("audit", log)
        verify = Stage("verify", log, "checked")
        complete = Stage("complete", log)
        team = await MeshEpisode.fixed(
            [
                Port([Watch("checked")]),
                Port([Watch("checked")]),
                Port(),
                Port(),
            ],
            evidence,
            index,
            audit,
            verify,
            complete,
            store=storage,
        )
        self.addAsyncCleanup(team.store.close)
        team.dispatcher.link(evidence.watch_published(), index)
        team.dispatcher.link(evidence.watch_published(sender="agent_1"), index)
        team.dispatcher.link(evidence.watch_published(), audit)
        team.dispatcher.link(Watch("indexed"), verify)
        team.dispatcher.link(Watch("checked"), complete)
        self.assertEqual(log, [])
        self.assertEqual(await team.notifications("agent_1"), {})
        waiting = asyncio.create_task(team.wait("agent_2", 1))
        await asyncio.sleep(0)
        reply = await team.dispatch(
            "agent_1",
            "publish_evidence",
            {"quote": "private source text", "url": "url", "claim": "verified"},
        )
        self.assertEqual(
            [label for label, _ in log], ["index", "audit", "verify", "complete"]
        )
        self.assertEqual(
            reply,
            {
                "success": True,
                "id": "evidence_1",
                "notifications": [
                    {"event": "checked", "from": "verify", "resource_id": "evidence_1"}
                ],
            },
        )
        self.assertEqual(
            await waiting, {"reason": "checked", "resource_id": "evidence_1"}
        )
        self.assertEqual(await team.notifications("agent_3"), {})
        self.assertEqual(
            await team.dispatch("agent_1", "check_notifications", {}),
            {"notifications": reply["notifications"]},
        )
        self.assertEqual(await team.notifications("agent_1"), {})
        self.assertEqual(len(log), 4)

    async def test_queued_push_hides_private_payload(self):
        storage = MemoryStore()
        messaging = Messaging(storage)
        log = []
        audit = Stage("audit", log)
        team = await MeshEpisode.fixed(
            [Port(), Port()], audit, messaging, store=storage
        )
        self.addAsyncCleanup(team.store.close)
        team.dispatcher.link(messaging.watch_dm(sender="agent_1"), audit)
        await team.dispatch("agent_2", "message", {"to": "agent_1", "text": "ignored"})
        await team.dispatch("agent_1", "message", {"to": "agent_2", "text": "private"})
        self.assertEqual(log, [("audit", {"event": "dm", "from": "agent_1"})])

    async def test_background_push_and_cycle_recovery(self):
        log = []
        stage = Stage("repeat", log, "tick")
        team = await MeshEpisode.fixed([Port(), Port()], stage)
        self.addAsyncCleanup(team.store.close)
        team.dispatcher.link(Watch("tick", resource_id="loop"), stage)
        with self.assertRaisesRegex(RuntimeError, "feedback loops"):
            await team.publish("tick", "source", "loop")
        await team.publish("tick", "source", "done")
        self.assertEqual(len(log), 128)

    async def test_passive_plugin_inherits_no_op(self):
        source = Stage("producer", [], "changed")
        passive = Plugin()
        passive.subscriptions = source.watchers()
        log = []
        receiver = Stage("receiver", log)
        receiver.subscriptions = source.watchers()
        team = await MeshEpisode.fixed(
            [Port(source.watchers()), Port()], source, passive, receiver
        )
        self.addAsyncCleanup(team.store.close)
        self.assertIn(passive, team.plugins)
        self.assertNotIn(passive, team.tools)
        self.assertNotIn("message", team.routes)
        self.assertEqual(passive.watchers(), ())
        self.assertEqual(log, [])
        await team.publish("changed", "source", "item")
        self.assertEqual(len(log), 1)
        self.assertEqual(
            (await team.notifications("agent_1"))["notifications"], [log[0][1]]
        )
        self.assertEqual(await team.notifications("agent_2"), {})
