from unittest import IsolatedAsyncioTestCase

from roster import add_peer

from litemesh import EventRecorder, MemoryStore, Mesh, Messaging


class RecorderTests(IsolatedAsyncioTestCase):
    def test_snapshots_preserve_history(self):
        recorder = EventRecorder()
        progress = {"calls": [1]}
        recorder.record("progress", data=progress)
        progress["calls"].append(2)
        history = recorder.snapshot()
        self.assertEqual(history[0]["data"]["calls"], [1])
        history[0]["data"]["calls"].clear()
        self.assertEqual(recorder.snapshot()[0]["data"]["calls"], [1])
        self.assertEqual(Mesh().recorder.snapshot(), [])

    async def test_recording_does_not_notify_or_copy_private_payload(self):
        recorder = EventRecorder()
        storage = MemoryStore()
        mesh = Mesh(plugins=[Messaging(storage)], store=storage, recorder=recorder)
        self.addAsyncCleanup(mesh.close)
        await add_peer(mesh, "owner")
        await add_peer(mesh, "peer")
        recorder.record("debug", agent="owner")
        self.assertEqual(await mesh.wait("peer", 0), {"reason": "timeout"})
        await mesh.dispatch("owner", "message", {"to": "peer", "text": "private body"})
        events = recorder.snapshot()
        self.assertEqual(
            [e["event"] for e in events],
            ["debug", "tool_started", "push", "tool_finished"],
        )
        self.assertEqual(events[2]["metadata"]["event"], "dm")
        self.assertEqual(events[2]["recipients"], ["peer"])
        self.assertNotIn("private body", str(events))
        self.assertEqual((await mesh.wait("peer", 0))["reason"], "inbox")
