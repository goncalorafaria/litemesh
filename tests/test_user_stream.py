import asyncio
from unittest import IsolatedAsyncioTestCase

from roster import add_peer, fixed_mesh

from litemesh import MemoryStore, Mesh, Messaging, Port
from litemesh.io import UserStream


class UserStreamTests(IsolatedAsyncioTestCase):
    async def test_external_input_can_wake_a_lone_agent(self):
        stream = UserStream()
        team = await fixed_mesh([Port(stream.watchers(), name="lead")], stream)
        self.addAsyncCleanup(team.close)
        waiting = asyncio.create_task(team.wait("lead", 1, ["user_message"]))
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        await stream.send(team, "first", to="lead")
        self.assertEqual(await waiting, {"reason": "inbox"})
        await stream.send(team, "second", to="all")
        status = await team.dispatch("lead", "check_notifications", {})
        self.assertEqual(status, {"unread_user_messages": 2})
        reply = await team.dispatch("lead", "read_user_messages", {})
        self.assertEqual([m["text"] for m in reply["messages"]], ["first", "second"])
        self.assertEqual(reply["unread_user_messages"], 0)
        self.assertEqual(await team.wait("lead", 0.01), {"reason": "timeout"})

    async def test_private_delivery_and_broadcast(self):
        stream = UserStream()
        team = await fixed_mesh(
            [Port(stream.watchers(), name=n) for n in ("a", "b")],
            stream,
            Messaging(MemoryStore()),
        )
        self.addAsyncCleanup(team.close)
        await stream.send(team, "private", to="a")
        await stream.send(team, "broadcast", to="all")
        self.assertEqual((await team.notifications("a"))["unread_user_messages"], 2)
        self.assertEqual(
            (await team.dispatch("a", "read_messages", {}))["messages"], []
        )
        reply = await team.dispatch("b", "read_user_messages", {})
        self.assertEqual([m["text"] for m in reply["messages"]], ["broadcast"])
        self.assertIn("error", await team.dispatch("b", "send_user_message", {}))
        await team.finish("a")
        with self.assertRaises(ValueError):
            await stream.send(team, "late", to="a")

    async def test_peer_only_wait_keeps_deadlock_detection(self):
        stream = UserStream()
        messaging = Messaging(MemoryStore())
        team = Mesh(plugins=[stream, messaging])
        self.addAsyncCleanup(team.close)
        await add_peer(team, "a", [stream.watch_message(), messaging.watch_dm()])
        self.assertEqual((await team.wait("a", 1, ["dm"]))["reason"], "all_waiting")
