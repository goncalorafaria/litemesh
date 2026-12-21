import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from aiohttp import web
from tmax_async_spawn import load_environment


def task(image):
    return SimpleNamespace(
        data=SimpleNamespace(row={"container_image": image, "question": image})
    )


class PoolTest(unittest.IsolatedAsyncioTestCase):
    async def handshake(self, request):
        body = await request.json()
        key = body["client_id"]
        self.images[key] = body["image"]
        return web.json_response(
            dict(
                instance_id="worker",
                container_id=key,
                affinity_id=key,
                image=body["image"],
            )
        )

    async def launch(self, request):
        body = await request.json()
        key = uuid4().hex
        self.commands[key] = body["affinity_id"]
        return web.json_response({"command_id": key})

    async def output(self, request):
        key = request.query["affinity_id"]
        self.assertEqual(self.commands[request.query["command_id"]], key)
        chunks = (
            []
            if request.query["cursor"] == "1"
            else [{"stream": "stdout", "data": key}]
        )
        return web.json_response(
            dict(
                next_cursor=1,
                chunks=chunks,
                done=True,
                running=False,
                has_more=False,
                success=True,
                exit_code=0,
            )
        )

    async def close_container(self, request):
        self.closed.add((await request.json())["affinity_id"])
        return web.json_response({"success": True})

    async def test_shared_pool_isolates_sessions_and_closes_both(self):
        self.images, self.commands, self.closed = {}, {}, set()
        app = web.Application()
        app.router.add_post("/affinity/handshake", self.handshake)
        app.router.add_post("/affinity/podman/start", self.launch)
        app.router.add_get("/affinity/podman/output", self.output)
        app.router.add_post("/affinity/close", self.close_container)
        server = web.AppRunner(app)
        await server.setup()
        self.addAsyncCleanup(server.cleanup)
        await web.TCPSite(server, "127.0.0.1", 0).start()
        env = load_environment(
            "unused.jsonl", f"http://127.0.0.1:{server.addresses[0][1]}"
        )
        fleet = env.podman
        pool = fleet.client
        self.assertFalse(pool.is_open)
        async with env.serving():
            self.assertIs(pool, fleet.client)
            # A retired transport is reopened by the next session handshake.
            await pool.aclose()
            with patch(
                "tmax_async_spawn.task_workspace.private_bundle", return_value=""
            ):
                async with env.mesh.launch(task("a")) as first:
                    a = first.terminal
                    async with env.mesh.launch(task("b")) as second:
                        b = second.terminal
                        self.assertIs(env.mesh.clients, fleet)
                        self.assertIsNot(first.commands.store, second.commands.store)
                        self.assertIsNot(first.store, second.store)
                        self.assertIsNot(
                            first.agents["agent_1"], second.agents["agent_1"]
                        )
                        self.assertEqual(
                            first.agents["agent_1"].messages[-1]["content"], "a"
                        )
                        self.assertEqual(
                            second.agents["agent_1"].messages[-1]["content"], "b"
                        )
                        results = await asyncio.gather(
                            a.bash("pwd", 1), b.bash("pwd", 1)
                        )
                        self.assertEqual(
                            [r["stdout"] for r in results],
                            [a.client.container_id, b.client.container_id],
                        )
                    self.assertEqual(self.closed, {b.client.container_id})
                    self.assertTrue(pool.is_open)
                    self.assertEqual(
                        (await a.bash("pwd", 1))["stdout"], a.client.container_id
                    )
            self.assertEqual(self.closed, set(self.images))
            self.assertEqual(set(self.images.values()), {"a", "b"})
        self.assertFalse(pool.is_open)
