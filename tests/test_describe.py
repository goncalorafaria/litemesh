from unittest import IsolatedAsyncioTestCase

from tmax_async_spawn.direct_runner import RunnerConfig
from tmax_async_spawn.mesh import TerminalSpawnEpisode

from litemesh import (
    Agent,
    Budget,
    MemoryStore,
    MeshEpisode,
    Messaging,
    Notifications,
    Port,
    Wait,
)


class MeshDescriptionTests(IsolatedAsyncioTestCase):
    async def test_describe_does_not_run_tools_or_expose_prompts(self):
        storage = MemoryStore()
        messaging = Messaging(storage)
        mesh = MeshEpisode(
            plugins=[messaging],
            store=storage,
            budgets={
                "tokens": Budget(
                    2048, resource="output_tokens", scope="agent", warn_at=50
                )
            },
        )
        self.addAsyncCleanup(mesh.close)
        self.assertIn("Agents (0)", mesh.describe())
        await mesh.add_agent(
            Agent(
                "observer",
                starting_messages=[
                    {"role": "system", "content": "secret"},
                    {"role": "user", "content": "private"},
                ],
                port=Port(
                    tools=[
                        Wait([messaging.watch_dm(sender="lead")]),
                        Notifications([messaging.watch_broadcast()]),
                    ]
                ),
            )
        )
        description = mesh.describe()
        self.assertIn("Tools · wait, check_notifications", description)
        self.assertIn("Wait · dm(from=lead)", description)
        self.assertIn("Notifications · messaging_all", description)
        self.assertIn("2,048 output_tokens / agent · warn at 50", description)
        self.assertNotIn("private", description)
        self.assertNotIn("secret", description)
        self.assertEqual(mesh.recorder.snapshot(), [])

    async def test_description_reflects_new_children_and_depth_permissions(self):
        mesh = TerminalSpawnEpisode(
            None,
            RunnerConfig("test", terminal_mode="bash", spawn_mode="sync", max_depth=1),
        )
        self.addAsyncCleanup(mesh.close)
        root = await mesh.create_leader("test")
        self.assertIn("Agents (1)", mesh.describe())
        child = await mesh.spawning.create(mesh, "task", root)
        child.submit("finished")
        description = mesh.describe()
        self.assertIn("Agents (2)", description)
        self.assertIn("agent_2 · submitted · parent=agent_1", description)
        self.assertIn("Tools · spawn, bash, submit", description)
        self.assertIn("Tools · bash, submit", description)
        self.assertNotIn("check_notifications", description)
