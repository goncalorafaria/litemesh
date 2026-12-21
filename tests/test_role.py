from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from tmax_async_spawn.direct_runner import DirectTurns

from litemesh import MemoryStore, MeshEpisode, Messaging, Role
from litemesh.runner import Runner


class RoleTests(IsolatedAsyncioTestCase):
    async def test_roles_share_tools_but_isolate_prompts_and_watchers(self):
        store = MemoryStore()
        messages = Messaging(store)
        mesh = MeshEpisode(plugins=[messages], store=store)
        self.addAsyncCleanup(mesh.close)
        worker = Role(
            starting_messages=[
                {"role": "system", "content": "You are {name}. Report to {parent_id}."},
                {"role": "user", "content": "Task: {question}"},
            ],
            tools=[messages],
            watchers=[messages.watch_dm()],
        )
        lead = await mesh.add_agent(
            Role(
                starting_messages=[{"role": "user", "content": "coordinate"}],
                tools=[messages],
            ).create("lead")
        )
        a = await mesh.add_agent(worker.create("a", parent=lead, question="{name}"))
        b = await mesh.add_agent(worker.create("b", parent=lead, question="check"))
        self.assertEqual(a.messages[0]["content"], "You are a. Report to lead.")
        self.assertEqual(a.messages[1]["content"], "Task: {name}")
        self.assertEqual(b.messages[1]["content"], "Task: check")
        self.assertIs(a.port.routes["message"], b.port.routes["message"])
        self.assertIsNot(a.port.wait, b.port.wait)
        await mesh.watch("a", messages.watch_dm(), enabled=False)
        self.assertEqual(len(b.port.watchers), 1)
        self.assertNotIn("wait", lead.port.routes)

    async def test_direct_chat_keeps_partial_history_and_raw_instructions(self):
        template = [
            {"role": "system", "content": "You are {name}."},
            {"role": "user", "content": "What is {example}?"},
            {"role": "assistant", "content": "Example answer."},
            {"role": "user", "content": "{task}"},
        ]
        role = Role(starting_messages=template)
        mesh = MeshEpisode()
        agent = await mesh.add_agent(
            role.create("alice", task="Now solve {name}", example="one")
        )
        other = role.create("bob", task="another", example="two")
        other.messages[1]["content"] = "changed"
        model = AsyncMock()
        model.complete.return_value = {
            "output_tokens": 1,
            "message": {"role": "assistant", "content": "result"},
        }
        async with mesh:
            await Runner(mesh, DirectTurns(model)).run([agent])
        self.assertEqual(
            [m["content"] for m in agent.messages],
            [
                "You are alice.",
                "What is one?",
                "Example answer.",
                "Now solve {name}",
                "result",
            ],
        )
        self.assertEqual(template[1]["content"], "What is {example}?")
        self.assertEqual(len(other.messages), 4)
        self.assertEqual(len(agent.starting_messages), 4)
        self.assertEqual(other.starting_messages[1]["content"], "What is two?")
