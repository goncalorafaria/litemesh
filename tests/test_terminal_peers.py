import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agent_search.environment import SearchEnvConfig
from agent_search.mesh import SearchMesh
from agent_terminal.environment import TerminalEnvConfig
from agent_terminal.mesh import TerminalMesh

from litemesh import MemoryStore


class PeerTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        config = SimpleNamespace(
            tools={},
            terminal_mode="bash",
            output_tokenizer=None,
            max_turns_per_agent=None,
            max_tool_calls=None,
            max_output_tokens_per_agent=1024,
        )
        self.team = TerminalMesh(AsyncMock(), config)
        self.addAsyncCleanup(self.team.store.close)
        for name in ("alice", "bob", "carol", "dan"):
            await self.team.add_agent(
                self.team.peer.create(name, question="test", peers="others")
            )

    async def test_peer_messages_and_submission_release_filtered_wait(self):
        team = self.team
        self.assertIn("bash", team.routes)
        self.assertNotIn("bash_start", team.routes)
        self.assertIn("error", await team.dispatch("alice", "spawn", {}))
        await team.dispatch("bob", "message", {"to": "alice", "text": "testing"})
        self.assertEqual((await team.wait("alice", 1, ["dm"]))["reason"], "inbox")
        waiting = asyncio.create_task(team.wait("dan", 300, ["dm"], sender="bob"))
        await asyncio.sleep(0)
        self.assertIn("error", await team.dispatch("alice", "submit", {"summary": " "}))
        self.assertFalse(waiting.done())
        await team.dispatch("carol", "submit", {"summary": "tested"})
        self.assertEqual((await asyncio.wait_for(waiting, 1))["reason"], "closed")
        self.assertEqual(team.submitted_by, "carol")
        self.assertIn("error", await team.dispatch("bob", "bash", {"command": "pwd"}))
        team.terminal.bash.assert_not_awaited()

    async def test_same_seed_matches_search_aliases_and_peer_order(self):
        task = SimpleNamespace(
            data=SimpleNamespace(
                row={
                    "question": "task",
                    "evaluation_seed": 42,
                    "search_gateway_url": "http://unused",
                }
            )
        )
        terminal = TerminalMesh(
            AsyncMock(), TerminalEnvConfig(podman_registry="http://unused")
        )
        search = SearchMesh(
            SearchEnvConfig(taskset={"id": "agent_search", "dataset": "/unused"}),
            MemoryStore(),
            row=task.data.row,
        )
        self.addAsyncCleanup(terminal.close)
        self.addAsyncCleanup(search.close)
        peers = await terminal.create_agents(task)
        await search.create_agents()
        self.assertEqual(terminal.aliases, search.aliases)
        self.assertEqual(terminal.partner_orders, search.partner_orders)
        self.assertNotIn("agent_1", terminal.agents)
        for peer in peers:
            self.assertIn(
                ", ".join(search.partner_orders[peer.id]), peer.messages[0]["content"]
            )
            self.assertIn(peer.id, terminal.ports)
