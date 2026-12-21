"""A plain plugin mesh needs no domain-specific runner."""

import asyncio
import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

import verifiers.v1 as vf
from helpers import Agent as Policy
from tmax_async_spawn.direct_runner import DirectSpawnRunner, DirectTurns, RunnerConfig
from tmax_async_spawn.mesh import TerminalSpawnEpisode

from litemesh import MeshEpisode, Plugin, Port
from litemesh.runner import Agent, Runner
from litemesh.verifiers import VerifiersTurns


class Probe(Plugin):
    closed = False

    async def close(self):
        self.closed = True


async def check_inbox(policy, prompt):
    return vf.Segment(
        messages=[
            vf.AssistantMessage(
                tool_calls=[
                    vf.ToolCall(
                        id=str(len(policy.calls)),
                        name="check_notifications",
                        arguments="{}",
                    )
                ]
            )
        ]
    )


async def plain_text(policy, prompt):
    return vf.Segment(messages=[vf.AssistantMessage(content="All done.")])


async def prose_or_check(policy, prompt):
    if policy.trace.id == "agent_1":
        return await plain_text(policy, prompt)
    return await check_inbox(policy, prompt)


async def fail_turn(policy, prompt):
    raise RuntimeError("model failed")


class RunnerTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.probe = Probe()
        self.team = MeshEpisode(plugins=[self.probe])
        self.config = SimpleNamespace(
            max_agents=2,
            max_output_tokens_per_agent=3,
            max_tool_calls=1,
            max_turns_per_agent=None,
            inference_backend="openai",
        )
        self.task = SimpleNamespace(data=SimpleNamespace(idx=0))
        self.members = [
            Agent(
                name,
                slot=f"agent_{i}",
                port=Port(),
                starting_messages=[
                    {"role": "system", "content": name},
                    {"role": "user", "content": "check"},
                ],
            )
            for i, name in enumerate(("a", "b"), 1)
        ]

        for agent in self.members:
            await self.team.add_agent(agent)

    def runner(self, reply):
        self.policies = SimpleNamespace(
            **{
                m.slot: Policy(m.slot, vf.Sampling(max_tokens=20), reply)
                for m in self.members
            }
        )
        self.team.budgets.configure(self.config)
        return Runner(
            self.team,
            VerifiersTurns(self.task, self.policies, self.config),
        )

    def test_missing_limits_are_configuration_errors(self):
        for field in ("max_turns_per_agent", "max_tool_calls"):
            with self.subTest(field=field):
                config = vars(self.config).copy()
                del config[field]
                with self.assertRaisesRegex(TypeError, field):
                    self.team.budgets.configure(SimpleNamespace(**config))

    async def test_fixed_roster_rejects_missing_peer(self):
        runner = self.runner(check_inbox)
        with self.assertRaisesRegex(ValueError, "each registered agent"):
            async with self.team:
                await runner.run(self.members[:1])
        self.assertTrue(self.probe.closed)

    async def test_independent_budgets_and_call_ids(self):
        async with self.team:
            reports = await self.runner(check_inbox).run(self.members)
            self.assertFalse(self.probe.closed)
        self.assertEqual([r["status"] for r in reports], ["budget_exhausted"] * 2)
        for policy in vars(self.policies).values():
            self.assertEqual([limit for _, limit in policy.calls], [3, 2, 1])
            self.assertEqual(
                [prompt[0].role for prompt, _ in policy.calls], ["user", "tool", "tool"]
            )
            last = policy.calls[-1][0][0]
            self.assertEqual(last.tool_call_id, "2")
            self.assertIn("exhausted", json.loads(last.content)["error"])
        self.assertTrue(self.probe.closed)

    async def test_plain_text_only_finishes_that_peer(self):
        runner = self.runner(prose_or_check)
        async with self.team:
            first, other = await runner.run(self.members)
        self.assertEqual(first["status"], "missing_submit")
        self.assertFalse(first["submitted"])
        self.assertEqual(len(self.policies.agent_1.calls), 1)
        self.assertEqual(other["status"], "budget_exhausted")
        self.assertEqual(len(self.policies.agent_2.calls), 3)

    async def test_no_token_budget_preserves_model_sampling(self):
        policies = SimpleNamespace(
            **{
                agent.slot: Policy(agent.slot, vf.Sampling(max_tokens=20), plain_text)
                for agent in self.members
            }
        )
        model = VerifiersTurns(self.task, policies, self.config)
        async with self.team:
            reports = await Runner(self.team, model).run(self.members)
        self.assertEqual(reports[0]["status"], "missing_submit")
        self.assertEqual(policies.agent_1.calls[0][1], 20)

    async def test_failure_closes_plugins_and_store(self):
        with self.assertRaises(ExceptionGroup):
            async with self.team:
                await asyncio.wait_for(self.runner(fail_turn).run(self.members), 2)
        self.assertTrue(self.probe.closed)
        self.assertFalse(await self.team.store.active_members())


class BusyWorkerModel:
    def __init__(self):
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()

    async def complete(self, messages, tools, remaining):
        if "Your parent is" in messages[0]["content"]:
            self.started.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.stopped.set()
        if messages[-1]["role"] == "tool":
            await self.started.wait()
            tool, args = "check_notifications", {}
        else:
            tool, args = "spawn", {"instructions": "keep working"}
        call = {"id": tool, "function": {"name": tool, "arguments": json.dumps(args)}}
        return {
            "output_tokens": 1,
            "message": {"role": "assistant", "tool_calls": [call]},
        }


class HybridModel:
    """One initial peer ends immediately. The other delegates and reads the report."""

    async def complete(self, messages, tools, remaining):
        instruction = messages[1]["content"]
        if instruction != "delegate":
            return {
                "message": {"role": "assistant", "content": "done"},
                "output_tokens": 1,
            }
        actions = [
            ("spawn", {"instructions": "child"}),
            ("wait", {"events": ["submission"], "timeout_seconds": 1}),
            ("read_submissions", {}),
            ("submit", {"summary": "handled"}),
        ]
        index = sum(m["role"] == "tool" for m in messages)
        tool, args = actions[index]
        call = {
            "id": str(index),
            "function": {"name": tool, "arguments": json.dumps(args)},
        }
        return {
            "message": {"role": "assistant", "tool_calls": [call]},
            "output_tokens": 1,
        }


class DynamicAgentTests(IsolatedAsyncioTestCase):
    async def test_multiple_roots_and_child_without_submission(self):
        terminal = AsyncMock()
        mesh = TerminalSpawnEpisode(
            terminal, RunnerConfig("test", terminal_mode="bash")
        )
        first = await mesh.create_leader("delegate")
        second = await mesh.create_leader("just prose")
        runner = Runner(mesh, DirectTurns(HybridModel()))
        async with mesh:
            reports = await asyncio.wait_for(runner.run([first, second]), 3)
        self.assertEqual(
            [r["status"] for r in reports], ["submitted", "missing_submit"]
        )
        replies = [
            json.loads(m["content"]) for m in first.messages if m["role"] == "tool"
        ]
        child = replies[2]["submissions"][0]
        self.assertEqual(child["status"], "missing_submit")
        self.assertFalse(child["submitted"])
        self.assertEqual(child["agent_id"], "agent_3")
        terminal.submit.assert_awaited_once_with("handled")
        self.assertIsNone(mesh.schedule)

    async def test_leader_prose_does_not_grade(self):
        terminal = AsyncMock()
        runner = DirectSpawnRunner(RunnerConfig("test"), HybridModel(), terminal)
        report = await runner.run("just prose")
        self.assertEqual(report["status"], "missing_submit")
        self.assertFalse(report["submitted"])
        terminal.submit.assert_not_awaited()

    async def test_leader_budget_stops_live_worker(self):
        model = BusyWorkerModel()
        config = RunnerConfig("test", max_turns_per_agent=2, terminal_mode="bash")
        runner = DirectSpawnRunner(config, model, terminal=None)
        report = await asyncio.wait_for(runner.run("task"), 2)
        self.assertEqual(report["status"], "budget_exhausted")
        self.assertTrue(model.stopped.is_set())
        events = runner.snapshot()["events"]
        finishes = [e for e in events if e["event"] == "agent_finished"]
        self.assertEqual(
            [e["status"] for e in finishes], ["budget_exhausted", "cancelled"]
        )
        for kind in ("model", "tool"):
            starts = [e for e in events if e["event"] == f"{kind}_started"]
            ends = [e for e in events if e["event"] == f"{kind}_finished"]
            self.assertTrue(starts)
            self.assertEqual(len(starts), len(ends))
        self.assertEqual(runner.agents[1].status, "cancelled")
        self.assertFalse(await runner.mesh.store.active_members())
