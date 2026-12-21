"""A leader assigns work to a parked chat worker; unassigned peers stay idle."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import verifiers.v1 as vf
from helpers import Agent, Context
from test_terminal import ready

from tmax_subagent_async.environment import TMaxData, TMaxEnv, TMaxEnvConfig, TMaxTask
from tmax_subagent_async.messaging import InMemoryMessaging


class PlannerWaitTests(unittest.IsolatedAsyncioTestCase):
    async def test_assignment_wakes_only_worker_and_submit_wakes_idle_team(self):
        e = ready()
        parked = set()
        all_parked = asyncio.Event()
        assigned = set()
        executed = []

        class Board(InMemoryMessaging):
            def __init__(self):
                super().__init__([f"agent_{i}" for i in range(1, 5)])

            async def send(self, sender, to, text):
                await super().send(sender, to, text)
                if sender == "agent_1":
                    assigned.add(to)

        async def begin(names):
            self.assertEqual(names, ["agent_1", "agent_2", "agent_3", "agent_4"])
            e.names = list(names)
            e.calls = dict.fromkeys(names, 0)
            e.milestones = {n: [] for n in names}

        e.begin = begin
        original = e.client.execute

        async def execute(**kwargs):
            if kwargs["command"] == "printf delegated":
                self.assertIn("agent_2", assigned)
                executed.append("agent_2")
            return await original(**kwargs)

        e.client.execute = execute

        async def reply(agent, prompt):
            name = agent.trace.agent.name
            step = len(agent.calls)
            if name == "agent_1":
                if step == 1:
                    await all_parked.wait()
                    await asyncio.sleep(0.01)
                    kind, args = (
                        "message",
                        {
                            "to": "agent_2",
                            "text": "T1: run printf delegated, report to me, then wait.",
                        },
                    )
                elif step == 2:
                    kind, args = ("wait", {})
                elif step == 3:
                    kind, args = ("read_messages", {})
                else:
                    self.assertEqual(executed, ["agent_2"])
                    kind, args = (
                        "submit",
                        {
                            "summary": "Delegated work checked; idle workers have no tasks."
                        },
                    )
            elif step == 1:
                kind, args = ("read_messages", {})
            elif step == 2:
                parked.add(name)
                if len(parked) == 3:
                    all_parked.set()
                kind, args = ("wait", {})
            else:
                self.assertEqual(
                    name, "agent_2", "Unassigned worker resumed without an assignment"
                )
                if step == 3:
                    kind, args = ("read_messages", {})
                elif step == 4:
                    kind, args = ("bash", {"command": "printf delegated"})
                elif step == 5:
                    kind, args = (
                        "message",
                        {
                            "to": "agent_1",
                            "text": "T1 completed; command succeeded. No writers remain.",
                        },
                    )
                else:
                    kind, args = ("wait", {})
            return vf.Segment(
                messages=[
                    vf.AssistantMessage(
                        tool_calls=[
                            vf.ToolCall(
                                id=f"{name}-{step}",
                                name=kind,
                                arguments=json.dumps(args),
                            )
                        ]
                    )
                ]
            )

        agents = SimpleNamespace(
            **{
                f"agent_{i}": Agent(f"agent_{i}", vf.Sampling(max_tokens=256), reply)
                for i in range(1, 5)
            }
        )
        for a in vars(agents).values():
            a.ctx = Context(a.ctx.sampling, SimpleNamespace())
            a.trace.num_input_tokens = 0
        row = {
            "id": "planner-wait",
            "question": "Delegation test",
            "organization_hint": {
                "prompt": "agent_1 leads; workers wait for assignments."
            },
        }
        e.row = row
        env = TMaxEnv(
            TMaxEnvConfig(
                taskset={"id": "tmax_subagent_async", "dataset": "/unused"},
                max_agents=4,
                max_concurrent_agents=4,
                max_output_tokens_per_agent=32,
            )
        )
        with (
            patch(
                "tmax_subagent_async.environments.terminal.TerminalEpisode",
                return_value=e,
            ),
            patch(
                "tmax_subagent_async.environment.InMemoryMessaging",
                return_value=Board(),
            ),
        ):
            await asyncio.wait_for(
                env.run(TMaxTask(TMaxData(idx=0, name="test", row=row)), agents), 10
            )
        self.assertTrue(e.graded and e.session.closed)
        self.assertEqual(e.submitted_by, "agent_1")
        self.assertEqual(
            e.calls, {"agent_1": 0, "agent_2": 1, "agent_3": 0, "agent_4": 0}
        )
        for agent in vars(agents).values():
            self.assertEqual(
                sum(
                    message.role == "user"
                    for messages, _ in agent.calls
                    for message in messages
                ),
                1,
            )
            for messages, _ in agent.calls:
                self.assertFalse(
                    any(
                        (
                            getattr(m, "role", None) == "tool"
                            and getattr(m, "name", None) == "environment_event"
                            for m in messages
                        )
                    )
                )


if __name__ == "__main__":
    unittest.main()
