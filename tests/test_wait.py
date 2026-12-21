"""Wait termination and the message-arrives-before-parking race."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import verifiers.v1 as vf
from helpers import Agent, Context
from test_terminal import ready

from tmax_subagent_async.environment import TMaxData, TMaxEnv, TMaxEnvConfig, TMaxTask
from tmax_subagent_async.messaging import MessagingTools


def test_wait_has_no_timeout_target_or_budget():
    tools = MessagingTools(None, []).tools()
    wait = next(t["function"] for t in tools if t["function"]["name"] == "wait")
    assert wait["parameters"] == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }


@pytest.mark.parametrize("delivery_race", [False, True])
def test_team_waits_finish_and_early_delivery_is_not_lost(delivery_race):
    async def run():
        episode = ready()
        checking = asyncio.Event()
        delivered = asyncio.Event()

        class Board:
            session_id = "wait-test"

            async def unread_counts(self, name):
                # Worker has already started its wait inbox check. Return the
                # empty snapshot only after the leader's message was delivered.
                if (
                    delivery_race
                    and name == "agent_2"
                    and len(agents.agent_2.calls) == 1
                ):
                    checking.set()
                    await delivered.wait()
                return {}

            async def send(self, sender, to, text):
                delivered.set()

            async def close(self):
                pass

        async def reply(agent, prompt):
            name = agent.trace.agent.name
            step = len(agent.calls)
            kind, args = "wait", {}
            if delivery_race and name == "agent_1" and step == 1:
                await checking.wait()
                kind, args = "message", {"to": "agent_2", "text": "Submit now"}
            elif delivery_race and name == "agent_2" and step == 2:
                kind, args = "submit", {"summary": "Received assignment"}
            else:
                assert step == (2 if delivery_race and name == "agent_1" else 1)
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
        for agent in vars(agents).values():
            agent.ctx = Context(agent.ctx.sampling, SimpleNamespace())
            agent.trace.num_input_tokens = 0
        row = {
            "id": "wait",
            "question": "Test wait",
        }
        episode.row = row

        async def begin(names):
            episode.names = list(names)
            episode.calls = dict.fromkeys(names, 0)
            episode.milestones = {name: [] for name in names}

        episode.begin = begin
        env = TMaxEnv(
            TMaxEnvConfig(
                taskset={"id": "tmax_subagent_async", "dataset": "/unused"},
                max_concurrent_agents=4,
                max_output_tokens_per_agent=32,
            )
        )
        with (
            patch(
                "tmax_subagent_async.environments.terminal.TerminalEpisode",
                return_value=episode,
            ),
            patch(
                "tmax_subagent_async.environment.InMemoryMessaging",
                return_value=Board(),
            ),
        ):
            await asyncio.wait_for(
                env.run(TMaxTask(TMaxData(idx=0, row=row)), agents), 3
            )
        assert episode.graded == delivery_race
        assert episode.session.closed
        if delivery_race:
            assert episode.submitted_by == "agent_2"

    asyncio.run(run())
