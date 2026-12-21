"""Backend contracts for both chat and Verifiers inference."""

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

import verifiers.v1 as vf
from helpers import Agent as Policy
from tmax_async_spawn.model import ChatCompletionModel

from litemesh.inference import GVLLM, VLLM, get_inference_engine_interface
from litemesh.runner import Agent
from litemesh.verifiers import VerifiersTurns


async def reply(agent, prompt):
    return vf.Segment(messages=[vf.AssistantMessage(content="ok")])


class InferenceTests(IsolatedAsyncioTestCase):
    def test_group_lifetime_and_request_isolation(self):
        config = SimpleNamespace(inference_backend="gvllm", max_agents=4)
        first = get_inference_engine_interface(config)
        second = get_inference_engine_interface(config)
        self.assertIsInstance(first, GVLLM)
        self.assertNotEqual(first.group_id, second.group_id)
        template = {"reasoning_effort": "low", "vllm_xargs": {"custom": 7}}
        body = first.request_body(12, template)
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(
            body["vllm_xargs"],
            {
                "custom": 7,
                "group_id": first.group_id,
                "group_size": 4,
                "group_progress": 12,
            },
        )
        self.assertEqual(template["vllm_xargs"], {"custom": 7})
        self.assertEqual(first.request_body(0)["vllm_xargs"]["group_progress"], 0)

    async def test_stock_chat_has_no_group_fields(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(completion_tokens=1),
            choices=[SimpleNamespace(message=Mock())],
        )
        create = AsyncMock(return_value=response)
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        for name in ("openai", "vllm"):
            config = SimpleNamespace(
                inference_backend=name,
                model="test",
                temperature=1,
                max_output_tokens_per_agent=100,
            )
            model = ChatCompletionModel(client, config)
            self.assertIsInstance(model.backend, VLLM)
            self.assertIsNone(model.group_id)
            await model.complete([], [], 80)
            self.assertEqual(create.await_args.kwargs["extra_body"], {})

    async def test_named_seats_use_same_group_and_independent_progress(self):
        config = SimpleNamespace(inference_backend="gvllm", max_agents=2)
        policies = SimpleNamespace(
            agent_1=Policy("agent_1", vf.Sampling(max_tokens=20), reply),
            agent_2=Policy("agent_2", vf.Sampling(max_tokens=20), reply),
        )
        task = SimpleNamespace(data=SimpleNamespace(idx=0))
        model = VerifiersTurns(task, policies, config, group_id="existing-team")
        for slot, policy in vars(policies).items():
            member = Agent(
                slot, slot=slot, starting_messages=[{"role": "user", "content": "test"}]
            )
            async with model.open(member, []) as connection:
                for progress in range(2):
                    await model.turn(member, connection, [], 20 - progress)
                    self.assertEqual(
                        policy.ctx.sampling.extra_body["vllm_xargs"],
                        {
                            "group_id": "existing-team",
                            "group_size": 2,
                            "group_progress": progress,
                        },
                    )
