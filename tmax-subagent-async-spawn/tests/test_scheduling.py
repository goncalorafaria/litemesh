import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from tmax_async_spawn.direct_runner import RunnerConfig
from tmax_async_spawn.model import ChatCompletionModel


class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_members_report_progress_with_the_same_group(self):
        response = SimpleNamespace(
            usage=SimpleNamespace(completion_tokens=1),
            choices=[SimpleNamespace(message=Mock())],
        )
        create = AsyncMock(return_value=response)
        client = SimpleNamespace(base_url="http://example.test", chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        config = RunnerConfig("served-model", max_agents=5, max_output_tokens_per_agent=100)
        model = ChatCompletionModel(client, config, group_id="team-a")
        await asyncio.gather(model.complete([], [], 80), model.complete([], [], 100))
        metadata = [call.kwargs["extra_body"]["vllm_xargs"] for call in create.await_args_list]
        self.assertCountEqual(metadata, [
            {"group_id": "team-a", "group_size": 5, "group_progress": 20},
            {"group_id": "team-a", "group_size": 5, "group_progress": 0},
        ])
