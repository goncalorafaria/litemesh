import asyncio
from unittest.mock import AsyncMock

from tmax_async_spawn.task_workspace import TaskWorkspace, parse_reward


def test_long_verifier_uses_short_rpcs_and_keeps_full_deadline():
    client = AsyncMock()
    client.execute.side_effect = [
        {'success':True,'stdout':''},
        {'success':True,'stdout':'0'},
        {'success':True,'stdout':'tests passed'},
    ]
    terminal = TaskWorkspace({'container_image': 'example/task'}, client)
    result = asyncio.run(terminal.run_verifier(900))
    commands = [call.kwargs for call in client.execute.call_args_list]
    assert '900s bash /tests/test.sh' in commands[0]['command']
    assert all(command['timeout'] <= 10 for command in commands)
    assert result['success'] is True
    assert result['stdout'] == 'tests passed'


def test_verifier_timeout_is_not_a_graded_zero():
    client = AsyncMock()
    client.execute.side_effect = [
        {'success':True,'stdout':''},
        {'success':True,'stdout':'124'},
        {'success':True,'stdout':'timeout'},
    ]
    terminal = TaskWorkspace({'container_image': 'example/task'}, client)
    result = asyncio.run(terminal.run_verifier(900))
    assert result['timed_out'] is True
    assert result['success'] is False
    assert terminal.graded is False


def test_partial_credit_is_a_valid_grade():
    assert parse_reward('0.75') == 0.75
    assert parse_reward('1.000000') == 1.0
