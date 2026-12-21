import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import tmax_subagent_async
from tmax_subagent_async.basic_inference_demo import prepare
from tmax_subagent_async.environment import TMaxEnvConfig


def test_four_seats_without_messaging_server():
    base = dict(taskset={"id": "tmax_subagent_async", "dataset": "/unused"})
    with pytest.raises(ValidationError):
        TMaxEnvConfig(**base, max_agents=3)
    config = TMaxEnvConfig(**base)
    assert config.context_tokens == 131072
    assert config.max_output_tokens_per_agent == 65536


def test_packaged_catalog_and_deterministic_preparation(tmp_path):

    catalog = Path(tmax_subagent_async.__file__).with_name(
        "organization-strategies.jsonl"
    )
    hints = [json.loads(line) for line in catalog.read_text().splitlines()]
    assert len(hints) == len({hint["id"] for hint in hints}) == 100
    source = tmp_path / "tasks.jsonl"
    source.write_text(
        json.dumps(
            {
                "task_id": "test",
                "user_question": "Fix it",
                "sources": [
                    {
                        "archive_path": "/private/tasks.zip",
                        "archive_sha256": "test-hash",
                    }
                ],
                "tmax_link": {"container_image": "example/task:1"},
            }
        )
        + "\n"
    )
    config = dict(
        input_path=str(source),
        concurrency=1,
        max_rows=1,
        context_tokens=131072,
        output_tokens=65536,
    )
    rows, identity = prepare(config)
    assert (rows, identity) == prepare(config)
    assert rows[0]["container_image"] == "example/task:1"
    assert "benchmark" not in rows[0]
    assert "task_kind" not in rows[0]
    assert rows[0]["terminal_wait_mode"] == "message"
    with pytest.raises(ValueError):
        prepare({**config, "terminal_execution": "typo"})
