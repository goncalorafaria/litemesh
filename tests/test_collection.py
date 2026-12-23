import asyncio
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from litemesh.collect import assignments, capacities, serve

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    "name", ["agent_search", "agent_terminal", "agent_terminal_spawn", "vmax"]
)
def test_batch_configs_load_verifiers_environments(name):
    settings = tomllib.loads((EXAMPLES / name / "batch.toml").read_text())
    env = vf.load_environment(vf.resolve_env_config(settings["env"]))
    assert env.config.id == settings["env"]["id"]


def test_global_limit_and_task_coverage():
    assert capacities(3, 8) == [3, 3, 2]
    with pytest.raises(ValueError):
        capacities(3, 2)
    env = SimpleNamespace(taskset=range(15), slots=slots)
    jobs = [job for rank in range(3) for job in assignments(env, rank, 3, 10, 2)]
    assert sorted(jobs) == [(i, j, i) for i in range(10) for j in range(2)]


def slots(task, n):
    return [task] * n


class LocalEnv:
    taskset = range(5)
    slots = staticmethod(slots)
    active = 0
    peak = 0

    def serving(self):
        return self

    async def __aenter__(self):
        self.open = True

    async def __aexit__(self, *args):
        self.open = False

    async def run_slot(self, slot, ctx):
        assert self.open
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0)
        self.active -= 1
        if slot == 1:
            raise RuntimeError("fixture failure")
        return SimpleNamespace(ok=True, model_dump_json=lambda: json.dumps(slot))


def test_worker_reuses_environment_and_keeps_other_results(tmp_path, monkeypatch):
    env = LocalEnv()
    monkeypatch.setattr(vf, "load_environment", lambda config: env)
    config = tomllib.loads((EXAMPLES / "agent_search/batch.toml").read_text())
    config["output_dir"] = str(tmp_path)
    counts = asyncio.run(serve(config, rank=0, processes=1, capacity=2))
    assert env.peak == 2 and not env.open
    assert sum(n for n, _ in counts) == 5
    assert sum(f for _, f in counts) == 1
    assert sorted(json.loads(p.read_text()) for p in tmp_path.glob("*.json")) == [
        0,
        2,
        3,
        4,
    ]
    assert "fixture failure" in (tmp_path / "000001-000.error.txt").read_text()
