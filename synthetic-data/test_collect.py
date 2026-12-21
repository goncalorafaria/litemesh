import asyncio
from contextlib import nullcontext
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import collect


class FakeEngine:
    def __init__(self):
        self.calls = []

    async def run(self, config, row, *, env):
        self.calls.append((config["model_url"], row["question"], config.get("leader_hint")))
        if len(self.calls) == 1:
            raise ConnectionError("temporary")
        draft = Path(config["output_path"])
        draft.parent.mkdir(exist_ok=True)
        draft.write_text('{"terminal":{"graded":true}}')


class CollectionTest(unittest.TestCase):
    def test_failed_slot_requires_explicit_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "tasks.jsonl"
            source = {"user_question": "Task", "tmax_link": {"container_image": "example"},
                      "sources": [{"archive_path": "archive", "archive_sha256": "digest"}]}
            lines = [json.dumps(dict(source, task_id=k)) for k in ("a", "b")]
            input_path.write_text("\n".join(lines))
            (root / "hint").write_text("Delegate by file.")
            (root / "review").write_text("Request review.")
            config = {"input_path": str(input_path), "hint_files": ["hint", "review"],
                      "description": "metadata only", "concurrency": 1, "rollouts": 3}
            rows, manifest = collect.plan(config, root)
            self.assertEqual([s["hint"] for s in manifest["slots"]], [0, 1, 1])
            engine = FakeEngine()
            calls = engine.calls
            engines = AsyncMock(return_value=["engine-a", "engine-b"])
            pool = Mock()
            pool.serving.return_value = nullcontext()
            with patch.object(collect, "collection_env", return_value=pool), patch.object(collect, "preflight", AsyncMock(return_value=["engine-a", "engine-b"])), patch.object(collect, "discover_engines", engines), patch.object(collect, "run", engine.run):
                with self.assertRaisesRegex(RuntimeError, "1 slots remain"):
                    asyncio.run(collect.collect(root, rows, manifest))
                self.assertEqual(len(calls), 3)
                asyncio.run(collect.collect(root, rows, manifest))
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[0], ("engine-a", "Task", "Delegate by file."))
            self.assertEqual(calls[-1], calls[0])
            self.assertEqual(len(list((root / "rollouts").glob("*.json"))), 3)


class ConcurrentEval(unittest.IsolatedAsyncioTestCase):
    async def run_slot(self, settings, row, *, env):
        self.active += 1
        self.peak = max(self.peak, self.active)
        if self.active == self.limit:
            self.full.set()
        await self.full.wait()
        await asyncio.sleep(0)
        self.active -= 1
        draft = Path(settings["output_path"])
        draft.parent.mkdir(exist_ok=True)
        draft.write_text('{"terminal":{"graded":true,"score":1}}')

    async def test_per_task_eval_uses_concurrent_collector_workers(self):
        self.active = self.peak = 0
        self.limit = 256
        self.full = asyncio.Event()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "tasks.jsonl"
            source = {"user_question": "Task", "tmax_link": {"container_image": "example"},
                      "sources": [{"archive_path": "archive", "archive_sha256": "digest"}]}
            ids = [str(i) for i in range(60)]
            path.write_text("\n".join(json.dumps(dict(source, task_id=k)) for k in ids))
            config = {"input_path": str(path), "hint_files": [], "rollouts_per_task": 5,
                      "concurrency": self.limit}
            rows, manifest = collect.plan(config, root)
            self.assertEqual([(s["task_id"], s["trial"]) for s in manifest["slots"]],
                             [(k, trial) for trial in range(1, 6) for k in ids])
            pool = Mock()
            pool.serving.return_value = nullcontext()
            with (patch.object(collect, "collection_env", return_value=pool),
                  patch.object(collect, "discover_engines", AsyncMock(return_value=["engine"])),
                  patch.object(collect, "preflight", AsyncMock()),
                  patch.object(collect, "run", self.run_slot)):
                await asyncio.wait_for(collect.collect(root, rows, manifest), timeout=10)
            self.assertEqual(self.peak, self.limit)
            self.assertEqual(len(list((root / "rollouts").glob("*.json"))), 300)
