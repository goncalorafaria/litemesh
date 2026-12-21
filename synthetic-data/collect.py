"""Plan and resume TMax synthetic rollouts using the async spawn harness."""
import asyncio
import fcntl
import hashlib
import json
import logging
from pathlib import Path
from uuid import uuid4

import fire
from preflight import preflight
from literegistry import RegistryClient, get_kvstore
from tmax_async_spawn.basic_inference_demo import collection_env, run
from tmax_subagent_async.run_config import read_config
from tmax_async_spawn.inputs import registry_location, task_row


log = logging.getLogger("collection")


def plan(config, config_dir):
    hints = []
    for filename in config["hint_files"]:
        text = (config_dir / filename).read_text().strip()
        if not text:
            raise ValueError(f"Empty hint: {filename}")
        hints.append({"file": filename, "text": text})
    rows = {}
    digest = hashlib.sha256()
    with Path(config["input_path"]).open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = task_row(json.loads(line), config)
            if row["id"] in rows:
                raise ValueError(f"Duplicate task ID: {row['id']}")
            rows[row["id"]] = row
    ids = list(rows)
    if not ids:
        raise ValueError("The input dataset is empty")
    if ("rollouts" in config) == ("rollouts_per_task" in config):
        raise ValueError("Set exactly one of rollouts and rollouts_per_task")
    for field in ("concurrency", "rollouts", "rollouts_per_task"):
        if field in config and (type(config[field]) is not int or config[field] < 1):
            raise ValueError(f"{field} must be a positive integer")
    count = config.get("rollouts") or len(ids) * config["rollouts_per_task"]
    slots = []
    for i in range(count):
        trial, task = divmod(i, len(ids))
        slots.append({"task_id": ids[task], "trial": trial + 1,
                      "hint": (task + trial) % len(hints) if hints else None})
    return rows, {"config": config, "input_sha256": digest.hexdigest(), "hints": hints, "slots": slots}


async def discover_engines(config):
    head = config["head"]
    if not head.startswith("head+sqlite://"):
        raise ValueError("Expected a head+sqlite:// registry locator")
    redis = await registry_location(head)
    registry = RegistryClient(get_kvstore(redis))
    try:
        engines = sorted(set(await registry.get_all(config["model"])))
    finally:
        await registry.close()
    if not engines:
        raise RuntimeError(f"No registered engines for {config['model']}")
    urls = [url.rstrip("/") for url in engines]
    return [url if url.endswith("/v1") else url + "/v1" for url in urls]


async def worker(queue, rows, manifest, engines, root, env):
    config = manifest["config"]
    while queue:
        i = queue.pop()
        final = root / "rollouts" / f"{i:06}.json"
        slot = manifest["slots"][i]
        row = dict(rows[slot["task_id"]])
        hint = slot["hint"]
        draft = root / "attempts" / f"{i:06}-{uuid4().hex}.json"
        settings = dict(config, **slot, output_path=str(draft),
                        model_url=engines[i % len(engines)])
        if hint is not None:
            settings["leader_hint"] = manifest["hints"][hint]["text"]
        log.info("Slot started slot=%d task=%s trial=%d", i, row["id"], slot["trial"])
        try:
            await run(settings, row=row, env=env)
        except Exception as error:
            log.warning("Attempt failed slot=%d error=%s", i, error)
        if draft.exists():
            result = json.loads(draft.read_bytes())
            status = (result.get("parent") or {}).get("status")
            if result["terminal"]["graded"] or status in ("budget_exhausted", "missing_submit"):
                final.hardlink_to(draft)
                log.info("Slot saved slot=%d graded=%s score=%s", i, result["terminal"]["graded"], result["terminal"].get("score"))


async def collect(root, rows, manifest):
    config = manifest["config"]
    finals = root / "rollouts"
    finals.mkdir(exist_ok=True)
    slots = range(len(manifest["slots"]))
    pending = [i for i in reversed(slots) if not (finals / f"{i:06}.json").exists()]
    if not pending:
        return
    env = collection_env(config)
    urls = await discover_engines(config)
    async with env.serving():
        first = manifest["slots"][pending[-1]]
        await preflight(config, urls, env, rows[first["task_id"]])
        log.info("Generation started pending=%d concurrency=%d", len(pending), config["concurrency"])
        await asyncio.gather(*(worker(pending, rows, manifest, urls, root, env)
                               for _ in range(min(config["concurrency"], len(pending)))))
    missing = sum(not (finals / f"{i:06}.json").exists() for i in slots)
    if missing:
        raise RuntimeError(f"{missing} slots remain. Resume with the same command.")


def main(config: str, output: str, run: bool = False):
    """Write a plan for a TOML config and output directory, or collect with --run."""
    if not isinstance(run, bool):
        raise ValueError("--run expects True or False")
    config_path = Path(config)
    root = Path(output)
    settings = read_config(config_path)
    rows, manifest = plan(settings, config_path.parent)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "manifest.json"
        if path.exists() and json.loads(path.read_bytes()) != manifest:
            raise ValueError("Existing manifest differs. Use a new output directory for changed inputs.")
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, indent=2) + "\n")
            tmp.replace(path)
        print(f"{settings['description']}\n{len(manifest['slots'])} slots in {path}", flush=True)
        if run:
            handler = logging.FileHandler(root / "collection.log")
            console = logging.StreamHandler()
            log.setLevel(logging.INFO)
            for sink in (handler, console):
                sink.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
                log.addHandler(sink)
            try:
                log.info("Collection started: %s", settings["description"])
                asyncio.run(collect(root, rows, manifest))
                log.info("Collection complete")
            except Exception:
                log.exception("Collection stopped")
                raise
            finally:
                for sink in (handler, console):
                    log.removeHandler(sink)
                    sink.close()


if __name__ == "__main__":
    fire.Fire(main)
