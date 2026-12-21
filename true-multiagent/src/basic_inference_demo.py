"""Inference with four asynchronous terminal agents sharing one fresh Podman task container.

Run: python -m tmax_subagent_async.basic_inference_demo --config CONFIG
Use --prepare-only to validate data and freeze assignments without inference.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import random
import time
from pathlib import Path

from tmax_subagent_async.run_config import read_config, verifier_credentials

import fire

import verifiers.v1 as vf
from literegistry.coop.endpoints import wait_for_endpoint

from tmax_subagent_async.environment import TMaxData, TMaxEnv, TMaxEnvConfig, TMaxTask
from tmax_subagent_async.environments.terminal import private_bundle
from tmax_subagent_async.trace_export import rltracer_episode


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


async def resolve_gateway(locator):
    if locator.startswith(("http://", "https://")):
        return locator.rstrip("/")

    if locator.startswith("head+"):
        head = await wait_for_endpoint(
            locator[5:], "redis", timeout=60, healthcheck="redis"
        )
        locator = head.uri
    return (
        await wait_for_endpoint(locator, "gateway", timeout=60, healthcheck="http")
    ).uri


def prepare(config):
    if config.get("agents", 4) != 4:
        raise ValueError("Terminal organization catalog requires four agents")
    for key in ("concurrency", "max_rows", "output_tokens", "context_tokens"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(key + " must be a positive integer")
    if config["output_tokens"] < 2:
        raise ValueError("output_tokens must be at least two")
    if config.get("test_timeout", 60) > 60 or config.get("test_timeout", 60) <= 0:
        raise ValueError("test_timeout must be in (0,60] for the current gateway")
    input_path = Path(config["input_path"])
    catalog_path = Path(
        config.get("organization_catalog")
        or Path(__file__).with_name("organization-strategies.jsonl")
    )
    catalog = [
        json.loads(line)
        for line in catalog_path.read_text().splitlines()
        if line.strip()
    ]
    for hint in catalog:
        if "prompt_file" in hint:
            hint["prompt"] = (catalog_path.parent / hint["prompt_file"]).read_text(
                encoding="utf-8"
            )
    required = {
        "id",
        "name",
        "topology",
        "organization",
        "coordination_primitive",
        "prompt",
    }
    if not catalog or any(
        (
            not required.issubset(h)
            or any((not isinstance(h[k], str) or not h[k].strip() for k in required))
            for h in catalog
        )
    ):
        raise ValueError(
            "Expected a nonempty organization catalog with nonempty string fields"
        )
    if len({h["id"] for h in catalog}) != len(catalog):
        raise ValueError("Organization hint IDs must be unique")
    wait_mode = config.get("terminal_wait_mode", "message")
    if wait_mode != "message":
        raise ValueError("This harness supports terminal_wait_mode=message")
    if config.get("terminal_execution", "native_streaming") not in (
        "native_streaming",
        "concurrent",
    ):
        raise ValueError("terminal_execution must be native_streaming or concurrent")
    rows = []
    with input_path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            source = json.loads(line)
            task_id = source["task_id"]
            if config.get("task_ids") and task_id not in config["task_ids"]:
                continue
            provenance = source["sources"][0]
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{config.get('organization_seed', 42)}:{task_id}".encode()
                ).digest(),
                "big",
            )
            hint = random.Random(seed).choice(catalog)
            rows.append(
                {
                    "id": task_id,
                    "question": source["user_question"],
                    "container_image": source["tmax_link"]["container_image"],
                    "terminal_archive": provenance["archive_path"],
                    "terminal_archive_sha256": provenance["archive_sha256"],
                    "test_timeout": config.get("test_timeout", 60),
                    "organization_hint": hint,
                    "terminal_wait_mode": wait_mode,
                }
            )
            if len(rows) >= config["max_rows"]:
                break
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate task selection")
    if config.get("task_ids") and set(config["task_ids"]) != {r["id"] for r in rows}:
        raise ValueError("Requested task IDs not all selected; check max_rows")
    return (
        rows,
        {
            "config": config,
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "catalog_sha256": hashlib.sha256(
                json.dumps(catalog, sort_keys=True).encode()
            ).hexdigest(),
            "selected_tasks": [r["id"] for r in rows],
        },
    )


async def episode(config, index, row):

    settings = dict(
        max_agents=4,
        max_concurrent_agents=4,
        agent_name_pool_size=64,
        max_output_tokens_per_agent=config["output_tokens"],
        terminal_execution=config.get("terminal_execution", "native_streaming"),
        context_tokens=config["context_tokens"],
        taskset={"id": "tmax_subagent_async", "dataset": config["input_path"]},
    )
    for seat in range(1, 5):
        settings[f"agent_{seat}"] = {
            "runtime": {"type": "subprocess"},
            "max_output_tokens": config["output_tokens"],
            "harness": {"id": "tmax_subagent_async"},
        }
    sampling = {
        "temperature": config.get("temperature", 1.0),
        "max_tokens": config["output_tokens"],
    }
    for key in ("reasoning_effort", "extra_body"):
        if key in config:
            sampling[key] = config[key]
    env = TMaxEnv(TMaxEnvConfig(**settings))

    task = TMaxTask(TMaxData(idx=index, name=row["id"], row=row))
    async with env.serving():
        async with asyncio.timeout(config.get("timeout_seconds", 7200)):
            with verifier_credentials(config) as key_var:
                ctx = vf.ModelContext(
                    model=config["model"],
                    client=vf.EvalClientConfig(
                        base_url=config["model_url"],
                        api_key_var=key_var,
                    ),
                    sampling=vf.Sampling(**sampling),
                )
                result = await env.run_slot(env.slots(task)[0], ctx)
    return json.loads(result.model_dump_json())


async def main(config_path, prepare_only=False, overrides=None):
    config = read_config(config_path)
    config.update({k: v for k, v in (overrides or {}).items() if v is not None})
    if not prepare_only:
        for key in ("model", "model_url"):
            if not isinstance(config.get(key), str) or not config[key].strip():
                raise ValueError(
                    "Set " + key + " in config or its CLI option before inference"
                )
    rows, identity = prepare(config)
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)

    lock = (root / ".workflow.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity["source_sha256"] = {
        str(p.relative_to(Path(__file__).parent)): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in sorted(Path(__file__).parent.rglob("*"))
        if p.suffix in (".py", ".json", ".jsonl", ".txt")
    }
    manifest = root / ("preparation-manifest.json" if prepare_only else "manifest.json")
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Run identity changed; choose a new output directory")
    atomic_json(manifest, identity)
    with (root / "organization-assignments.jsonl").open("w") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    {
                        "task_id": row["id"],
                        "organization_hint": row["organization_hint"],
                    }
                )
                + "\n"
            )
    if prepare_only:
        for row in rows:
            await asyncio.to_thread(private_bundle, row)
        print(json.dumps({"prepared": len(rows), "output_dir": str(root)}), flush=True)
        return
    config["podman_gateway_url"] = await resolve_gateway(config["podman_registry"])
    for row in rows:
        row["podman_gateway_url"] = config["podman_gateway_url"]
    atomic_json(root / "resolved-config.json", config)
    gate = asyncio.Semaphore(config["concurrency"])
    statuses = {}

    await asyncio.gather(
        *(
            run_episode(i, row, config=config, root=root, gate=gate, statuses=statuses)
            for i, row in enumerate(rows)
        )
    )
    atomic_json(root / "summary.json", statuses)
    if any((s["status"] == "failed" for s in statuses.values())):
        raise RuntimeError("One or more terminal episodes failed")


async def run_episode(i, row, *, config, root, gate, statuses):
    async with gate:
        destination = root / f"{i:05d}.json"
        if destination.exists():
            saved = json.loads(destination.read_text())
            if (
                saved.get("ok")
                and len(saved.get("traces", [])) == 4
                and all(
                    (t.get("ok") and (not t.get("errors")) for t in saved["traces"])
                )
            ):
                statuses[row["id"]] = {"status": "completed", "resumed": True}
                return
            raise ValueError(
                "Existing failed result; use a fresh output directory for retry"
            )
        statuses[row["id"]] = {"status": "running", "started_at": time.time()}
        atomic_json(root / "status.json", statuses)
        try:
            result = await episode(config, i, row)
            atomic_json(destination, result)
            ok = (
                result.get("ok")
                and len(result.get("traces", [])) == 4
                and all(
                    (
                        t.get("ok") and (not t.get("errors"))
                        for t in result.get("traces", [])
                    )
                )
            )
            if not ok:
                raise RuntimeError("Native episode failed; see saved trace")
            facts = [t["info"]["tmax"]["terminal"] for t in result["traces"]]
            if any((f.get("infrastructure_failure") for f in facts)):
                raise RuntimeError("Podman infrastructure failure")
            statuses[row["id"]] = {
                "status": "completed",
                "submitted": all((f["submitted"] for f in facts)),
                "graded": all((f["graded"] for f in facts)),
                "score": facts[0]["score"],
            }
            if config.get("viewer_dir"):
                stream = Path(config["viewer_dir"]) / "monitors/file/traces/stream"
                stream.mkdir(parents=True, exist_ok=True)
                exported = rltracer_episode(result, row["id"])
                target = stream / f"{i:05d}.jsonl"
                temporary = target.with_suffix(".tmp")
                temporary.write_text(json.dumps(exported) + "\n")
                temporary.replace(target)
        except Exception as error:
            statuses[row["id"]] = {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
        finally:
            atomic_json(root / "status.json", statuses)
            print(
                json.dumps({"task_id": row["id"], **statuses[row["id"]]}),
                flush=True,
            )


def run_inference(config: str, prepare_only: bool = False, model_url: str | None = None,
                  model: str | None = None, output_dir: str | None = None,
                  podman_registry: str | None = None, api_key_file: str | None = None):
    if not isinstance(prepare_only, bool):
        raise ValueError("--prepare-only expects True or False")
    overrides = {
        "model_url": model_url,
        "model": model,
        "output_dir": output_dir,
        "podman_registry": podman_registry,
        "api_key_file": api_key_file,
    }
    asyncio.run(main(config, prepare_only, overrides))


def cli():
    fire.Fire(run_inference)


if __name__ == "__main__":
    cli()
