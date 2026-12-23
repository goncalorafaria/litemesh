"""Run a Verifiers taskset with one serving environment per worker process."""

import asyncio
import multiprocessing
import tomllib
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

import fire
import verifiers.v1 as vf


def capacities(processes: int, concurrency: int) -> list[int]:
    """Divide the global episode limit across processes without rounding up."""
    if not 1 <= processes <= concurrency:
        raise ValueError("Require 1 <= processes <= concurrency")
    base, extra = divmod(concurrency, processes)
    return [base + (i < extra) for i in range(processes)]


def assignments(env, rank, processes, limit, repeats):
    tasks = enumerate(islice(env.taskset, limit))
    for index, task in islice(tasks, rank, None, processes):
        for attempt, slot in enumerate(env.slots(task, n=repeats)):
            yield index, attempt, slot


async def consume(jobs, env, ctx, output, timeout):
    # Consumers in this event loop claim one slot at a time from the same iterator.
    total = failed = 0
    for index, attempt, slot in jobs:
        path = output / f"{index:06d}-{attempt:03d}.json"
        try:
            async with asyncio.timeout(timeout):
                episode = await env.run_slot(slot, ctx)
            data = episode.model_dump_json()
            ok = episode.ok
        except Exception as error:
            path = path.with_suffix(".error.txt")
            data = f"{type(error).__name__}: {error}"
            ok = False
        temporary = path.with_suffix(".tmp")
        temporary.write_text(data + "\n", encoding="utf-8")
        temporary.replace(path)
        total += 1
        failed += int(not ok)
        print(f"{'complete' if ok else 'failed'} {path}", flush=True)
    return total, failed


async def serve(config, rank, processes, capacity):
    env = vf.load_environment(vf.resolve_env_config(config["env"]))
    ctx = vf.ModelContext(
        model=config["model"],
        client=vf.EvalClientConfig(
            base_url=config["model_url"],
            api_key_var=config.get("api_key_var", "OPENAI_API_KEY"),
        ),
        sampling=vf.Sampling(**config.get("sampling", {})),
    )
    jobs = assignments(
        env, rank, processes, config.get("limit"), config.get("rollouts_per_task", 1)
    )
    output = Path(config["output_dir"])
    async with env.serving(), asyncio.TaskGroup() as group:
        consumers = [
            group.create_task(
                consume(jobs, env, ctx, output, config.get("timeout_seconds"))
            )
            for _ in range(capacity)
        ]
    return [task.result() for task in consumers]


def worker(config, rank, processes, capacity):
    return asyncio.run(serve(config, rank, processes, capacity))


def run(config: str, processes: int | None = None, concurrency: int | None = None):
    """Run TOML [env] through Verifiers. Concurrency counts whole rollouts."""
    with Path(config).open("rb") as source:
        settings = tomllib.load(source)
    if processes is None:
        processes = settings.get("processes", 1)
    if concurrency is None:
        concurrency = settings.get("concurrency", processes)
    sizes = capacities(processes, concurrency)
    for key in ("limit", "rollouts_per_task", "timeout_seconds"):
        if key in settings and settings[key] <= 0:
            raise ValueError(f"{key} must be positive")
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    with ProcessPoolExecutor(
        max_workers=processes, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(worker, settings, rank, processes, size)
            for rank, size in enumerate(sizes)
        ]
        counts = [pair for future in futures for pair in future.result()]
    total = sum(count for count, _ in counts)
    failed = sum(errors for _, errors in counts)
    if total == 0:
        raise ValueError("The taskset was empty")
    print(f"{total} rollouts, {failed} execution failures")
    if failed:
        raise SystemExit(1)


def cli():
    fire.Fire(run)


if __name__ == "__main__":
    cli()
