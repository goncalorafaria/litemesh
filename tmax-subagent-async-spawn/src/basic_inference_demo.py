"""Run a prepared task through the same Verifiers environment used for training."""

import asyncio
import json
from contextlib import nullcontext
from pathlib import Path

from tmax_subagent_async.run_config import read_config, verifier_credentials

import fire
import verifiers.v1 as vf
from verifiers.v1.dialects.chat import message_to_wire

from tmax_subagent_async.environment import TMaxData, TMaxTask
from .environment import SpawnEnvConfig, load_environment
from .inputs import model_url, select_task


def collection_result(episode):
    """Keep existing collection and RLTracer consumers readable alongside native traces."""
    result = {
        "terminal": {"graded": False},
        "agents": [],
        "episode": episode.model_dump(mode="json"),
    }
    for trace in episode.traces:
        agent = trace.info.get("spawn") or trace.info.get("peer")
        if agent is None:
            continue
        entry = dict(agent)
        final_tools = entry.pop("last_tools")
        entry["messages"] = [message_to_wire(m) for m in trace.messages] + final_tools
        entry["output_tokens"] = trace.num_output_tokens
        result["agents"].append(entry)
        if "team" in trace.info:
            result.update(trace.info["team"])
            if "spawn" in trace.info:
                result["parent"] = {
                    k: entry[k] for k in ("agent_id", "status", "submitted", "summary")
                }
    result["agents"].sort(key=lambda m: int(m["agent_id"].split("_")[1]))
    if not episode.ok:
        result["error"] = str(episode.last_error)
    return result


def collection_env(config):
    options = {
        k: config[k]
        for k in SpawnEnvConfig.model_fields
        if k in config and k not in ("taskset", "id", "podman_registry")
    }
    options.pop("leader_hint", None)
    return load_environment(config["input_path"], config.get("podman_registry") or config["head"], **options)


async def run(config, row=None, *, env=None):
    output = Path(config["output_path"])
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if row is None:
        row = select_task(config)
    url = await model_url(config)
    if env is None:
        env = collection_env(config)
        scope = env.serving()
    else:
        scope = nullcontext()
    sampling = {
        k: config[k]
        for k in ("temperature", "extra_body", "reasoning_effort", "seed")
        if k in config
    }

    if config.get("leader_hint"):
        row = dict(row, leader_hint=config["leader_hint"])
    task = TMaxTask(TMaxData(idx=0, name=row["id"], row=row))
    result = {
        "task_id": row["id"],
        "config": config,
        "model_url": url,
        "terminal": {"graded": False},
    }
    try:
        async with scope, asyncio.timeout(config.get("timeout_seconds", 14400)):
            with verifier_credentials(config) as key_var:
                ctx = vf.ModelContext(
                    model=config["model"],
                    sampling=vf.Sampling(**sampling),
                    client=vf.EvalClientConfig(
                        base_url=url,
                        api_key_var=key_var,
                    ),
                )
                episode = await env.run_slot(env.slots(task)[0], ctx)
        result.update(collection_result(episode))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False) + "\n")
        temporary.replace(output)
    submitted = result.get("submitted_by") or result.get("parent", {}).get("status") == "submitted"
    if result.get("error") or not submitted:
        raise RuntimeError(
            f"Attempt incomplete; inspect {output}: {result.get('error') or result.get('parent') or 'no team submission'}"
        )


def main(config: str, model: str | None = None, model_url: str | None = None,
         podman_registry: str | None = None, terminal_mode: str | None = None,
         api_key_file: str | None = None, spawn_mode: str | None = None):
    settings = read_config(config)
    overrides = dict(model=model, model_url=model_url, podman_registry=podman_registry,
                     terminal_mode=terminal_mode, api_key_file=api_key_file, spawn_mode=spawn_mode)
    settings.update({key: value for key, value in overrides.items() if value is not None})
    asyncio.run(run(settings))


def cli():
    fire.Fire(main)


if __name__ == "__main__":
    cli()
