"""Run one four-agent search episode with a LiteRegistry head or fixed gateway."""

import asyncio
import json
from pathlib import Path

import fire
import verifiers.v1 as vf
from agent_search.environment import (
    SearchData,
    SearchEnv,
    SearchEnvConfig,
    SearchTask,
)


async def episode(config, index, row):

    settings = {
        "gateway_registry": config.get("gateway_registry")
        or (row.get("search_judge") or {}).get("registry"),
        "max_agents": 4,
        "tools": config.get("tools", {}),
        "inference_backend": config.get("inference_backend", "openai"),
        "max_concurrent_agents": 4,
        "agent_name_pool_size": 64,
        "max_output_tokens_per_agent": config["output_tokens"],
        "context_tokens": config["context_tokens"],
        "taskset": {"id": "agent_search", "dataset": config["input_path"]},
    }
    for seat in range(1, 5):
        settings[f"agent_{seat}"] = {
            "runtime": {"type": "subprocess"},
            "max_output_tokens": config["output_tokens"],
            "harness": {"id": "agent_search"},
        }
    sampling = {
        "temperature": config.get("temperature", 1.0),
        "max_tokens": config["output_tokens"],
    }
    for key in ("reasoning_effort", "extra_body"):
        if key in config:
            sampling[key] = config[key]
    env = SearchEnv(SearchEnvConfig(**settings))
    ctx = vf.ModelContext(
        model=config["model"],
        client=vf.EvalClientConfig(
            base_url=config["model_url"],
            api_key_var=config.get("api_key_var", "SEARCH_MODEL_API_KEY"),
        ),
        sampling=vf.Sampling(**sampling),
    )
    task = SearchTask(SearchData(idx=index, name=row["id"], row=row))
    async with env.serving():
        async with asyncio.timeout(config.get("timeout_seconds", 7200)):
            result = await env.run_slot(env.slots(task)[0], ctx)
    return json.loads(result.model_dump_json())


def run(
    input_path,
    model,
    model_url,
    search_gateway_url=None,
    index=0,
    output_tokens=65536,
    context_tokens=131072,
    tools=None,
    inference_backend="openai",
    gateway_registry=None,
):
    """Read one JSONL question and print the Verifiers episode."""
    with Path(input_path).open() as source:
        row = json.loads(next(line for i, line in enumerate(source) if i == index))
    row.setdefault("id", str(index))
    if search_gateway_url:
        row["search_gateway_url"] = search_gateway_url
    config = {
        "input_path": str(input_path),
        "gateway_registry": gateway_registry,
        "inference_backend": inference_backend,
        "model": model,
        "model_url": model_url,
        "output_tokens": output_tokens,
        "context_tokens": context_tokens,
        "tools": tools or {},
    }
    print(json.dumps(asyncio.run(episode(config, index, row)), ensure_ascii=False))


if __name__ == "__main__":
    fire.Fire(run)
