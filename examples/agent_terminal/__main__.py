"""Run one fixed-team terminal task from a TOML file."""

import asyncio

import fire
from tmax_async_spawn.basic_inference_demo import run
from tmax_subagent_async.run_config import read_config

from .environment import TerminalEnvConfig, load_environment


async def episode(settings):
    options = {
        key: settings[key]
        for key in TerminalEnvConfig.model_fields
        if key in settings and key not in {"taskset", "id", "podman_registry"}
    }
    env = load_environment(
        settings["input_path"], settings["podman_registry"], **options
    )
    async with env.serving():
        await run(settings, env=env)


def main(config: str):
    asyncio.run(episode(read_config(config)))


if __name__ == "__main__":
    fire.Fire(main)
