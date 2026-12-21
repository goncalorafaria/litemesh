"""Exercise the configured model API and the terminal tools before collection."""
import asyncio
import logging
import os

from tmax_subagent_async.run_config import verifier_credentials
from openai import AsyncOpenAI
from tmax_async_spawn.resources import load_tool
from tmax_async_spawn.direct_runner import RunnerConfig
from tmax_async_spawn.model import ChatCompletionModel

log = logging.getLogger("collection")


async def probe_model(config, url):
    settings = RunnerConfig(
        config["model"],
        max_agents=config.get("max_agents", 33),
        max_output_tokens_per_agent=64,
        inference_backend=config.get("inference_backend", "openai"),
    )
    with verifier_credentials(config) as key_var:
        key = os.environ.get(key_var, "EMPTY")
    async with AsyncOpenAI(base_url=url, api_key=key, max_retries=0, timeout=90) as client:
        model = ChatCompletionModel(client, settings)
        result = await model.complete([{"role": "user", "content": "Reply briefly with OK."}],
                                      [load_tool("bash")], 64)
        if not result["output_tokens"] or result["message"].get("role") != "assistant":
            raise RuntimeError("Model probe did not produce an assistant completion with usage")


async def probe_podman(config, env, row):
    marker = "collection-preflight-ok"
    command = "printf " + marker
    async with env.podman.session(row) as terminal:
        if env.config.terminal_mode == "streaming":
            client = terminal.client
            handle = await client.start_command("preflight", command, timeout=10)
            chunks = []
            async with asyncio.timeout(30):
                while True:
                    reply = await client.read_command("preflight", handle["command_id"], wait_ms=1000)
                    chunks.append(reply["stdout"])
                    if reply["done"] and not reply["has_more"]:
                        break
            stdout = "".join(chunks)
        else:
            reply = await terminal.bash(command, timeout=10)
            stdout = reply["stdout"]
        if stdout != marker or not reply["success"]:
            raise RuntimeError("Podman probe failed its command output or exit status check")


async def preflight(config, urls, env, row):
    backend = config.get("inference_backend", "openai")
    for url in urls:
        log.info("Model probe started backend=%s endpoint=%s", backend, url)
        await probe_model(config, url)
        log.info("Model probe passed endpoint=%s", url)
    log.info("Podman probe started image=%s", row["container_image"])
    await probe_podman(config, env, row)
    log.info("Podman probe passed")
