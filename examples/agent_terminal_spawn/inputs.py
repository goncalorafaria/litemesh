"""Task normalization and shared registry lookup for spawn episodes."""

import json
from pathlib import Path

from literegistry import RegistryClient, get_kvstore
from literegistry.coop.endpoints import wait_for_endpoint


async def registry_location(locator):
    if locator.startswith("head+"):
        return (
            await wait_for_endpoint(
                locator[5:], "redis", timeout=60, healthcheck="redis"
            )
        ).uri
    return locator


async def model_url(config):
    if config.get("model_url"):
        return config["model_url"]
    registry = RegistryClient(
        get_kvstore(await registry_location(config["model_registry"]))
    )
    try:
        endpoint = await registry.get(config["model"])
        return endpoint.rstrip("/") + "/v1"
    finally:
        await registry.close()


def select_task(config):
    with Path(config["input_path"]).open() as stream:
        for line in stream:
            source = json.loads(line)
            if source["task_id"] != config["task_id"]:
                continue
            return task_row(source, config)
    raise ValueError("Requested task not found")


def task_row(source, config):
    provenance = source["sources"][0]
    return {
        "id": source["task_id"],
        "question": source["user_question"],
        "container_image": source["tmax_link"]["container_image"],
        "terminal_archive": provenance["archive_path"],
        "terminal_archive_sha256": provenance["archive_sha256"],
        "test_timeout": source.get("test_timeout", config.get("test_timeout", 60)),
    }
