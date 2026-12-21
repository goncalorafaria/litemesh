"""Blocking spawn using the shared Verifiers environment and inference CLI."""

import fire

from .basic_inference_demo import main as run_inference
from .environment import load_environment as load_spawn_environment


def load_environment(dataset, podman_registry, **options):
    options["spawn_mode"] = "sync"
    return load_spawn_environment(dataset, podman_registry, **options)


def main(config: str):
    run_inference(config, spawn_mode="sync")


def cli():
    fire.Fire(main)


if __name__ == "__main__":
    cli()
