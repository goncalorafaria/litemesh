"""Configuration shared by the async inference entry points."""
import json
import os
import tomllib
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


def read_config(filename):
    path = Path(filename)
    with path.open("rb") as stream:
        config = tomllib.load(stream) if path.suffix == ".toml" else json.load(stream)
    for group in config.get("tools", {}).values():
        for key, filename in group.items():
            group[key] = str((path.parent / filename).resolve())
    return config


@contextmanager
def verifier_credentials(config):
    """Verifiers accepts a variable name and serializes that name in traces."""
    key_file = config.get("api_key_file")
    if key_file is None:
        yield config.get("api_key_var", "TERMINAL_MODEL_API_KEY")
        return
    key = Path(key_file).read_text().strip()
    if not key:
        raise ValueError("api_key_file is empty")
    name = f"TMAX_CREDENTIAL_{uuid4().hex}"
    os.environ[name] = key
    try:
        yield name
    finally:
        del os.environ[name]
