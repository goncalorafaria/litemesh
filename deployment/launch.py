"""Preview or submit a serving pool or a CPU collection job on Beaker."""
import json
import subprocess
import tempfile
import tomllib
from pathlib import Path

import fire

from engine_args import engine_args


def read_toml(path):
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)


def make_spec(component, settings, run_path, output=None):
    run = read_toml(run_path)
    backend = run["inference_backend"]
    if backend == "vllm":
        backend = "openai"  # Existing stock vLLM image key.
    if backend not in ("openai", "gvllm"):
        raise ValueError("inference_backend must be openai, vllm or gvllm")
    if not run["head"].startswith("head+sqlite:///") or not run["model"]:
        raise ValueError("Set the shared head and served model name in the run TOML")
    task = {
        "name": component, "constraints": {"cluster": [settings["cluster"]]},
        "context": {"priority": settings["priority"], "minRuntime": settings["min_runtime"], "autoResume": True},
        "hostNetworking": True,
        "datasets": [{"mountPath": "/weka", "source": {"weka": settings["weka_source"]}}],
        "result": {"path": "/tmp/beaker-result"},
    }
    if component == "engine":
        engine = settings["engine"]
        tp, replicas = engine["tensor_parallel_size"], engine["replicas"]
        if any(type(n) is not int or n < 1 for n in (tp, replicas)):
            raise ValueError("tensor_parallel_size and replicas must be positive integers")
        options = engine.get("options", {})
        reserved = {"model", "port", "host", "served_model_name", "tensor_parallel_size", "scheduling_policy", "registry"}
        if reserved.intersection(k.replace("-", "_") for k in options):
            raise ValueError("Model, registration, placement and scheduler flags are set by the launcher")
        args = engine_args(backend, run["head"], run["model"], engine["checkpoint"], tp, options)
        task.update(image={"beaker": settings["images"][backend]}, replicas=replicas,
                    resources={"gpuCount": tp},
                    command=["/opt/registry/bin/python", "/opt/tmax/serve.py", "start", *args])
    elif component == "collector":
        config_path = Path(run_path).resolve()
        if not output or not Path(output).is_absolute() or not Path(output).is_relative_to("/weka") or not config_path.is_relative_to("/weka"):
            raise ValueError("The collection config and output must be absolute paths on mounted Weka")
        task.update(image={"beaker": settings["images"]["collector"]},
                    command=["python", "/opt/tmax/synthetic-data/collect.py", "--config", str(config_path),
                             "--output", str(output), "--run"])
    else:
        raise ValueError("Choose engine or collector")
    return {"version": "v2", "budget": settings["budget"], "tasks": [task]}


def main(component: str, run: str, config: str = str(Path(__file__).with_name("beaker.toml")),
         output: str | None = None, submit: bool = False, name: str | None = None):
    if type(submit) is not bool:
        raise ValueError("--submit expects True or False")
    settings = read_toml(config)
    spec = make_spec(component, settings, run, output)
    if not submit:
        print(json.dumps(spec, indent=2))
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "experiment.json"
        path.write_text(json.dumps(spec))
        command = ["beaker", "experiment", "create", str(path), "--workspace", settings["workspace"]]
        if name:
            command.extend(["--name", name])
        subprocess.run(command + ["--format", "json"], check=True)


if __name__ == "__main__":
    fire.Fire(main)
