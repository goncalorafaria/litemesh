"""Preview or launch the Beaker services for a new shared SQLite head."""
import json
from pathlib import Path

import fire
from literegistry_podman_beaker import PodmanStackConfig, PodmanStackLauncher


class NativeFleet(PodmanStackLauncher):
    def __init__(self, config, runtime):
        super().__init__(config)
        self.runtime = str(runtime)

    def build_spec(self, *, experiment_name=None):
        name, spec = super().build_spec(experiment_name=experiment_name)
        for task in spec["tasks"]:
            task.setdefault("envVars", []).append({"name": "PYTHONPATH", "value": self.runtime})
            if task["name"] == "podman":
                task["envVars"].append({"name": "PODMAN_SERVICE_NAME", "value": "podman-native4"})
        return name, spec


def main(head: str, workers: int = 32, cluster: str = "your-org/your-cluster",
         workspace: str = "your-org/your-workspace",
         runtime: str = "/weka/example/literegistry",
         submit: bool = False):
    """Preview the fleet for an absolute SQLite head path, or launch it with --submit."""
    if not isinstance(submit, bool):
        raise ValueError("--submit expects True or False")
    head_path = Path(head)
    runtime_path = Path(runtime)
    if not head_path.is_absolute() or not (runtime_path / "literegistry/services/podman_server.py").is_file():
        raise ValueError("Supply an absolute head path and an accessible native worker runtime.")
    if submit and head_path.exists():
        raise ValueError("Head already exists. Use the existing fleet or supply a fresh path.")
    config = PodmanStackConfig(
        head_registry="sqlite://" + str(head_path), coordination_root=str(head_path.parent),
        workspace=workspace, service_clusters=(cluster,), name_prefix="tmax-synthetic",
        podman_replicas=workers, docker_mirror_replicas=2, warmup_enabled=False,
        podman_max_sessions=8, podman_session_memory="16g", gateway_timeout=840,
        affinity_ttl_seconds=7200, omit_resources=True,
    )
    fleet = NativeFleet(config, runtime_path)
    print(json.dumps(fleet.submit() if submit else fleet.preview(), indent=2))


if __name__ == "__main__":
    fire.Fire(main)
