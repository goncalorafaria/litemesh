"""Serialize the resolved engine settings as individual Beaker command arguments."""
import json


def engine_args(backend, registry, alias, checkpoint, tp, options):
    return [
        f"--backend={backend}", f"--registry={registry}", f"--alias={alias}",
        f"--checkpoint={checkpoint}", f"--tp={tp}", f"--options={json.dumps(options)}",
    ]
