"""Run a single tool-calling engine with a health-checked LiteRegistry registration."""
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import fire
from engine_args import engine_args
from literegistry.coop.ports import run_command
from literegistry.services.vllm_wrapper import VLLMServerManager


class RegisteredEngine(VLLMServerManager):
    def __init__(self, settings, port):
        options = dict(settings["options"])
        if settings["backend"] == "gvllm":
            options["scheduling_policy"] = "group"
        self.checkpoint = settings["checkpoint"]
        super().__init__(model=settings["alias"], registry=settings["registry"],
                         host="0.0.0.0", port=port, served_model_name=settings["alias"],
                         tensor_parallel_size=settings["tp"], **options)
        self.url = "http://" + os.environ["BEAKER_NODE_HOSTNAME"]

    def get_server_command(self):
        # vLLM uses the engine image's Python; the supervisor has its own venv.
        return ["vllm", "serve"]

    def get_model_args(self):
        return [self.checkpoint]


@fire.decorators.SetParseFn(str)
def serve(backend, registry, alias, checkpoint, tp, options):
    settings = dict(backend=backend, registry=registry, alias=alias, checkpoint=checkpoint,
                    tp=int(tp), options=json.loads(options))
    RegisteredEngine(settings, int(os.environ["PORT"])).run()


@fire.decorators.SetParseFn(str)
def start(backend, registry, alias, checkpoint, tp, options):
    Path("/tmp/beaker-result").mkdir(exist_ok=True)
    rank = int(os.environ.get("BEAKER_REPLICA_RANK", "0"))
    run_command(assignment=f"PORT={18000 + rank}", identity=f"tmax-{uuid4().hex}",
                host_id=os.environ["BEAKER_NODE_HOSTNAME"], startup_timeout=1800,
                command_json=[sys.executable, __file__, "serve",
                              *engine_args(backend, registry, alias, checkpoint, tp, json.loads(options))])


if __name__ == "__main__":
    fire.Fire({"start": start, "serve": serve})
