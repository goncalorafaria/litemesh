# Spawn harness

For multiple tasks, edit [batch.toml](batch.toml) and run `litemesh-collect --config examples/agent_terminal_spawn/batch.toml`. See [batch inference](../README.md) for process and concurrency settings.

Both variants use the same [Verifiers environment](environment.py) and [team runner](../../litemesh/runner.py). Set `spawn_mode = "async"` (default) for an immediate child ID, messages, and submission notifications. Set `spawn_mode = "sync"` to pause the caller and receive the child’s final report as the result of `spawn`. The sync variant defaults to blocking `bash`. In Python, use `from tmax_async_spawn.sync import load_environment`. The [sync module](sync.py) also provides the `tmax-sync` command. Run the [sync example](configs/sync.toml) with the same CLI.

```bash
tmax-async-spawn --config examples/agent_terminal_spawn/configs/sync.toml
```


From the repository root in a Python 3.12 environment:

```bash
python -m pip install -e .
```

Set the served model name, endpoint, task and output path in a copy of `configs/streaming.toml` from this package, then run `tmax-async-spawn --config path/to/config.toml`. The leader and its workers share a Podman container. Choose `terminal_mode` of `streaming` for command handles or `bash` for blocking commands.

For gvLLM, set `inference_backend = "gvllm"` and route the endpoint to one engine started with `--scheduling-policy group`. Each attempt gets a fresh group ID shared by the leader and all descendants. The declared group size is `max_agents`, including the leader.

## Load the Verifiers environment

[SpawnEnv and its loader](environment.py) define the Verifiers interface. Each rollout opens a shared task container and calls [Runner](../../litemesh/runner.py) to run the leader and its children.

```python
from tmax_async_spawn import load_environment

env = load_environment(
    dataset="/weka/example/tblite/tasks.jsonl",
    podman_registry="head+sqlite:///weka/example/registries/podman.sqlite3",
    terminal_mode="streaming",
    max_agents=33,  # leader included
    max_depth=1,
    max_turns_per_agent=256,
    max_output_tokens_per_agent=65536,
    inference_backend="gvllm",
)
```

For trainer configuration, the Verifiers v1 environment ID and taskset ID are both `tmax_async_spawn`. Put `dataset` under `env.taskset`; environment arguments such as `podman_registry` and `max_agents` go under `env`. The trainable policy role is `member`. Supply the model, client, and sampling via Verifiers. Training uses its native model context; the inference CLI supplies an evaluation context to the same environment.

`load_environment(dataset, podman_registry)` creates `env.podman` once. A registry head is resolved during serving startup. Each episode borrows a fresh container from the serving environment’s shared Podman client. Each spawned member opens its own Verifiers interaction. Tool replies carry inbox notifications. Each completed trace receives the team's verifier reward in `finalize`. The collector saves the native episode under `episode` alongside the conversation export.

The environment block for a PrimeRL run using this repo's Verifiers v1 integration is:

```toml
[orchestrator.train.source.env]
id = "tmax_async_spawn"
podman_registry = "head+sqlite:///weka/example/registries/podman.sqlite3"
terminal_mode = "streaming"
max_agents = 33
max_depth = 1
max_output_tokens_per_agent = 65536

[orchestrator.train.source.env.taskset]
id = "tmax_async_spawn"
dataset = "/weka/example/records/tmax-v1.1-pass10to80-min8/train.jsonl"
```
