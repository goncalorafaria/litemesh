# Run a harness

Pick a TOML file and set the dataset, model URL and output directory. Run from the repository root with the package installed and the model key in `OPENAI_API_KEY`. Set `api_key_var` in the TOML to use another variable.

| Harness | Configuration | One rollout |
| --- | --- | --- |
| [Terminal spawn](agent_terminal_spawn/mesh.py) | [batch.toml](agent_terminal_spawn/batch.toml) | One leader spawns workers in a shared container. Set `spawn_mode = "sync"` and `terminal_mode = "bash"` for blocking delegation. |
| [Terminal team](agent_terminal/mesh.py) | [batch.toml](agent_terminal/batch.toml) | Four peers start together in a shared container. |
| [Search](agent_search/mesh.py) | [batch.toml](agent_search/batch.toml) | Four peers search, share evidence and submit answers. |
| [VMAX](vmax/mesh.py) | [batch.toml](vmax/batch.toml) | A judge evaluates one rubric. |

```bash
litemesh-collect --config examples/agent_terminal_spawn/batch.toml --processes 4 --concurrency 16
```

The [runner](../litemesh/collect.py) splits the total number of concurrent rollouts across processes. Each process opens the environment once and calls Verifiers’ `run_slot` for each assigned attempt. Each agent may make its own model request. For example, three simultaneous four-agent rollouts can issue twelve model requests at once.

Use an empty output directory. Each file is named by zero-based task and attempt index. A completed episode is saved as JSON, including failed grades. Exceptions that prevent an episode from being returned produce an `.error.txt` file. The runner continues with other tasks and exits nonzero on execution failures.

Set `limit` to select the first N tasks and `rollouts_per_task` to repeat each task. Every worker reads the taskset in the same order and takes its assigned rows, so use a deterministic taskset. Keep model sampling options under `[sampling]` and harness options under `[env]`.

The [original TMax harness](tmax_subagent_async/) keeps its `tmax-infer` command. The [collection presets](collection/) are for the [Beaker collector](../synthetic-data/README.md).
