# Generate TMax streaming spawn rollouts

The collector runs the async spawn harness on prepared TMax tasks. Each team shares one task container and sends all its model requests to one registered engine. A completed rollout contains the agent conversations, tool calls, and terminal grading result when available. The output is raw rollout data.

## 1. Set up the shared head and fleet

From the repo root in a Python 3.12 environment with Beaker access and Weka mounted:

```bash
python -m pip install -e '.[beaker]'
cd synthetic-data
python setup_fleet.py --head /weka/example/registries/tmax-synthetic.sqlite3
```

The last command previews the Beaker spec. Add `--submit` to create a fresh SQLite head, managed Redis, gateway, two image mirrors, and 32 native streaming Podman workers on Jupiter in `your-org/your-workspace`. Change the worker count with `--workers`. The worker runtime defaults to the native build on Weka used for collection. Supply `--runtime` for another compatible build mounted at the same path on the workers.

If the fleet already exists, skip setup and use its head. The vLLM engines must already be registered under the configured model name in that same head’s Redis registry. With `inference_backend = "gvllm"`, register individual engine URLs and start the engines with `--scheduling-policy group`.

## 2. Choose the tasks, description, and hints

Copy [example-gvllm.toml](../examples/collection/example-gvllm.toml) for group scheduling or [example-openai.toml](../examples/collection/example-openai.toml) for a standard OpenAI-compatible vLLM engine to `run.toml` in this directory. Copy the accompanying `../examples/collection/hints` directory alongside it. Set `head` to the full `head+sqlite://...` locator, `model` to the registered name, and `input_path` to the prepared task JSONL. Each input row supplies the task ID, user question, container image and verifier archive. The example requests 10,000 rollouts with 256 concurrent teams.

| Change | Where |
| --- | --- |
| Describe what this batch is testing | Edit `description` in `run.toml`. It is saved as run metadata and printed during planning. |
| Edit a leader hint | Edit the plain text in `hints/delegate.txt` or `hints/review.txt`. The collector appends that exact text, trimmed at the edges, to the leader’s first user message. Workers receive their parent’s spawn instructions. |
| Add another strategy | Create a text file and add its path to `hint_files`. Paths are relative to the config file. |
| Run a baseline | Set `hint_files = []` to use the input task question as supplied. |

The planner visits distinct tasks in input order before repeating them. It cycles through hints by task and shifts the assignment by one on each subsequent trial. The manifest records every slot’s task ID, trial, hint index, and the complete hint catalog. Start a new output directory when you change the tasks, description, config, or hints.

## 3. Preview, generate, and resume

```bash
output=/weka/example/records/tmax-synthetic-batch
python collect.py --config run.toml --output "$output"
python collect.py --config run.toml --output "$output" --run
```

Preview writes `manifest.json` without contacting the fleet. With `--run`, the collector resolves the gateway and model engines, runs one team per slot, and saves each attempt in `attempts/`. Finalized slots appear in `rollouts/` as zero-based, six-digit manifest indices. A slot finalizes on a grade (including zero), exhausted budget, or missing submission. Each invocation attempts a slot once. Infrastructure failures leave the slot open and cause a nonzero exit. Run the command again to resume explicitly.

## Startup checks and logs

Every `--run` with unfinished slots first sends a short tool-enabled chat request to each discovered engine using the TOML backend. `gvllm` sends scheduling group metadata and `openai` uses the standard chat API. Every registered engine must return an assistant completion with token usage before collection starts. Next, a disposable session opens the first pending task image and runs a marker command through the selected bash mode. Streaming mode must read the marker back through its command handle. Full generation starts after both checks pass.

Follow `tail -f "$output/collection.log"` for probe outcomes, slot starts, saves, and failures. Resumes append to this file.

## Benchmark presets

Use `tblite.toml` for the 96 prepared TBLite tasks from the checkpoint eval. Use `terminal-bench-2.1.toml` for the 20-task software and data subset listed in `prepare_tb21.py`. Both presets use the same collector as training-data generation. They set `rollouts_per_task = 5`, `concurrency = 256`, and empty organization hints. For a fixed total across tasks, use `rollouts` in place of `rollouts_per_task`. Set `inference_backend` to `"openai"` or `"gvllm"` and set the shared head and registered model before collection. Each preset has its own output directory when running the examples below.

```bash
python collect.py --config ../examples/collection/tblite.toml --output /weka/example/records/tblite-spawn-eval
python collect.py --config ../examples/collection/terminal-bench-2.1.toml --output /weka/example/records/tb21-spawn-eval
```

The Terminal-Bench manifest and verifier archive are prepared on Weka. To rebuild from the official source:

```bash
git clone https://github.com/harbor-framework/terminal-bench-2-1.git
git -C terminal-bench-2-1 checkout 12b7565679ce5006230b820666353673a133db93
python prepare_tb21.py --checkout terminal-bench-2-1 --output /weka/example/records/tmax-async-spawn-terminal-bench-2.1
```

Collection serves one Verifiers environment per invocation. Preflight and rollouts share the Podman HTTP pool. Each preflight or team opens and closes its own container session. The evaluation and training entry points both use the [spawn environment loader](../examples/agent_terminal_spawn/README.md#load-the-verifiers-environment).

For Beaker images, GPU serving replicas and the CPU collector job, see [the deployment guide](../deployment/README.md).
