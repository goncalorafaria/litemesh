# LiteMesh

LiteMesh is a simple Python package for describing and running multi-agent harnesses. You choose how agents communicate, which tools they can use, and what they share, from a terminal sandbox to a library of evidence gathered through web search.

The design is event-driven. One agent’s tool call can notify another agent or wake it from a wait. For example, when a researcher publishes a source, a teammate waiting for new evidence can start checking it right away.

LiteMesh integrates closely with **Prime Intellect’s Verifiers** and **LiteRegistry**. Verifiers runs the same harness for inference, evaluation, and training. LiteRegistry connects agents to model servers, web search, shared sandboxes, and judges.

[Documentation website](https://goncalorafaria.github.io/litemesh/) · [PyPI](https://pypi.org/project/litemesh/)

Install with Python 3.12 using `python -m pip install litemesh`.

[Documentation](docs/README.md) · [First mesh](docs/first-mesh.md) · [Rollout lifecycle](docs/rollouts.md) · [Events](docs/events.md) · [Writing plugins](docs/plugins.md) · [VMAX example](examples/vmax/) · [Judge guide](docs/vmax.md)

A [Mesh](litemesh/mesh.py) is one live run. It owns its agents, plugins, storage and budget usage. The [environment](litemesh/environment.py) shares clients and prompt templates across runs. A plugin can publish events, consume them, or do both. Use [`@tool`](litemesh/plugin.py) to expose a plugin method to the model.

The harness chooses the connections. A `Watch` is a passive filter for an event type, optionally narrowed by sender or resource. An [Agent](litemesh/agent.py) owns the conversation, status transitions, timing and trace. Use `agent.is_running()`, `agent.submit(summary)` and `agent.finish(status)` to manage its lifecycle. A [Port](litemesh/mesh.py) defines one participant’s interface to the mesh. Give [Wait and Notifications](litemesh/coop/) the same filters or choose separate ones for wake-ups and tool results.

## Run a two-agent team

Give each agent an opening conversation, tools and subscriptions. The runner
uses the supplied model adapter to advance both conversations.

```python
from litemesh import MemoryStore, Mesh, Messaging, Role
from litemesh.runner import Runner


async def run_team(question, model):
    store = MemoryStore()
    chat = Messaging(store)
    reviewer = Role(
        starting_messages=[
            {"role": "system", "content": "You are {name}. Send your review to {peer}."},
            {"role": "user", "content": "{question}"},
        ],
        tools=[chat],
        watchers=[chat.watch_dm(), chat.watch_broadcast()],
    )
    async with Mesh(plugins=[chat], store=store) as mesh:
        await mesh.add_agent(reviewer.create("alice", peer="bob", question=question))
        await mesh.add_agent(reviewer.create("bob", peer="alice", question=question))
        return await Runner(mesh, model).run()
```

For a complete example with a model endpoint, see the [four-agent search script](https://github.com/goncalorafaria/litemesh/blob/main/examples/search_team.py).

## Connect plugins and agents

Register shared plugins once per rollout. Each port lists exactly what an agent can call.

```python
from litemesh import Agent, MemoryStore, Mesh, Messaging, Port, Submissions
from litemesh.libraries import EvidenceLibrary

storage = MemoryStore()
messaging = Messaging(storage)
evidence = EvidenceLibrary(storage)
submissions = Submissions(storage)
mesh = Mesh(plugins=[messaging, evidence, submissions], store=storage, budgets={})

watchers = [
    messaging.watch_dm(),
    messaging.watch_broadcast(),
    evidence.watch_published(),
    submissions.watch_submitted(),
]
await mesh.add_agent(Agent(
    id="agent_1",
    starting_messages=[
        {"role": "system", "content": "Review your teammate's findings and submit the answer."},
        {"role": "user", "content": question},
    ],
    port=Port(tools=[evidence, messaging, submissions], watchers=watchers),
))
await mesh.add_agent(Agent(
    id="agent_2",
    starting_messages=[
        {"role": "system", "content": "Send your analysis to agent_1."},
        {"role": "user", "content": question},
    ],
    port=Port(tools=[messaging]),
))
```

`mesh.agents[name]` holds the agent and its resolved port. `mesh.active_agents()` returns running agents in registration order. `mesh.parent_of(name)` returns an agent or `None` for a root. `mesh.children_of(name)` returns immediate children, including finished ones. The registry remains available after the rollout.

Here only `agent_1` can submit. The dispatcher rejects calls missing from an explicit tool list. `tools=[]` exposes no tools. Use `Port(tools=[...], watchers=[...])` to give wait and notification tools the same filters. The shorthand `Port(watchers)` gives a peer all shared tools plus wait and notification handling. Omit `store` to use a separate in-memory store for coordination.

### Reusable roles

A [Role](litemesh/role.py) creates agents with independent conversations and ports. The tools themselves are shared within the mesh. Supply the entire initial conversation in `starting_messages`.

```python
from litemesh import Role

researcher = Role(
    starting_messages=[
        {"role": "system", "content": "You are {name}. Send your findings to {lead}."},
        {"role": "user", "content": "How should you report uncertainty?"},
        {"role": "assistant", "content": "I’ll distinguish observations from guesses."},
        {"role": "user", "content": "Investigate {question}"},
    ],
    tools=[messaging, evidence],
    watchers=[messaging.watch_dm(), evidence.watch_published()],
)

agent = researcher.create("agent_3", lead="agent_1", question=question)
await mesh.add_agent(agent)
```

Both `Role` and `Agent` require `starting_messages`. A role renders named slots such as `{name}`, `{parent_id}` and `{question}` once. Inserted values and tool call arguments stay literal. An agent keeps the rendered opening separate from its live `messages`. Use an empty list for tool-only replays.

A watcher list adds `Wait` and `Notifications`. For agent-specific subscriptions, pass a function that accepts the agent and returns its watchers. Omit `watchers` to expose only the listed tools. See the [leader and worker roles](examples/agent_terminal_spawn/mesh.py) for both modes.

### Inspect a mesh

Run `print(mesh.describe())` after creating agents to check the actual tools, watcher filters and budget limits before inference. Call it again during a rollout to see new children and agent statuses. It omits prompts and message contents.

### Run the agents

One [Runner](litemesh/runner.py) executes every mesh. The mesh creates the initial roster. Search and fixed terminal teams start all peers together. The spawning terminal starts with one leader. A blocking spawn returns the child report directly. An asynchronous spawn returns an agent ID and delivers the report through the parent inbox.

```python
from litemesh.runner import Runner
from litemesh.verifiers import VerifiersTurns

async with env.serving(), env.create_mesh(task) as mesh:
    model = VerifiersTurns(task, policies, env.config)
    reports = await Runner(mesh, model).run()
    result = await mesh.result()
```

### Termination

Choose a [termination policy](litemesh/termination.py) when building the mesh, for example `Mesh(plugins=plugins, termination=FirstSubmission())`. The default is `AllFinished()`. A reply without tool calls ends that agent as `missing_submit` unless the model already supplied a stop reason.

| Policy | Stop condition | Current use |
| --- | --- | --- |
| `AllFinished()` | Everyone exits, including spawned workers | Default |
| `LeaderSubmission()` | The leader exits. Only its submission satisfies the policy. | Spawning terminal |
| `FirstSubmission()` | Any agent submits, or everyone exits without submitting | Fixed terminal |
| `AllSubmissions()` | Everyone exits. Every agent must have submitted to satisfy the policy. | Search |

Inspect `mesh.outcome.satisfied` after the run. This describes completion independently of grading. Reports follow the initial roster order. See [termination details](docs/rollouts.md#5-termination) for missing submissions and worker cleanup. Use `async with mesh:` when running a mesh directly.

Each Verifiers environment declares its team in code. Edit the mesh to change plugins and subscriptions. The environment manages task resources, model turns and scoring.

| Environment | Mesh definition |
| --- | --- |
| [SearchEnv](examples/agent_search/environment.py) | [SearchMesh](examples/agent_search/mesh.py) registers four peers before the first turn |
| [TerminalEnv](examples/agent_terminal/environment.py) | [TerminalMesh](examples/agent_terminal/mesh.py) starts four equal peers in one shared container |
| [SpawnEnv](examples/agent_terminal_spawn/environment.py) | [TerminalSpawnMesh](examples/agent_terminal_spawn/mesh.py) adds the leader and spawned children to one shared container |

Use the native Verifiers constructors directly.

```python
from agent_search import SearchEnv
from agent_terminal import TerminalEnv
from tmax_async_spawn import SpawnEnv

search_env = SearchEnv(search_config)
terminal_env = TerminalEnv(terminal_config)
spawn_env = SpawnEnv(spawn_config)
```

Both terminal environments use [SandboxLifecycle](litemesh/misc/sandbox.py) with `sandbox_type = PodmanFleet`. They open one client per serving environment and use a fresh container for each mesh.

Each episode gets fresh plugins, storage, ports, budget usage and rendered prompts. Search clients and Podman connections live on the serving environment. The process caches prompt templates, parsed tool schemas and terminal tokenizers. Each schema load returns an editable copy. Restart after changing prompt or schema files. Pass `store_factory=MyStore` to an environment constructor to change storage. See the [search example](examples/search_team.py) for `env.serving()` and `env.run_slot(...)`.

### vLLM and gVLLM

Set `inference_backend = "vllm"` for standard requests or `"gvllm"` for team scheduling. The default `"openai"` remains an alias for standard requests.

[ChatCompletionHarness](litemesh/inference.py) sends model requests through Verifiers. The inference adapters in the same module create one random group ID per gVLLM rollout. All peers and spawned children share it. Group size comes from `max_agents`, and progress counts each agent’s generated tokens. To join an existing group, pass `group_id=team_id` to `VerifiersTurns` or `ChatCompletionModel`. An explicit ID selects gVLLM.

### Fixed terminal team

```python
from agent_terminal import load_environment

env = load_environment("tasks.jsonl", "head+sqlite:///weka/path/head.sqlite3", max_agents=4)
```

Like search, fixed terminal teams sample distinct IDs from a pool of 64 and shuffle each peer list. Set the task row’s `evaluation_seed` to reproduce both. All peers receive the same task and a [prompt](examples/agent_terminal/prompts/peer.txt) listing their teammates. They can broadcast, DM, wait and read shared command output. Each watches its own command progress and completion. The roster stays fixed. The first valid `submit` ends team work, releases waiters and triggers one private grade shared by every trace. The export records `submitted_by`.

For batch inference, choose a [harness config](examples/README.md) and set the model, dataset and gateway. The [rollout collector](litemesh/collect.py) shares the concurrency limit across processes. Each rollout can run multiple agents.

```bash
litemesh-collect --config examples/agent_terminal_spawn/batch.toml --processes 4 --concurrency 16
```

Edit [terminal_team.toml](examples/terminal_team.toml) for your dataset, model and Podman fleet, then run `python -m agent_terminal --config examples/terminal_team.toml`. Set `terminal_mode = "bash"` for blocking commands. Streaming is the default.

### Rollout history

Each mesh owns one [EventRecorder](litemesh/recorder.py). Use `mesh.recorder.snapshot()` for a chronological copy of agent lifecycle events, model calls, tool calls, and pushed event metadata. Recording never wakes an agent or creates a message. Search also records its domain-specific metrics, including message text and research arguments. Treat exported histories as private rollout data.

### Rollout budgets

Pass these rules to `Mesh(..., budgets=budgets)`. Verifiers configs accept the same fields as dictionaries.

```python
from litemesh import Budget

budgets = {
    "research": Budget(150, ("search", "webterminal"), scope="agent"),
    "tokens": Budget(65_536, resource="output_tokens", warn_at=2048),
    "elapsed": Budget(600, resource="seconds", warn_at=30),
    "compute": Budget(400, resource="compute", costs={"model": 2, "search": 3, "webterminal": 1}, warn_at=10),
}
```

The [ledger](litemesh/budget.py) shares limits across the rollout by default. It also enforces the existing per-agent limits on turns, tool calls and output tokens. Concurrent model calls reserve output tokens and release unused tokens on completion. Compute uses positive integer costs per model or tool call. Unlisted calls are free. Seconds measure elapsed wall time.

Tool results carry low-budget warnings. Inspect `mesh.budgets.snapshot(name)` during a rollout or `trace.info["budgets"]` at agent completion.

### User input

The [cooperation plugins](litemesh/coop/) handle peer messages, waits and notifications. The [I/O plugins](litemesh/io/) handle user input and submissions. Add `UserStream` to let the host send instructions during a rollout.

```python
from litemesh import Mesh, Role
from litemesh.io import UserStream

stream = UserStream()
reviewer = Role(
    starting_messages=[{"role": "user", "content": "Review both sources."}],
    tools=[stream],
    watchers=[stream.watch_message()],
)
async with Mesh(stream) as mesh:
    await mesh.add_agent(reviewer.create("reviewer"))
    await stream.send(mesh, "Check the second source.", to="reviewer")
    await Runner(mesh, model).run()
```

Use `to="all"` for all active agents. Agents can wait for `user_message`, see `unread_user_messages` in tool results and call `read_user_messages`. Only the host can send user input. A wait that includes external input can still finish when every agent is waiting, so it keeps its timeout. Peer-only waits keep the deadlock check.

### Submissions

Register `Submissions(storage)` for private search answers or `Submissions(storage, recipient="parent")` for worker reports. Subscribe with `submissions.watch_submitted()`. Peers see only the submitter ID. Parents can read their own children's reports, including failures. A bare `Mesh()` leaves this plugin disabled.

### Custom spawn policy

Pass a worker role to [Spawn](litemesh/coop/spawn.py) and give the plugin to the leader. The model supplies only `instructions`. The worker role determines the child's conversation, tools and watchers. See the [reviewer example](docs/rollouts.md#4-spawn-while-running).

```python
from litemesh.coop import Spawn

worker = Role(
    starting_messages=[{"role": "user", "content": "{instructions}"}],
    tools=[messaging, evidence],
)
spawn = Spawn(role=worker, max_agents=8, max_depth=1)
```

Use `{instructions}` in the worker's starting messages for the delegated task and `{parent_id}` for the caller. The leader counts toward `max_agents`. Use `recursive=True` to let workers delegate the same role up to `max_depth`.

For a terminal variant where only the leader can wait and only child reports trigger notifications, declare the policy alongside the environment.

```python
from tmax_async_spawn import SpawnEnv
from tmax_async_spawn.mesh import TerminalSpawnMesh

class ReportsOnlyMesh(TerminalSpawnMesh):
    def watchers_for(self, agent):
        return [] if agent.parent_id else self.submissions.watchers()

class ReportsOnlyEnv(SpawnEnv):
    mesh_type = ReportsOnlyMesh

env = ReportsOnlyEnv(spawn_config)
```

## How a call moves through the mesh

In the [four-agent streaming trace](tests/rollouts/streaming.json), a worker starts a build.

1. `bash_start` returns the command ID `build` directly to the worker.
2. [Commands](examples/agent_terminal_spawn/commands.py) publishes `command_output` after 9 characters arrive. The [dispatcher](litemesh/dispatcher.py) routes the event to matching subscribers.
3. `Wait` wakes the worker. `Notifications` includes the count on the wait result. The worker calls `bash_read` to consume the text.
4. The command exits. `command_finished` replaces the progress notice with exit code 0 and 12 cumulative characters, including the 9 already read.

A receiving plugin can publish another event. The dispatcher processes these follow-ups in rounds until the queue is empty. Only model calls create tool results. Each result keeps its original call ID and carries any pending updates. If fields collide, the direct output is preserved under `result`.

## Plugin interface

- `watchers()` describes events the plugin can publish.
- `subscriptions` lists the passive filters for incoming events.
- `on_event()` handles a match and may publish follow-up events. It does nothing by default.
- `on_finish()` handles agent exits, including delivery of child reports to parents.
- `on_call()` observes direct tool results before notifications are attached. The [search metrics plugin](examples/agent_search/metrics.py) uses this hook.
- `@tool` exposes an async method. The mesh supplies `agent` or `mesh, agent`. The model supplies the other arguments. Dynamic tools such as shared libraries can implement `dispatch()` directly.

Register plugins with `Mesh`. Only tools appear in model schemas. See the [three-round test](tests/test_dispatcher.py) for an event-only plugin and the [four-agent traces](tests/rollouts/README.md) for complete examples.

### Tool schemas

```python
from litemesh import Plugin, tool

class Notes(Plugin):
    @tool
    async def annotate(self, agent, text):
        return {"author": agent.id, "text": text}
```

The method name selects the JSON file in `litemesh/tools/` by default. Set `schema_package` on the plugin to use another package’s `tools/` directory. To select a file per run, use the lowercase plugin class and method name in the run TOML.

```toml
[tools.messaging]
message = "tools/experimental/message.json"

[tools.commands]
bash_read = "tools/experimental/bash_read.json"
```

Paths resolve relative to the config file. Start with a copy of [message.json](litemesh/tools/message.json). Keep the function name and parameters compatible with the handler. Restart the process after editing cached files. For Python callers, pass `tools={"messaging": {"message": "/path/to/message.json"}}` to the environment config or `tool_schemas=...` to `Mesh`.

### Streaming commands

The [terminal mesh](examples/agent_terminal_spawn/mesh.py) subscribes each agent to its own commands. The harness can also subscribe a teammate by command ID.

- `wait(events=["command_output"], resource_id=command_id)` waits for output.
- `wait(events=["command_finished"], resource_id=command_id)` waits for completion.
- `bash_read` consumes a shared buffer with a 1,048,576-character retention target. Counts include stdout and stderr. Set `output_tokenizer` to a local `tokenizer.json` for token counts summed per chunk.

### Four-agent search

The [mesh](examples/agent_search/mesh.py) assigns names, renders prompts, and registers watchers. The [metrics plugin](examples/agent_search/metrics.py) records messages, waits, and research activity. The environment attaches those metrics to traces after judging.

```python
from agent_search.environment import SearchEnv

env = SearchEnv(config)
async with env.serving():
    await env.run(task, policies)
```

[MeshEnv.run](litemesh/environment.py) enters `self.create_mesh(task)`, runs the registered agents, then calls `mesh.result()` and `record_result(...)` before cleanup. The [search environment](examples/agent_search/environment.py) loads prompt templates once and shares a client pool. Each search episode renders task-specific messages and owns its evidence and answers.

The [Verifiers environment](examples/agent_search/environment.py), [gateway clients](examples/agent_search/clients.py), prompts and judge ship in this project. Use `agent_search` as the Verifiers taskset and harness ID. The four peers sample distinct names from `agent_1` through `agent_64` by default. An accepted answer triggers `peer_submitted` for subscribed teammates. Only the submitter ID is shared. Use `wait(events=["peer_submitted"], sender="agent_23")` to wait for a specific peer.

Run the [four-agent example](examples/search_team.py) from the checkout with the project dependencies installed. Each JSONL row needs a `question`. For grading, include `answer` and `"search_judge": {"model": "your-judge-model", "service": "judge"}`. Use a PrimeBeaker gateway with `/judge` enabled at the same base URL as `/search` and `/terminal`. The gateway selects the JudgeAPI worker pool using `service` (default `judge`).

Set `SearchEnvConfig.gateway_registry` to a head such as `head+sqlite:///path/to/head.sqlite3` that publishes a healthy `gateway` endpoint. Search, page fetches, terminal commands and grading share one startup lookup. A connection failure, timeout or HTTP 502/503/504 triggers a shared refresh and one retry. For a fixed gateway, pass `--search_gateway_url` instead. Set `SEARCH_MODEL_API_KEY` for the model endpoint.

```bash
python -m examples.search_team --input_path questions.jsonl --index 0 \
  --model "$MODEL" --model_url "$MODEL_URL" --gateway_registry "$HEAD_REGISTRY"
```

`messaging.watch_broadcast()` follows the `all` forum. Adding `messaging.watch_broadcast(tag="general")` lets the team send `message(to="all", tag="general", text=...)`. Tags filter notifications and waits. Broadcasts remain readable by every teammate.

### Per-agent subscriptions

Use `mesh.schemas(name)` to expose the events that agent can wait for. An empty watcher list removes the wait tool. If every live agent waits and no background work remains, the leader receives `all_waiting`.

- `message(to="all", text=...)` broadcasts to live teammates. Use an agent ID for a DM.
- `check_notifications` acknowledges transient notices. Messages and child reports stay unread until `read_messages` and `read_submissions`.
- A watcher such as `messaging.watch_dm(sender="agent_2")` filters alerts and wake-ups. Other messages remain readable.

### Shared libraries

[SharedLibrary](litemesh/libraries/shared.py) lets teammates publish typed records and query them by exact field matches. Pass two function definitions with strict JSON object schemas. The same schemas validate model calls. The library assigns the author and ID, then publishes an optional event after the write succeeds.

```python
from litemesh.libraries import SharedLibrary
from litemesh.schemas import load_tool

library = SharedLibrary(
    storage, "notes",
    write=load_tool("add_note"), query=load_tool("find_notes"),
    event="note_added",
)
watch = library.watch_published(sender="agent_2")
```

For this example, add `add_note.json` and `find_notes.json` in `litemesh/tools/`. Omit `event` for silent writes or override `should_notify(record)` for selective alerts. [EvidenceLibrary](litemesh/libraries/evidence.py) uses `prepare(fields)` to verify quotes. Call `evidence_library` with any combination of `id`, `author` and `url`. An empty query returns everything. Only returned records are acknowledged.

### Storage

Tools publish transient notices or deliver private items to named queues. The inbox exposes only event metadata. Tools can implement `summarize(events)` to group their own updates. Other events appear directly in `notifications`.

Every rollout gets one [store](litemesh/storage/memory.py). Plugins request named [collections](litemesh/storage/collections.py) with async `get`, `set` and `delete`. By default they share one dictionary. Only the first dot separates the collection from the key, so URLs work as keys.

```python
from litemesh import MemoryStore

data = {}
storage = MemoryStore(data=data)
storage.collection("evidence")["records"] = []
storage.collection("evidence")["records"].append({"id": 1})
assert data["evidence.records"] == [{"id": 1}]
```

Messaging is optional. Give the mesh and each participating role the same `Messaging(storage)` instance. Messages use `storage.collection("messages")`.

In memory, brackets return live values and missing keys raise `KeyError`. For backend-independent plugin code, use `await collection.get(key)` to read a snapshot and `await collection.set(key, value)` to save changes.

[Web browsing](examples/agent_search/assets.py) writes page bodies to `web_assets`. [Evidence](litemesh/libraries/evidence.py) checks quotes against those pages and writes to `evidence.records`. Messages, submissions, notifications and private answers use separate prefixes. Write through the plugins during a run so watchers wake up.

To back just the pages with a started LiteRegistry `CacheServiceClient`, pass this factory to `SearchEnv(config, store_factory=new_store)`.

```python
from litemesh import CacheStorage, MemoryStore

def new_store():
    cache = CacheStorage(client, ttl_seconds=7200)
    return MemoryStore(collections={"web_assets": cache.collection("web_assets")})
```

Use `MemoryStore(storage=cache)` to back all named collections with the same service. Create a fresh namespace per rollout and close the shared client after all rollouts. Cache entries can expire or be evicted. Keep waits and locks on one event loop. [Streaming command buffers](examples/agent_terminal_spawn/command_store.py) use a separate interface for blocking reads.

## TMax

Run a [fixed four-agent team](examples/tmax_subagent_async/) or let a leader [spawn workers](examples/agent_terminal_spawn/README.md). Each team shares one Podman container. The Beaker collector below uses the spawn harness and saves graded rollouts on Weka.

## Run on Beaker

Replace the example workspace, budget, cluster, Weka volume, image names and runtime paths in the deployment files before submitting. Build from the repo root on a Linux AMD64 Docker host. The Dockerfiles install the Python packages inside the images.

**1. Build and publish images.** For standard vLLM, build the collector and engine. If your model already serves on the shared head, build and publish just the collector.

```bash
docker build -f deployment/collector.Dockerfile -t tmax-collector .
docker build -f deployment/engine.Dockerfile -t tmax-engine deployment
```

To publish the images, run the authenticated Beaker CLI on the Docker host.

```bash
beaker image create "$(docker image inspect --format '{{.Id}}' tmax-collector)" --name tmax-collector --workspace your-org/your-workspace
beaker image create "$(docker image inspect --format '{{.Id}}' tmax-engine)" --name tmax-engine --workspace your-org/your-workspace
```

**2. Configure a run on Weka.** Pick a fresh run directory. Copy the [Beaker specs](deployment/specs/) into it with the paths filled in:

```bash
run_dir="/weka/$USER/tmax-runs/first-run"
mkdir -p "$run_dir"
for job in fleet engine collector; do
  sed "s|RUN_DIR|$run_dir|g" "deployment/specs/$job.json" > "$run_dir/$job.json"
done
cp examples/collection/example-openai.toml "$run_dir/run.toml"
cp -r examples/collection/hints "$run_dir/"
```

- In `collector.json`, replace `YOUR_COLLECTOR_IMAGE` with the published Beaker image ID.
- In `run.toml`, set `head` to `head+sqlite://` followed by the absolute path of `$run_dir/fleet/head.sqlite3`. Set `model` to the registered serving alias and `input_path` to the prepared task JSONL. Use `rollouts = 1` and `concurrency = 1` for a smoke run.
- If launching a model, set `YOUR_ENGINE_IMAGE`, the checkpoint, and the matching alias in `engine.json`. The example serves standard vLLM on one GPU. [gvLLM build guide](deployment/README.md)

**3. Submit directly with Beaker.** For a fresh fleet, prepare its writable registry and Redis directories and launch its 32 Podman workers on Jupiter:

```bash
install -d -m 1777 "$run_dir/fleet" "$run_dir/fleet/redis-data"
beaker experiment create "$run_dir/fleet.json" -w your-org/your-workspace -n tmax-fleet
```

If you need a model server, launch it once the fleet is ready:

```bash
beaker experiment create "$run_dir/engine.json" -w your-org/your-workspace -n tmax-serving
```

Once the model is registered, launch the collector:

```bash
beaker experiment create "$run_dir/collector.json" -w your-org/your-workspace -n tmax-command-replay
tail -f "$run_dir/results/collection.log"
```

With an existing fleet and registered model, point `run.toml` at their head and submit only `collector.json`. Finalized episodes appear in `results/rollouts/`. [Collection settings and resume behavior](synthetic-data/README.md)

## Run benchmark evals

Use the same collector image, `collector.json`, shared head, and launch command as above. For a fresh eval directory, copy [tblite.toml](examples/collection/tblite.toml) or [terminal-bench-2.1.toml](examples/collection/terminal-bench-2.1.toml) as `run.toml`. Set its `head`, `model`, and `inference_backend` to match your serving setup. Each source row supplies its own task image and private verifier.

Both presets request five rollouts per task and up to 256 concurrent teams. Adjust `concurrency` for your fleet capacity. To compare blocking and streaming bash, run each `terminal_mode` in its own eval directory.

## Harnesses

- [Fixed four-agent team](examples/tmax_subagent_async/) uses `tmax-infer`.
- [Async and blocking spawn](examples/agent_terminal_spawn/README.md) share a Verifiers environment. Set `spawn_mode` to `async` or `sync` in the run TOML.

## Code

All modules below are in [examples/tmax_subagent_async/](examples/tmax_subagent_async/):

- `basic_inference_demo.py`: dataset inference, resume, and trace export.
- `environment.py` and `state.py`: team execution and member state.
- `dispatch.py`: routes calls to initialized tool families.
- `terminal_tools.py` and `environments/` select the tools and grade the task. `podman.py` translates model tool calls. The [LiteRegistry Podman client](https://github.com/goncalorafaria/literegistry/blob/b49555fbc4fa99ff4de6d24fab747ca02fe7c386/literegistry_podman_client/src/literegistry_podman_client/streaming.py) owns streaming execution, command IDs, reads, and cleanup.
- `messaging.py`: mailboxes, inboxes, messaging tools, and `wait`.
- `prompts/` and `tools/`: prompt text and tool JSON schemas.

## Publishing

Every push to `main` rebuilds the [docs](https://goncalorafaria.github.io/litemesh/)
from `docs/` and `mkdocs.yml`. Edit the Markdown files there to update the site.

Each first-parent commit on `main` gets a patch version, starting at 0.1.1.
A push with three linear commits produces three versions. A merge commit gets
one version for the merged branch. The [release workflow](.github/workflows/release.yml)
tests each installed wheel before publishing the batch to PyPI and tagging each
commit. Re-run a failed workflow to retry the same versions. Preserve main's
history because [patch numbers](.github/release_plan.py) depend on it.
