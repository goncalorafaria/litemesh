# Follow a rollout

Start at [MeshEnv.run](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/environment.py). Search, fixed terminal teams and spawning terminal teams use this same sequence.

```mermaid
flowchart TD
    A["Verifiers task and policies"] --> B["env.create_mesh(task)"]
    B --> C["mesh.create_agents(task)"]
    C --> D["Runner(mesh, model).run()"]
    D --> T["Termination policy"]
    T --> E["mesh.result()"]
    E --> F["env.record_result(...)"]
    F --> G["Close mesh and task resources"]
```

## 1. Open the task

[MeshEnv](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/environment.py) owns the resources shared across tasks. Each call to `env.create_mesh(task)` opens a fresh [Mesh](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/mesh.py) and creates the initial agents. Closing one mesh leaves the others running.

```python
from agent_search import SearchEnv

env = SearchEnv(config)
async with env.serving():
    async with env.create_mesh(task_a) as first, env.create_mesh(task_b) as second:
        assert first.store is not second.store
        assert first.clients is second.clients is env.clients
        print(first.describe())
```

| Shared for the serving lifetime | Private to each mesh |
| --- | --- |
| Search HTTP pool and gateway clients | Asset collection, evidence and answers |
| Podman client | Container, streaming readers and command buffers |
| Prompt templates and cached schema files | Rendered messages, agents, ports and plugin state |
| Budget configuration | Usage, recorder, termination decision and gVLLM group ID |

Verifiers uses trace-specific interception endpoints and credentials. Its [chat adapter](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/inference.py) keeps those connections scoped to the trace. The [sandbox lifecycle](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/misc/sandbox.py) gives agents in the same terminal episode a shared filesystem.

## 2. Build the initial roster

| Mesh | Who starts | How work finishes |
| --- | --- | --- |
| [Search](https://github.com/goncalorafaria/litemesh/blob/main/examples/agent_search/mesh.py) | Fixed peers with shared evidence | Peers submit private answers. The [environment](https://github.com/goncalorafaria/litemesh/blob/main/examples/agent_search/environment.py) judges the answers. |
| [Fixed terminal](https://github.com/goncalorafaria/litemesh/blob/main/examples/agent_terminal/mesh.py) | Equal peers in one shell environment | The first valid submission ends peer work. The [environment](https://github.com/goncalorafaria/litemesh/blob/main/examples/agent_terminal/environment.py) verifies after the turns exit. |
| [Spawning terminal](https://github.com/goncalorafaria/litemesh/blob/main/tmax-subagent-async-spawn/src/mesh.py) | One leader | Children report to their parent. The leader submits the shared workspace for verification. |

The mesh builds roles from shared plugin instances and creates agents from those roles. The runner requires each registered initial agent exactly once. Use `mesh.describe()` here to inspect the roster before calling the model.

## 3. Run turns

[Runner.run](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/runner.py) schedules the initial agents concurrently. Each agent opens its own [Verifiers interaction](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/verifiers.py) with its rendered chat history and tool schemas. The inference adapter assigns a shared scheduling group to peers and children when gVLLM is enabled.

The runner processes calls in order unless every tool in the batch explicitly supports parallel execution. Each call gets one tool result with any matching [notifications](events.md). A streaming command can keep running while that agent makes another call. A reply with no calls ends the agent as `missing_submit` unless another stop condition already applies.

The [budget ledger](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/budget.py) accounts for model calls and tools. Limits can apply to the rollout or each agent. Concurrent model calls reserve output tokens and release unused capacity. Inspect `mesh.budgets.snapshot(name)` for remaining allowances and [the budget examples](https://github.com/goncalorafaria/litemesh#rollout-budgets) for configuration.

## 4. Spawn while running

Each `Spawn` targets one role. In this example, the lead can delegate a review. Reviewers can message the lead and watch for follow-up questions. They have no spawn tool.

```python
from litemesh import MemoryStore, Mesh, Messaging, Role
from litemesh.coop import Spawn

store = MemoryStore()
chat = Messaging(store)
reviewer = Role(
    starting_messages=[
        {"role": "system", "content": "Review the proposal and DM {parent_id}."},
        {"role": "user", "content": "{instructions}"},
    ],
    tools=[chat],
    watchers=[chat.watch_dm()],
)
spawn = Spawn(role=reviewer, max_agents=5, max_depth=1)
lead = Role(
    starting_messages=[{"role": "user", "content": "{task}"}],
    tools=[chat, spawn],
    watchers=[chat.watch_dm()],
)
mesh = Mesh(chat, spawn, store=store)
```

Register `lead.create("lead", task=question)` as the initial agent. When it calls `spawn(instructions="Check the proposed fix for races")`, the worker sees that text as its user message and `lead` in its system message. It gets a fresh conversation and port. The model cannot choose a different role or inherit extra tools. This example uses DMs for feedback. For structured reports, see the [terminal worker and its submission tool](https://github.com/goncalorafaria/litemesh/blob/main/tmax-subagent-async-spawn/src/mesh.py).

By default, workers cannot delegate further. The terminal harness sets `recursive=True` so that workers can spawn the same role when another level fits within `max_depth`. The leader is at depth zero. With `max_depth=1`, only the leader can delegate.

[Spawn.create](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/coop/spawn.py) checks capacity and depth, assigns an ID and registers the child's port. It releases the registration lock before scheduling the child. The leader counts toward `max_agents`.

- **Async** returns the child ID immediately. The parent can continue, send messages or wait for a submission. Use `read_submissions` to retrieve reports, including incomplete outcomes.
- **Sync** runs the child inline. The spawn call returns the report directly when the child exits.

Spawn mode controls whether the parent waits for the child. Terminal mode controls whether a shell command uses `bash` or `bash_start` and `bash_read`. These are separate choices.

## 5. Termination

The mesh checks its [policy](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/termination.py) when an agent submits or finishes. Individual agents retain their own exit reasons. A missing submission cannot leave the mesh waiting forever for an agent that has already exited.

```python
from litemesh import LeaderSubmission, Mesh

mesh = Mesh(termination=LeaderSubmission(leader_id="lead"))
```

| Policy | When does the rollout stop? | What if someone exits without submitting? |
| --- | --- | --- |
| `AllFinished()` | Every registered agent has exited. This is the default. | The exit counts as finished. |
| `LeaderSubmission()` | The designated leader exits. The first registered agent leads by default. | A worker can leave without ending the rollout. If the leader leaves without submitting, the outcome is incomplete. |
| `FirstSubmission()` | The first accepted submission stops the team. | Other agents can still submit. If none do, the outcome is incomplete once everyone exits. |
| `AllSubmissions()` | All registered agents have exited, including spawned workers. | Remaining agents can finish their work. Any missing submission makes the outcome incomplete. |

For example, if Alice submits and Bob runs out of tokens, both all-agent policies let Bob finish. Only `AllFinished()` is satisfied. Search uses `AllSubmissions()` and still judges available answers. Fixed terminal uses `FirstSubmission()`. Spawning terminal uses `LeaderSubmission()` and still checks for outstanding work before accepting a leader's submission.

On early termination, the mesh blocks new calls and registrations, releases parked waits and ends remaining agents. The runner cancels outstanding background workers and lets in-flight initial turns settle before grading. Both all-agent policies let workers continue after their parent exits.

During the run `mesh.outcome` is `None` until the policy decides. Afterwards, inspect `mesh.outcome.satisfied` and, for a decisive submission, `mesh.outcome.submitted_by`. A satisfied policy says nothing about answer correctness. The recorder emits one `rollout_ended` event with the policy name and outcome.

## 6. Record and close

The environment reads `mesh.result()` and calls `record_result` while task resources are still open. The context then closes the mesh, even if recording fails. Verifiers uses the recorded trace data during finalization.

For a new environment, combine `MeshEnv` with `vf.Env[YourConfig]`. Implement `create_mesh(task)` as an async context manager and `record_result(...)` to save the result. The live mesh implements `result()`. Open shared connections in `start()` and release them in `stop()`. Verifiers passes the collected traces to `finalize()` after the mesh closes.
