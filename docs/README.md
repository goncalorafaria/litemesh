# LiteMesh

Build multi-agent harnesses for inference, evaluation and training. Give each role its own tools and event subscriptions, then launch independent episodes with shared clients.

A [Mesh](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/mesh.py) holds the live state of one run. The environment shares clients and templates across runs. A runner advances the agents, and Verifiers collects their traces into an episode.

## Install

[Latest release on PyPI](https://pypi.org/project/litemesh/) · [Source and tags](https://github.com/goncalorafaria/litemesh/tags)

Use Python 3.12.

```bash
python -m pip install litemesh
```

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

## Explore

| Start here | What you'll learn |
| --- | --- |
| [Build a two-agent mesh](first-mesh.md) | Send a message, wake a teammate and read the reply locally without a model |
| [Follow a rollout](rollouts.md) | Trace a task from Verifiers through the runner to submission, scoring and cleanup |
| [Understand events](events.md) | Configure watchers, follow a streaming command and diagnose a stalled wait |
| [Add a plugin](plugins.md) | Expose a Python method, override its JSON schema and store shared data |

## Where to make a change

| Change | File |
| --- | --- |
| Which agents exist and what they can call | [SearchMesh](https://github.com/goncalorafaria/litemesh/blob/main/examples/agent_search/mesh.py), [TerminalMesh](https://github.com/goncalorafaria/litemesh/blob/main/examples/agent_terminal/mesh.py), [TerminalSpawnMesh](https://github.com/goncalorafaria/litemesh/blob/main/examples/agent_terminal_spawn/mesh.py) |
| Initial conversation and per-agent subscriptions | [Role](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/role.py) and [Port](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/mesh.py) |
| How children join a running team | [Spawn](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/coop/spawn.py) and [Runner.schedule](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/runner.py) |
| Model requests and gVLLM grouping | [Inference adapters](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/inference.py) |
| Token, tool, time and compute limits | [BudgetLedger](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/budget.py) |
| Which events wake agents or appear in results | [Wait](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/coop/wait.py) and [Notifications](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/coop/notifications.py) |
| How data persists | [Storage interfaces](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/storage/interfaces.py) and [collection backends](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/storage/collections.py) |

For deployment, see [Run on Beaker](https://github.com/goncalorafaria/litemesh#run-on-beaker). To inspect complete local examples, open the [four-agent traces](https://github.com/goncalorafaria/litemesh/blob/main/tests/rollouts/README.md).
