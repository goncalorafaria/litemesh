# LiteMesh

Build multi-agent harnesses for inference, evaluation and training. Give each role its own tools and event subscriptions, then launch independent episodes with shared clients.

A [Mesh](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/mesh.py) is a reusable harness. A [MeshEpisode](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/episode.py) is one live execution. A runner advances the conversations in that episode. Verifiers returns a separate episode containing the recorded traces.

## Install

[Latest release on PyPI](https://pypi.org/project/litemesh/) · [Source and tags](https://github.com/goncalorafaria/litemesh/tags)

Use Python 3.12.

```bash
python -m pip install litemesh
```

## Send a message

```python
import asyncio

from litemesh import Mesh, Messaging


async def main():
    async with Mesh(plugins=[Messaging]) as mesh:
        async with mesh.launch() as episode:
            await episode.join("lead")
            await episode.join("worker")
            await episode.dispatch("worker", "message", {"to": "lead", "text": "Ready"})
            inbox = await episode.dispatch("lead", "read_messages", {})
            print(inbox["messages"][0]["text"])


asyncio.run(main())
```

This prints `Ready` locally. No API keys or sandbox are required.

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
| Which agents exist and what they can call | [SearchMesh](https://github.com/goncalorafaria/litemesh/blob/main/agent_search/mesh.py), [TerminalMesh](https://github.com/goncalorafaria/litemesh/blob/main/agent_terminal/mesh.py), [TerminalSpawnMesh](https://github.com/goncalorafaria/litemesh/blob/main/tmax-subagent-async-spawn/src/mesh.py) |
| Initial conversation and per-agent subscriptions | [Role](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/role.py) and [Port](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/episode.py) |
| How children join a running team | [Spawn](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/coop/spawn.py) and [Runner.schedule](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/runner.py) |
| Model requests and gVLLM grouping | [Inference adapters](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/inference.py) |
| Token, tool, time and compute limits | [BudgetLedger](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/budget.py) |
| Which events wake agents or appear in results | [Wait](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/coop/wait.py) and [Notifications](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/coop/notifications.py) |
| How data persists | [Storage interfaces](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/storage/interfaces.py) and [collection backends](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/storage/collections.py) |

For deployment, see [Run on Beaker](https://github.com/goncalorafaria/litemesh#run-on-beaker). To inspect complete local examples, open the [four-agent traces](https://github.com/goncalorafaria/litemesh/blob/main/tests/rollouts/README.md).
