# LiteMesh

Build multi-agent harnesses for inference, evaluation and training. Define roles, give agents tools and event subscriptions, then run independent episodes with shared clients.

[Documentation](https://goncalorafaria.github.io/litemesh/) · [GitHub](https://github.com/goncalorafaria/litemesh)

## Install

Use Python 3.12.

```sh
python -m pip install litemesh
```

## Try a local episode

This example runs without a model or container.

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

The package includes Verifiers environments for search, fixed terminal teams and role-specific spawning. Terminal environments require a compatible LiteRegistry Podman gateway. Use isolated infrastructure for executing model-generated commands.
