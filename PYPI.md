# LiteMesh

Build multi-agent harnesses for inference, evaluation and training. Define roles, give agents tools and event subscriptions, then run independent episodes with shared clients.

[Documentation](https://goncalorafaria.github.io/litemesh/) · [GitHub](https://github.com/goncalorafaria/litemesh)

## Install

Use Python 3.12.

```sh
python -m pip install litemesh
```

## Upgrading from 0.1.1

This release removes `MeshEpisode` and `mesh.launch()`. Use `Mesh` directly for a single run. For a Verifiers task, use `async with env.create_mesh(task) as mesh`. Environments reuse clients and templates across runs.

## Try a local mesh

This example runs without a model or container.

```python
import asyncio

from litemesh import Mesh, Messaging


async def main():
    async with Mesh(plugins=[Messaging]) as mesh:
        await mesh.join("lead")
        await mesh.join("worker")
        await mesh.dispatch("worker", "message", {"to": "lead", "text": "Ready"})
        inbox = await mesh.dispatch("lead", "read_messages", {})
        print(inbox["messages"][0]["text"])


asyncio.run(main())
```

The package includes Verifiers environments for search, fixed terminal teams and role-specific spawning. Terminal environments require a compatible LiteRegistry Podman gateway. Use isolated infrastructure for executing model-generated commands.
