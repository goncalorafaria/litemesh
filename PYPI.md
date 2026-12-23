# LiteMesh

Build multi-agent harnesses for inference, evaluation and training. Define roles, give agents tools and event subscriptions, then run independent episodes with shared clients.

[Documentation](https://goncalorafaria.github.io/litemesh/) · [GitHub](https://github.com/goncalorafaria/litemesh)

## Install

Use Python 3.12.

```sh
python -m pip install litemesh
```

## Agent registration

Use `mesh.add_agent(role.create(name, ...))` to register each participant. Choose the tools and watchers on the role. For a Verifiers task, use `async with env.create_mesh(task) as mesh`. Environments reuse clients and templates across runs.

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

The package includes Verifiers environments for search, fixed terminal teams and role-specific spawning. Terminal environments require a compatible LiteRegistry Podman gateway. Use isolated infrastructure for executing model-generated commands.
