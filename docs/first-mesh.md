# Build a two-agent mesh

Run this Python example in an environment with the project installed. It exercises the same dispatcher as a model rollout. No inference endpoint, registry or container is needed.

The reviewer watches direct messages. The worker can send and read messages. Both agents use the same messaging plugin, so they share a delivery queue with separate inboxes.

```python
import asyncio

from litemesh import MemoryStore, MeshEpisode, Messaging, Role


async def main():
    store = MemoryStore()
    chat = Messaging(store)
    opening = [{"role": "user", "content": "{task}"}]
    reviewer = Role(starting_messages=opening, tools=[chat], watchers=[chat.watch_dm()])
    worker = Role(starting_messages=opening, tools=[chat])

    async with MeshEpisode(plugins=[chat], store=store) as episode:
        await episode.add_agent(reviewer.create("reviewer", task="Review the test results."))
        await episode.add_agent(worker.create("worker", task="Run the tests."))
        print(episode.describe())

        sent = await episode.dispatch("worker", "message", {
            "to": "reviewer", "text": "All 12 tests passed."
        })
        assert sent["sent"]

        wake = await episode.dispatch("reviewer", "wait", {
            "events": ["dm"], "timeout_seconds": 1
        })
        assert wake["reason"] == "inbox"
        assert wake["unread_by_sender"] == {"worker": 1}

        inbox = await episode.dispatch("reviewer", "read_messages", {})
        print(inbox["messages"][0]["text"])
        assert inbox["unread_by_sender"] == {}


asyncio.run(main())
```

The final line of output is `All 12 tests passed.` The message arrived before the wait began. The wait checks pending events first, so the reviewer returns immediately. Reading the inbox consumes the message.

## What the example creates

- A [Role](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/role.py) is a template. Each call to `create()` renders a fresh conversation and creates an [Agent](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/agent.py) with its own status, counters and port.
- A [Port](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/episode.py) lists the tools available to that agent. Here the reviewer also gets `wait` and `check_notifications` because its role supplies watchers. The worker has neither.
- The episode registers both agents and routes calls by agent ID. Inspect `episode.schemas("reviewer")` to see exactly what the model receives.
- The context manager closes the plugins and store. For a real rollout, [MeshEnv](rollouts.md) manages this scope.

Try changing the destination to `"all"` and replacing the reviewer's filter with `chat.watch_broadcast()`. Change the wait event to `"messaging_all"` as well. The unread count still identifies the worker.

## Opening conversations

Both `Role` and `Agent` require `starting_messages`. Put the full chat prefix in order, including any system instructions, examples, tool calls and replies. A system message must come first if present.

```python
from litemesh import Role

role = Role(starting_messages=[
    {"role": "system", "content": "You are {name}. Report to {parent_id}."},
    {"role": "user", "content": "{instructions}"},
])
```

For a spawned worker, call `role.create("worker", parent=leader, instructions=task_text)`. The role renders named fields in text once, so braces inside the supplied task remain literal. Each agent gets its own rendered opening. The direct chat adapter appends replies to `agent.messages`, leaving `agent.starting_messages` intact. Verifiers stores subsequent turns in its interaction trace.
