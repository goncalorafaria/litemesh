# Events, waits and notifications

A tool returns a result to its caller. It can also publish an event that other plugins or agents observe. For example, sending a DM returns `sent` to the sender, puts the text in the recipient's inbox and pushes metadata identifying the sender.

## Who sees an event?

A [Watch](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/watchers.py) matches an event type and optionally a sender or resource ID. Plugins offer constructors such as `chat.watch_dm(sender="lead")`. The harness passes these filters to consumers when building each port.

| Consumer | Effect of a match |
| --- | --- |
| `Wait` | Wakes a parked agent whose current wait includes that event |
| `Notifications` | Includes a summary or event metadata in the agent's next tool result |
| A plugin with `subscriptions` | Runs its `on_event(mesh, event)` handler, which may publish another event |

For example, a reviewer can see all broadcasts but wake only for direct messages from the lead.

```python
from litemesh import Port, Notifications, Wait

direct = chat.watch_dm(sender="lead")
port = Port(tools=[
    chat,
    Wait([direct]),
    Notifications([direct, chat.watch_broadcast()]),
])
```

A wait can narrow the configured filters. It cannot expand them. A watcher controls visibility and wake-ups. Access to the underlying read tool is a separate port decision.

## Follow one streaming command

1. The caller invokes `bash_start`. [Commands](https://github.com/goncalorafaria/litemesh/blob/main/tmax-subagent-async-spawn/src/commands.py) returns a command ID, marks pending work and starts a background reader.
2. The reader appends output to a shared buffer and publishes `command_output` with the command ID, owner and cumulative character count. Token counts are included when a tokenizer is configured.
3. A matching wait can return on the first output. To wait only for completion, request `events=["command_finished"]` with the command ID as `resource_id`.
4. Completion publishes `command_finished` with the exit status and final counts. It supersedes progress for subscribers watching both events.
5. `bash_read` consumes buffered output. Teammates who know the ID can read from the same buffer. Agree on one reader when multiple agents need the output.

The terminal meshes subscribe each agent to its own commands by default. The [streaming trace](https://github.com/goncalorafaria/litemesh/blob/main/tests/rollouts/streaming.json) shows the sequence.

## Delivery and acknowledgment

[Dispatcher](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/dispatcher.py) drains pushes in rounds. If a handler publishes a second event, the dispatcher finishes the current round first. Background producers start their own queue. Guardrails stop feedback loops after 128 rounds or more than 4,096 queued follow-ups.

[MeshEpisode.tool_result](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/episode.py) attaches updates to the direct result. Events never insert a user message. `check_notifications` acknowledges matching transient notices. Private messages and child reports stay queued until `read_messages` or `read_submissions` drains them.

## If an agent seems stuck

- Inspect `episode.describe()` for the agent's tools and filters. Check the event type, sender and resource ID against `episode.recorder.snapshot()`.
- A wait defaults to 60 seconds and accepts 0–300 seconds. A pending matching event returns immediately. A timeout ends the wait only.
- When every live agent waits and there is no pending background work or active external wait, [MemoryStore](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/storage/memory.py) wakes the leader with `all_waiting`. If the leader has left, it wakes the first remaining ID in sorted order. See the [deadlock trace](https://github.com/goncalorafaria/litemesh/blob/main/tests/rollouts/all_waiting.json).
