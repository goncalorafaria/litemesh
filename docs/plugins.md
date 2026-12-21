# Add a plugin

This example gives a team a shared note per author. A write returns a confirmation and publishes metadata so teammates can wait for a change. The note stays in the collection.

## 1. Define the handler

Save this as `notes.py`.

```python
from litemesh import Plugin, Watch, tool


class Notes(Plugin):
    def __init__(self, store):
        self.records = store.collection("notes")

    def watchers(self):
        return (Watch("note_saved"),)

    @tool
    async def save_note(self, mesh, agent, text):
        if not isinstance(text, str) or not text.strip():
            return {"error": "Provide a nonempty note"}
        await self.records.set(agent.id, text)
        await mesh.publish("note_saved", agent.id, agent.id, exclude_sender=True)
        return {"saved": True}
```

The [decorator](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/plugin.py) registers the method name. The dispatcher supplies the real caller. The handler argument named `mesh` receives the live `MeshEpisode`. Use `(self, agent, ...)` when the handler only needs identity, or `(self, mesh, agent, ...)` when it interacts with the mesh. Only model-supplied parameters belong in the JSON file.

## 2. Describe the call

Save this as `save_note.json` in the same directory.

```json
{
  "type": "function",
  "function": {
    "name": "save_note",
    "description": "Replace your shared note and notify teammates.",
    "parameters": {
      "type": "object",
      "properties": {"text": {"type": "string"}},
      "required": ["text"],
      "additionalProperties": false
    }
  }
}
```

Save this as `run.toml`. The group is the lowercase plugin class name. The key is the function name.

```toml
[tools.notes]
save_note = "save_note.json"
```

The [config reader](https://github.com/goncalorafaria/litemesh/blob/main/true-multiagent/src/run_config.py) resolves paths relative to the config file. Without an override, the loader uses `tools/<method>.json` inside the plugin's `schema_package`, which defaults to `litemesh`. Restart the process after editing cached files.

## 3. Bind and test

Save this as `demo.py` and run `python demo.py` from that directory with the project installed.

```python
import asyncio

from litemesh import MemoryStore, MeshEpisode, Role
from notes import Notes
from tmax_subagent_async.run_config import read_config


async def main():
    config = read_config("run.toml")
    store = MemoryStore()
    notes = Notes(store)
    author = Role(starting_messages=[], tools=[notes])
    reader = Role(starting_messages=[], watchers=notes.watchers())
    async with MeshEpisode(notes, store=store, tool_schemas=config["tools"]) as episode:
        await episode.add_agent(author.create("alice"))
        await episode.add_agent(reader.create("bob"))
        result = await episode.dispatch("alice", "save_note", {"text": "Tests passed"})
        assert result["saved"]
        event = await episode.dispatch("bob", "wait", {"events": ["note_saved"]})
        assert event["resource_id"] == "alice"
        print(await notes.records.get("alice"))


asyncio.run(main())
```

This tool-only test uses empty opening conversations. For inference, give each role a [starting conversation](first-mesh.md). Here Bob can observe the change and the host prints the stored value. To let Bob fetch the text himself, expose a read method or use [SharedLibrary](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/libraries/shared.py) for schema-validated writes and queries.

## Storage and privacy

Use `await collection.get(key)`, `set` and `delete` to stay portable across [backends](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/storage/collections.py). Local memory also supports `store.collection("notes")["alice"]`. For a shared LiteRegistry cache client, create a fresh `MemoryStore(storage=CacheStorage(client))` per rollout. The client is reusable. Each cache namespace is unique, and wait coordination remains local.

Use `mesh.publish` for shared metadata and `mesh.deliver` for private payloads, as [Messaging](https://github.com/goncalorafaria/litemesh/blob/main/litemesh/coop/messaging.py) does. Keep sensitive data out of event metadata because the recorder captures pushes.
