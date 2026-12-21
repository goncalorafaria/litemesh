"""One Podman reader per command. Teammates share its bounded unread buffer."""

import asyncio
from functools import lru_cache

from tokenizers import Tokenizer

from litemesh import Plugin, Watch, tool

from .command_store import CommandStore, MemoryCommands


@lru_cache(maxsize=2)
def load_tokenizer(path):
    return Tokenizer.from_file(path)


class Commands(Plugin):
    def __init__(
        self, terminal, tokenizer_path=None, *, store: CommandStore | None = None
    ):
        self.tokenizer = load_tokenizer(tokenizer_path) if tokenizer_path else None
        self.terminal = terminal
        self.store = MemoryCommands() if store is None else store
        self.readers = set()

    def watch_output(self, *, owner=None, command_id=None):
        return Watch("command_output", resource_id=command_id, sender=owner)

    def watch_finished(self, *, owner=None, command_id=None):
        return Watch("command_finished", resource_id=command_id, sender=owner)

    def watchers(self, *, owner=None, command_id=None):
        return (
            self.watch_output(owner=owner, command_id=command_id),
            self.watch_finished(owner=owner, command_id=command_id),
        )

    schema_package = __package__

    @tool
    async def bash_start(self, mesh, agent, command, timeout=None):
        name = agent.id
        options = {} if timeout is None else {"timeout": timeout}
        result = await self.terminal.client.start_command(
            name, command=command, **options
        )
        if result.get("started"):
            key = result["command_id"]
            await self.store.start(key, name)
            await mesh.store.set_pending(key, True)
            reader = asyncio.create_task(self.collect(mesh, key, name))
            self.readers.add(reader)
            reader.add_done_callback(self.readers.discard)
            await asyncio.sleep(0)
        return result

    @tool
    async def bash_read(self, mesh, agent, command_id, wait_ms=0):
        key = command_id
        name = agent.id
        batch = await self.store.read(key, wait_ms)
        if batch is None:
            return {"error": "Unknown command_id"}
        _, result = batch
        if not result.get("has_more"):
            await mesh.store.acknowledge(name, "command_output", key)
            if result.get("done"):
                await mesh.store.acknowledge(name, "command_finished", key)
        return result

    def count_output(self, counts, result):
        """Count produced characters across reads, even after agents drain the buffer."""
        for stream in ("stdout", "stderr"):
            text = result.get(stream) or ""
            counts["output_chars"] += len(text)
            if self.tokenizer and text:
                encoded = self.tokenizer.encode(text, add_special_tokens=False)
                counts["output_tokens"] = counts.get("output_tokens", 0) + len(
                    encoded.ids
                )

    async def read_stream(self, mesh, key, owner, counts):
        while True:
            result = await self.terminal.client.read_command(owner, key, wait_ms=1000)
            if result.get("error") and not result.get("done"):
                raise RuntimeError(result["error"])
            output = result.get("stdout") or result.get("stderr")
            if output or result.get("done"):
                await self.store.append(key, result)
            if output:
                self.count_output(counts, result)
                await mesh.publish("command_output", owner, key, **counts)
            if result.get("done") and not result.get("has_more"):
                break
        final = {"exit_code": result.get("exit_code")}
        if result.get("error"):
            final["error"] = result["error"]
        return final

    async def collect(self, mesh, key, owner):
        counts = {"command_id": key, "output_chars": 0}
        try:
            try:
                final = await self.read_stream(mesh, key, owner, counts)
            except Exception as error:  # noqa: BLE001 - re-raised by the next read
                await self.store.fail(key, error)
                final = {"error": str(error)}
            await mesh.publish(
                "command_finished",
                owner,
                key,
                supersedes="command_output",
                **counts,
                **final,
            )
        finally:
            await mesh.store.set_pending(key, False)

    async def close(self):
        for reader in self.readers:
            reader.cancel()
        await asyncio.gather(*self.readers, return_exceptions=True)
