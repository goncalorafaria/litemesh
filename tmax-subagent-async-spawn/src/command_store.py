"""Per-rollout command buffers with a shared read cursor per command."""

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol


class CommandStore(Protocol):
    async def start(self, key: str, owner: str) -> None: ...
    async def append(self, key: str, result: dict) -> None: ...
    async def fail(self, key: str, error: Exception) -> None: ...
    async def read(self, key: str, wait_ms: int) -> tuple[str, dict] | None:
        """Return owner and next batch, or None for an unknown command."""
        ...

    async def unread(self, owner: str) -> list[str]: ...


@dataclass
class Command:
    owner: str
    batches: deque = field(default_factory=deque)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    final: dict | None = None
    error: Exception | None = None
    dropped: int = 0
    buffered: int = 0

    def append(self, result):
        size = len(result.get("stdout", "")) + len(result.get("stderr", ""))
        self.buffered += size
        self.batches.append((result, size))
        while self.buffered > 1048576 and len(self.batches) > 1:
            _, lost = self.batches.popleft()
            self.buffered -= lost
            self.dropped += lost
        if result.get("done") and not result.get("has_more"):
            self.final = dict(result, stdout="", stderr="")
        self.ready.set()

    async def read(self, key, wait_ms):
        if type(wait_ms) is not int or not 0 <= wait_ms <= 1000:
            raise ValueError("wait_ms must be between 0 and 1000")
        if wait_ms and not self.ready.is_set():
            try:
                await asyncio.wait_for(self.ready.wait(), wait_ms / 1000)
            except TimeoutError:
                pass
        if self.batches:
            result, size = self.batches.popleft()
            self.buffered -= size
            if self.dropped:
                result = dict(
                    result, output_truncated=True, dropped_output_chars=self.dropped
                )
                self.dropped = 0
            if not self.batches and not self.final and not self.error:
                self.ready.clear()
            return dict(
                result, has_more=bool(self.batches) or result.get("has_more", False)
            )
        if self.error:
            raise self.error
        return self.final or {
            "command_id": key,
            "stdout": "",
            "stderr": "",
            "running": True,
            "done": False,
            "has_more": False,
        }


class MemoryCommands:
    def __init__(self):
        self.commands = {}

    async def start(self, key, owner):
        self.commands[key] = Command(owner)

    async def append(self, key, result):
        self.commands[key].append(result)

    async def fail(self, key, error):
        cmd = self.commands[key]
        cmd.error = error
        cmd.ready.set()

    async def read(self, key, wait_ms):
        cmd = self.commands.get(key)
        if cmd is None:
            return None
        return cmd.owner, await cmd.read(key, wait_ms)

    async def unread(self, name):
        return [
            key
            for key, cmd in self.commands.items()
            if cmd.owner == name and (cmd.batches or not cmd.final)
        ]
