"""Check the native env boundary, independent continuations and call-budget control."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import verifiers.v1 as vf


@dataclass(frozen=True)
class Context:
    sampling: object
    client: object = None


class Trace:
    def __init__(self, name):
        self.agent = SimpleNamespace(name=name)
        self.id = name
        self.info, self.rewards, self.metrics = ({}, {}, {})
        self.num_output_tokens = 0

    def record_reward(self, name, value):
        self.rewards[name] = value

    def record_metric(self, name, value):
        self.metrics[name] = value


class Agent:
    def __init__(self, name, sampling, reply):
        self.ctx = Context(sampling)
        self.trace, self.reply = (Trace(name), reply)
        self.calls = []

    @asynccontextmanager
    async def interaction(self, task):
        self.task = task
        yield self

    async def turn(self, prompt):
        self.calls.append((prompt, self.ctx.sampling.max_tokens))
        self.trace.num_output_tokens += 1
        reply = await self.reply(self, prompt)
        if isinstance(reply, vf.Segment):
            return reply
        return SimpleNamespace(terminated=False, last_reply=reply)


class Board:
    session_id = "test"

    def __init__(self):
        self.read_started, self.sent = (asyncio.Event(), asyncio.Event())
        self.reads = {}

    async def send(self, *args, **kwargs):
        self.sent.set()

    async def unread_counts(self, name):
        return {}

    async def close(self):
        pass

    async def unread(self, name, **kwargs):
        self.reads[name] = self.reads.get(name, 0) + 1
        if name == "agent_1":
            self.read_started.set()
            await self.sent.wait()
        return []
