"""Mutable state owned by one member and one team rollout."""

from __future__ import annotations

import asyncio
import random
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Literal

import verifiers.v1 as vf

from .messaging import AgentInbox


@dataclass
class TeamMemberState:
    name: str
    slot: str
    inbox: AgentInbox
    status: Literal["ready", "running", "idle", "done"] = "ready"
    terminated: bool = False
    answer: str | None = None
    wait_requested: bool = False
    wakeup: asyncio.Event = field(default_factory=asyncio.Event)
    pending: list[vf.ToolMessage] = field(default_factory=list)
    notifications: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: int = 0
    native_calls: list[vf.ToolCall] = field(default_factory=list)
    sampling: Any = None
    sampling_rng: random.Random | None = None
    first_question: str | None = None
    interaction: Any = None
    trace: vf.Trace | None = None
    stack: AsyncExitStack = field(default_factory=AsyncExitStack)
    latency: dict[str, float] = field(
        default_factory=lambda: {
            "model_calls": 0,
            "model_segment_seconds": 0.0,
            "tool_execution_seconds": 0.0,
        }
    )

    @property
    def finished(self) -> bool:
        return self.terminated or self.answer is not None or self.status == "done"

    def take_pending(self):
        messages, self.pending = self.pending, []
        return messages


@dataclass
class TeamState:
    members: dict[str, TeamMemberState]
    experiment: Any
    events: list[dict] = field(default_factory=list)
    quiescent: asyncio.Event = field(default_factory=asyncio.Event)

    def wake(self, name):
        member = self.members[name]
        if not member.finished:
            member.status = "ready"
            self.quiescent.clear()
            member.wakeup.set()

    def settle(self, name, status):
        self.members[name].status = status
        pending_work = hasattr(self.experiment, "pending") and self.experiment.pending()
        if (
            all(member.status in ("idle", "done") for member in self.members.values())
            and not pending_work
        ):
            self.quiescent.set()
            for member in self.members.values():
                member.wakeup.set()

    def on_terminal_complete(self, recipient, event):
        member = self.members[recipient]
        self.events.append(
            {"event": "experiment_completed", "agent": recipient, **event}
        )
        if not member.finished:
            member.notifications.append(dict(event))
            self.wake(recipient)
        else:
            self.settle(recipient, member.status)
