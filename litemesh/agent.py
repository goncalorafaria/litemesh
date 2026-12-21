"""Conversation, lifecycle and execution metrics for one rollout participant."""

import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .episode import Port


@dataclass
class Agent:
    """Execution state for one model participant in a rollout."""

    id: str
    starting_messages: list[dict]
    parent_id: str | None = None
    depth: int = 0
    slot: str | None = None
    messages: list[dict] = field(init=False)
    status: str = "running"
    summary: str | None = None
    output_tokens: int = 0
    turns: int = 0
    tool_calls: int = 0
    trace: Any = None
    latency: dict = field(
        default_factory=lambda: {
            "model_calls": 0,
            "model_segment_seconds": 0.0,
            "tool_execution_seconds": 0.0,
        }
    )

    port: "Port | None" = None

    def __post_init__(self):
        for index, message in enumerate(self.starting_messages):
            if message.get("role") not in {"system", "user", "assistant", "tool"}:
                raise ValueError("Unsupported role in chat template")
            if index and message["role"] == "system":
                raise ValueError("Use a single leading system message")
        self.messages = deepcopy(self.starting_messages)

    def register(self, port, parent):
        self.depth = parent.depth + 1 if parent else 0
        self.port = port

    def set_port(self, port):
        self.port = port

    def report(self):
        return {
            "agent_id": self.id,
            "status": self.status,
            "submitted": self.status == "submitted",
            "summary": self.summary,
        }

    def is_running(self):
        return self.status == "running"

    def team_submitted(self):
        return self.status == "team_submitted"

    def finish(self, status, summary=None):
        """Keep the first outcome if a teammate finishes while our turn is in flight."""
        if not self.is_running():
            return
        if status == "running":
            raise ValueError("Expected a terminal status")
        self.status = status
        self.summary = summary

    def submit(self, summary=None):
        self.finish("submitted", summary)

    def fail(self, error):
        self.finish("failed", f"{type(error).__name__}: {error}")

    def start_turn(self):
        self.turns += 1

    def count_tool_call(self):
        self.tool_calls += 1

    @contextmanager
    def time_model_call(self):
        """Time completed model calls separately from attempts charged by the ledger."""
        start = time.monotonic()
        yield
        self.latency["model_calls"] += 1
        self.latency["model_segment_seconds"] += time.monotonic() - start

    @contextmanager
    def time_tool_call(self):
        start = time.monotonic()
        yield
        self.latency["tool_execution_seconds"] += time.monotonic() - start

    def record_reply(self, message, output_tokens):
        self.messages.append(message)
        self.output_tokens += output_tokens

    def append_messages(self, messages):
        self.messages.extend(messages)

    def attach_trace(self, trace):
        self.trace = trace

    def update_from_trace(self, terminated):
        self.output_tokens = self.trace.num_output_tokens
        if terminated and self.is_running():
            self.finish(self.trace.stop_condition or "terminated")

    def record_trace_info(self, key, value):
        self.trace.info[key] = value

    def save_trace(self, budgets, trace_key, pending):
        if self.trace is None:
            return
        self.trace.info["budgets"] = budgets.snapshot(self.id)
        if trace_key:
            self.trace.info[trace_key] = {
                **self.report(),
                "parent_id": self.parent_id,
                "depth": self.depth,
                "turns": self.turns,
                "last_tools": [message.model_dump() for message in pending]
                if self.status in {"submitted", "team_submitted"}
                else [],
            }
