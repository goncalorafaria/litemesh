"""One rollout ledger for model turns, output tokens, tools, wall time and compute."""

import asyncio
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Literal


@dataclass
class Budget:
    limit: int | float
    tools: tuple[str, ...] = ()
    scope: Literal["agent", "rollout"] = "rollout"
    warn_at: int | float = 0
    resource: Literal["tools", "turns", "output_tokens", "seconds", "compute"] = "tools"
    costs: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.calls = Counter()
        if self.scope not in ("agent", "rollout"):
            raise ValueError("scope must be agent or rollout")
        if self.resource not in (
            "tools",
            "turns",
            "output_tokens",
            "seconds",
            "compute",
        ):
            raise ValueError("Unknown budget resource")
        for value in (self.limit, self.warn_at):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(
                    "Budget limits and warning thresholds must be finite and nonnegative"
                )
            if self.resource != "seconds" and type(value) is not int:
                raise ValueError("Only seconds accept fractional limits")
        if self.tools and self.resource != "tools":
            raise ValueError("Tool filters only apply to tool budgets")
        if isinstance(self.tools, str) or any(
            not isinstance(t, str) or not t.strip() for t in self.tools
        ):
            raise ValueError("Expected a sequence of tool names")
        if bool(self.costs) != (self.resource == "compute"):
            raise ValueError("Only compute budgets require costs")
        if any(
            not key or type(cost) is not int or cost <= 0
            for key, cost in self.costs.items()
        ):
            raise ValueError("Compute costs must be positive integers")

    def remaining(self, agent):
        used = self.calls[agent] if self.scope == "agent" else self.calls.total()
        return self.limit - used

    def cost(self, tool):
        if self.resource == "compute":
            return self.costs.get("model" if tool is None else tool, 0)
        if tool is None:
            return int(self.resource == "turns")
        return int(self.resource == "tools" and (not self.tools or tool in self.tools))


# Keep the original tool-budget constructor available to existing configurations.
ToolBudget = Budget


class BudgetExhausted(Exception):
    pass


class BudgetLedger:
    def __init__(self, rules=None, *, recorder=None):
        self.recorder = recorder
        self.rules = {key: replace(rule) for key, rule in (rules or {}).items()}
        self.started = None
        self.starts = {}
        self.finished = {}
        self.reserved = 0
        self.settled = asyncio.Event()

    def __getitem__(self, key):
        return self.rules[key]

    def configure(self, config):
        """Existing per-agent limits are also ledger rules."""
        try:
            limits = {
                "turns": config.max_turns_per_agent,
                "tools": config.max_tool_calls,
                "output_tokens": config.max_output_tokens_per_agent,
            }
        except AttributeError as error:
            raise TypeError(
                f"Budget config is missing {error.name}. Set it to None for no limit."
            ) from error
        for resource, limit in limits.items():
            if limit is not None:
                label = f"per_agent_{resource}"
                if label in self.rules:
                    raise ValueError(f"Reserved budget name: {label}")
                self.rules[label] = Budget(limit, scope="agent", resource=resource)

    def start(self, name):
        now = time.monotonic()
        if self.started is None:
            self.started = now
        self.starts.setdefault(name, now)

    def remaining(self, rule, name):
        if rule.resource != "seconds":
            return rule.remaining(name)
        start = self.starts.get(name) if rule.scope == "agent" else self.started
        if start is None:
            return rule.limit
        end = (
            self.finished.get(name, time.monotonic())
            if rule.scope == "agent"
            else time.monotonic()
        )
        return rule.limit - (end - start)

    def snapshot(self, name):
        return {
            label: {
                "resource": rule.resource,
                "scope": rule.scope,
                "limit": rule.limit,
                "remaining": max(0, self.remaining(rule, name)),
            }
            for label, rule in self.rules.items()
        }

    @asynccontextmanager
    async def track(self, agent):
        try:
            async with self.deadline(agent.id):
                yield
        except BudgetExhausted as error:
            agent.finish("budget_exhausted", str(error))
        finally:
            self.finished[agent.id] = time.monotonic()

    @asynccontextmanager
    async def deadline(self, name):
        self.start(name)
        seconds = min(
            (
                self.remaining(rule, name)
                for rule in self.rules.values()
                if rule.resource == "seconds"
            ),
            default=None,
        )
        if seconds is not None and seconds <= 0:
            raise BudgetExhausted("Time budget exhausted")
        timer = asyncio.timeout(seconds)
        try:
            async with timer:
                yield
        except TimeoutError:
            if not timer.expired():
                raise
            raise BudgetExhausted("Time budget exhausted") from None

    def charge(self, name, tool=None):
        # Check all overlapping allowances before spending any. No await here.
        charges = []
        for label, rule in self.rules.items():
            cost = rule.cost(tool)
            if not cost:
                continue
            if rule.remaining(name) < cost:
                raise BudgetExhausted(f"{label} budget exhausted ({rule.scope})")
            charges.append((rule, cost))
        for rule, cost in charges:
            rule.calls[name] += cost

    def warnings(self, name, tool):
        result = []
        for label, rule in self.rules.items():
            if rule.resource == "tools" and not rule.cost(tool):
                continue
            left = self.remaining(rule, name)
            if left > rule.warn_at:
                continue
            unit = rule.resource
            if unit == "tools":
                unit = "call" if left == 1 else "calls"
            result.append(
                f"{label} budget ({rule.scope}): {max(0, left):g} {unit} remaining."
            )
        return " ".join(result)

    async def execute(self, mesh, source, name, tool, args):
        invalid = source.input_error(tool, args)
        if invalid:
            return {"error": invalid}
        try:
            async with self.deadline(name):
                self.charge(name, tool)
                mesh.agents[name].count_tool_call()
                warning = self.warnings(name, tool)
                result = await source.dispatch(mesh, name, tool, args)
        except BudgetExhausted as error:
            return {"error": str(error)}
        return {**result, "budget_warning": warning} if warning else result

    async def reserve_tokens(self, name, rules, participants):
        # A pending request may return unused capacity. Wait for settlement
        # instead of marking another agent exhausted while tokens are in flight.
        if not rules:
            self.charge(name)
            return None
        while True:
            allowance = min(rule.remaining(name) for rule in rules)
            if allowance <= 0:
                raise BudgetExhausted("Output token budget exhausted")
            for rule in rules:
                if rule.scope == "rollout":
                    allowance = min(
                        allowance,
                        rule.remaining(name) - self.reserved,
                        max(1, rule.limit // participants),
                    )
            if allowance > 0:
                self.charge(name)
                self.reserved += allowance
                return allowance
            self.settled.clear()
            await self.settled.wait()

    async def turn(self, agent, model, connection, pending, participants):
        rules = [
            rule for rule in self.rules.values() if rule.resource == "output_tokens"
        ]
        before = agent.output_tokens
        allowance = await self.reserve_tokens(agent.id, rules, participants)
        agent.start_turn()
        if self.recorder is not None:
            self.recorder.record("model_started", agent=agent.id, turn=agent.turns)
        try:
            calls = await model.turn(agent, connection, pending, allowance)
        finally:
            used = agent.output_tokens - before
            for rule in rules:
                rule.calls[agent.id] += used
            self.reserved -= allowance or 0
            self.settled.set()
            if self.recorder is not None:
                self.recorder.record(
                    "model_finished",
                    agent=agent.id,
                    turn=agent.turns,
                    output_tokens=used,
                )
        if used < 0 or (allowance is not None and used > allowance):
            raise RuntimeError(
                "Model reported token usage outside its reserved allowance"
            )
        return calls
