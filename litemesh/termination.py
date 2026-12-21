"""Decide when a rollout ends, independently of grading and agent stop reasons."""

from dataclasses import dataclass
from typing import Protocol

from .agent import Agent


@dataclass(frozen=True)
class Outcome:
    satisfied: bool
    submitted_by: str | None = None


class Termination(Protocol):
    def evaluate(self, agents: dict[str, Agent]) -> Outcome | None:
        """Return None while more work is needed."""
        ...


class AllFinished:
    def evaluate(self, agents):
        if any(agent.is_running() for agent in agents.values()):
            return None
        return Outcome(True)


class AllSubmissions:
    def evaluate(self, agents):
        if any(agent.is_running() for agent in agents.values()):
            return None
        return Outcome(all(agent.status == "submitted" for agent in agents.values()))


class FirstSubmission:
    def evaluate(self, agents):
        for agent in agents.values():
            if agent.status == "submitted":
                return Outcome(True, agent.id)
        if any(agent.is_running() for agent in agents.values()):
            return None
        return Outcome(False)


@dataclass(frozen=True)
class LeaderSubmission:
    """The first registered agent leads unless an explicit ID is supplied."""

    leader_id: str | None = None

    def evaluate(self, agents):
        name = self.leader_id or next(iter(agents))
        if name not in agents:
            raise ValueError(f"Unknown leader: {name}")
        leader = agents[name]
        if leader.is_running():
            return None
        if leader.status == "submitted":
            return Outcome(True, name)
        return Outcome(False)
