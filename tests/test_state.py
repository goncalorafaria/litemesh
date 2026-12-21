from types import SimpleNamespace
from unittest.mock import AsyncMock

from tmax_subagent_async.messaging import AgentInbox
from tmax_subagent_async.state import TeamMemberState, TeamState


def make_team():
    names = ["agent_1", "agent_2"]
    members = {
        name: TeamMemberState(
            name,
            name,
            AgentInbox(name, AsyncMock(), [peer for peer in names if peer != name]),
        )
        for name in names
    }
    return TeamState(members, SimpleNamespace())


def test_members_do_not_share_mutable_state():
    team = make_team()
    first, second = team.members.values()
    first.pending.append("result")
    first.wakeup.set()
    first.latency["model_calls"] += 1
    assert second.pending == []
    assert second.notifications == []
    assert not second.wakeup.is_set()
    assert second.latency["model_calls"] == 0
    assert first.take_pending() == ["result"]
    assert first.pending == []
    assert first.stack is not second.stack


def test_completion_wakes_only_live_recipient():
    team = make_team()
    first, second = team.members.values()
    first.status = "idle"
    second.status = "done"
    team.on_terminal_complete(first.name, {"completed": True})
    assert first.status == "ready"
    assert first.wakeup.is_set()
    assert first.pending == []
    assert first.notifications == [{"completed": True}]
    assert not second.wakeup.is_set()
    team.on_terminal_complete(second.name, {"completed": True})
    assert second.status == "done"
    assert second.pending == []
    assert second.notifications == []
    assert not second.wakeup.is_set()


def test_all_idle_releases_waiters_but_pending_work_keeps_team_alive():
    team = make_team()
    team.settle("agent_1", "idle")
    assert not team.quiescent.is_set()
    team.settle("agent_2", "done")
    assert team.quiescent.is_set()
    assert all(member.wakeup.is_set() for member in team.members.values())
    team.wake("agent_1")
    assert not team.quiescent.is_set()
    team.experiment.pending = lambda: True
    team.settle("agent_1", "idle")
    assert not team.quiescent.is_set()
