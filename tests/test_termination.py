import asyncio
from unittest import IsolatedAsyncioTestCase

from tmax_async_spawn.direct_runner import DirectTurns

from litemesh import (
    AllFinished,
    AllSubmissions,
    FirstSubmission,
    LeaderSubmission,
    MemoryStore,
    MeshEpisode,
    Port,
    Role,
    Submissions,
)
from litemesh.coop import Spawn
from litemesh.runner import Runner


class ParentAndWorker:
    """The child submits after the initial agent has left the conversation."""

    def __init__(self, mesh):
        self.mesh = mesh

    async def complete(self, messages, tools, remaining):
        if messages[0]["content"] == "child":
            while "root" in await self.mesh.store.active_members():
                await asyncio.sleep(0)
            name, args = "submit", '{"answer":"child answer"}'
        elif len(messages) == 1:
            name, args = "spawn", '{"instructions":"child"}'
        else:
            name, args = "submit", '{"answer":"parent answer"}'
        call = {"id": name, "function": {"name": name, "arguments": args}}
        return {
            "output_tokens": 1,
            "message": {"role": "assistant", "tool_calls": [call]},
        }


class TerminationTests(IsolatedAsyncioTestCase):
    async def team(self, policy):
        store = MemoryStore()
        mesh = await MeshEpisode.fixed(
            [Port(name="alice"), Port(name="bob")],
            Submissions(store),
            store=store,
            termination=policy,
        )
        self.addAsyncCleanup(mesh.close)
        return mesh

    async def test_all_finished_accepts_prose_while_all_submissions_requires_answers(
        self,
    ):
        for policy, satisfied in [(AllFinished(), True), (AllSubmissions(), False)]:
            mesh = await self.team(policy)
            mesh.agents["alice"].finish("missing_submit")
            await mesh.finish("alice")
            self.assertIsNone(mesh.outcome)
            await mesh.dispatch("bob", "submit", {"answer": "ok"})
            self.assertIs(mesh.outcome.satisfied, satisfied)
            self.assertEqual(mesh.agents["alice"].status, "missing_submit")
            self.assertEqual(mesh.agents["bob"].status, "submitted")

    async def test_first_submission_seals_once_and_rejects_late_work(self):
        mesh = await self.team(FirstSubmission())
        await mesh.dispatch("alice", "submit", {"answer": ""})
        self.assertIsNone(mesh.outcome)
        results = await asyncio.gather(
            mesh.dispatch("bob", "submit", {"answer": "B"}),
            mesh.dispatch("alice", "submit", {"answer": "A"}),
        )
        self.assertEqual(sum(bool(r.get("accepted")) for r in results), 1)
        self.assertEqual(mesh.outcome.submitted_by, "bob")
        self.assertTrue(mesh.agents["alice"].team_submitted())
        with self.assertRaisesRegex(ValueError, "ended"):
            await mesh.join("late")
        await mesh.finish("bob")
        ends = [e for e in mesh.recorder.snapshot() if e["event"] == "rollout_ended"]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["policy"], "FirstSubmission")

    async def test_named_leader_is_the_only_deciding_submission(self):
        mesh = await self.team(LeaderSubmission("bob"))
        await mesh.dispatch("alice", "submit", {"answer": "draft"})
        self.assertIsNone(mesh.outcome)
        await mesh.dispatch("bob", "submit", {"answer": "final"})
        self.assertTrue(mesh.outcome.satisfied)
        self.assertEqual(mesh.outcome.submitted_by, "bob")

    async def test_no_submission_ends_without_claiming_success(self):
        for policy in [LeaderSubmission(), FirstSubmission(), AllSubmissions()]:
            mesh = await self.team(policy)
            await mesh.finish("alice")
            if isinstance(policy, LeaderSubmission):
                self.assertEqual(mesh.agents["bob"].status, "cancelled")
            else:
                self.assertIsNone(mesh.outcome)
                await mesh.finish("bob")
            self.assertFalse(mesh.outcome.satisfied)
            self.assertIsNone(mesh.outcome.submitted_by)

    async def test_all_finished_and_all_submissions_include_late_workers(self):
        for policy in [AllFinished(), AllSubmissions()]:
            store = MemoryStore()
            submit = Submissions(store)
            child = Role(
                starting_messages=[{"role": "user", "content": "{instructions}"}],
                tools=[submit],
            )
            spawn = Spawn(child, max_agents=2, max_depth=1)
            parent = Role(
                starting_messages=[{"role": "user", "content": "parent"}],
                tools=[spawn, submit],
            )
            async with MeshEpisode(
                spawn, submit, store=store, termination=policy
            ) as mesh:
                root = await mesh.add_agent(parent.create("root"))
                runner = Runner(mesh, DirectTurns(ParentAndWorker(mesh)))
                await asyncio.wait_for(runner.run([root]), 2)
                self.assertEqual(len(submit.answers), 2)
                self.assertTrue(mesh.outcome.satisfied)
                self.assertFalse(mesh.active_agents())
