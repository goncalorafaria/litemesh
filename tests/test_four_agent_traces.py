"""Generate inspectable, offline traces by executing the real coordination tools."""

import asyncio
import json
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from agent_search.environment import search_team
from roster import fixed_mesh
from tmax_async_spawn.direct_runner import DirectSpawnRunner, RunnerConfig

from litemesh import MemoryStore, Messaging, Port, Tool, Watch

ROOT = Path(__file__).parent / "rollouts"
NAMES = ["agent_19", "agent_27", "agent_33", "agent_64"]


class Trace:
    """Record when calls start and return, including calls blocked on another agent."""

    def __init__(self, team):
        self.team = team
        self.events = []

    async def call(self, seat, tool, **args):
        name = NAMES[seat]
        start = len(self.events)
        self.events.append({"call": start, "agent": name, "tool": tool, "args": args})
        result = await self.team.dispatch(name, tool, args)
        self.events.append({"reply": start, "agent": name, "result": result})
        return result


class ScriptedTerminal:
    """Release each output chunk only when the model asks to wait for it."""

    def __init__(self):
        self.client = self
        self.chunks = asyncio.Queue()
        self.graded = False

    async def start_command(self, owner, command, timeout=60):
        return {"started": True, "command_id": "build"}

    async def read_command(self, owner, command_id, wait_ms):
        return {"command_id": command_id, **await self.chunks.get()}

    async def submit(self, summary):
        self.graded = True


class ScriptedModel:
    def __init__(self, terminal):
        self.terminal = terminal
        self.scripts = {
            "Coordinate the build": [
                ("spawn", {"instructions": "Build"}),
                ("spawn", {"instructions": "Review"}),
                ("spawn", {"instructions": "Document"}),
                ("wait", {"events": ["submission"], "sender": "agent_2"}),
                ("read_messages", {}),
                ("read_submissions", {}),
                ("submit", {"summary": "Build, review and documentation complete."}),
            ],
            "Build": [
                ("bash_start", {"command": "make test"}),
                ("wait", {"events": ["command_output"], "resource_id": "build"}),
                ("bash_read", {"command_id": "build"}),
                ("wait", {"events": ["command_finished"], "resource_id": "build"}),
                ("bash_read", {"command_id": "build"}),
                ("message", {"to": "agent_1", "text": "Tests passed."}),
                ("submit", {"summary": "Exit code 0."}),
            ],
            "Review": [("submit", {"summary": "Reviewed the Makefile."})],
            "Document": [("submit", {"summary": "Updated the test instructions."})],
        }

    async def complete(self, messages, tools, remaining):
        task = messages[1]["content"]
        step = sum(m["role"] == "tool" for m in messages)
        tool, args = self.scripts[task][step]
        assert tool in {schema["function"]["name"] for schema in tools}
        if task == "Build" and tool == "wait":
            if args["events"] == ["command_output"]:
                await self.terminal.chunks.put({"stdout": "building\n", "done": False})
            else:
                await self.terminal.chunks.put(
                    {"stderr": "ok\n", "done": True, "exit_code": 0}
                )
        call = {
            "id": f"{task}-{step}",
            "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args)},
        }
        return {
            "output_tokens": 1,
            "message": {"role": "assistant", "tool_calls": [call]},
        }


async def streaming():
    terminal = ScriptedTerminal()
    runner = DirectSpawnRunner(
        RunnerConfig(model="scripted", max_agents=4), ScriptedModel(terminal), terminal
    )
    result = await runner.run("Coordinate the build")
    assert terminal.graded and result["submitted"]
    return runner.snapshot()["agents"]


async def research():
    client = AsyncMock()
    client.execute.return_value = {
        "data": {"results": [{"url": "https://example.test", "title": "Launch"}]}
    }
    storage = MemoryStore()
    await storage.collection("web_assets").set(
        "https://example.test", "Launch date: 12 June."
    )
    with (
        patch("agent_search.clients.SearchClient", return_value=client),
        patch("agent_search.clients.TerminalExecutionClient") as shell,
    ):
        shell.return_value.server_url = "http://unused/terminal"
        shell.return_value.timeout = 10
        shell.return_value.max_retries = 1
        shell.return_value.execute = AsyncMock(
            return_value={"stdout": "Launch date: 12 June.", "success": True}
        )
        team = await search_team(
            {"search_gateway_url": "http://unused"}, NAMES, store=storage
        )
    trace = Trace(team)
    try:
        await trace.call(0, "search", query="launch date")
        await trace.call(1, "webterminal", command="browse https://example.test")
        waiting = asyncio.create_task(
            trace.call(3, "wait", events=["evidence_published"], sender=NAMES[2])
        )
        await asyncio.sleep(0)
        await trace.call(
            2,
            "publish_evidence",
            url="https://example.test",
            claim="June launch",
            quote="12 June",
        )
        await waiting
        await trace.call(3, "evidence_library")
        await trace.call(0, "submit", answer="12 June (private draft)")
        await trace.call(3, "wait", events=["peer_submitted"], sender=NAMES[0])
        await trace.call(3, "check_notifications")
        for seat in (1, 2, 3):
            await trace.call(seat, "submit", answer="12 June")
        return trace.events
    finally:
        await trace.team.store.close()


async def all_waiting():
    storage = MemoryStore()
    messaging = Messaging(storage)
    agents = [Port(messaging.watchers(), name) for name in NAMES]
    trace = Trace(await fixed_mesh(agents, messaging, store=storage))
    try:
        async with asyncio.TaskGroup() as group:
            waits = [
                group.create_task(trace.call(i, "wait", events=["messaging_all"]))
                for i in range(4)
            ]
            await waits[0]
            await trace.call(
                0, "message", to="all", text="Unblocked. Continue independent checks."
            )
        for seat in (1, 2, 3):
            await trace.call(seat, "read_messages")
        return trace.events
    finally:
        await trace.team.store.close()


class Reviews(Tool):
    """A tool defined only in this test. Its private notes never enter notifications."""

    def watchers(self):
        return (self.watch_ready(),)

    def watch_ready(self):
        return Watch("review_ready")

    def get_tool_names(self):
        return ("request_review", "read_reviews")

    def tools(self):
        return [
            {
                "type": "function",
                "function": {"name": name, "parameters": {"type": "object"}},
            }
            for name in self.get_tool_names()
        ]

    def summarize(self, events):
        return {"pending_reviews": [event["resource_id"] for event in events]}

    async def dispatch(self, team, name, tool, args):
        if tool == "read_reviews":
            return {"reviews": await team.store.drain("reviews", name)}
        event = {"event": "review_ready", "from": name, "resource_id": args["file"]}
        await team.deliver("reviews", {args["to"]}, event, {"notes": args["notes"]})
        return {"queued": True}


async def reviews():
    tool = Reviews()
    agents = [Port([tool.watch_ready()], name) for name in NAMES]
    trace = Trace(await fixed_mesh(agents, tool))
    try:
        waiting = asyncio.create_task(
            trace.call(0, "wait", events=["review_ready"], resource_id="api.py")
        )
        await asyncio.sleep(0)
        await trace.call(
            1, "request_review", to=NAMES[0], file="tests.py", notes="Check coverage"
        )
        await asyncio.sleep(0)
        assert not waiting.done()
        await trace.call(
            2, "request_review", to=NAMES[0], file="api.py", notes="Private API review"
        )
        await waiting
        await trace.call(3, "check_notifications")
        await trace.call(0, "check_notifications")
        await trace.call(0, "read_reviews")
        await trace.call(0, "check_notifications")
        return trace.events
    finally:
        await trace.team.store.close()


SCENARIOS = {
    "streaming": streaming,
    "research": research,
    "all_waiting": all_waiting,
    "reviews": reviews,
}


def responses(events, tool):
    ids = {e["call"] for e in events if e.get("tool") == tool}
    return [e["result"] for e in events if e.get("reply") in ids]


class TraceTests(IsolatedAsyncioTestCase):
    async def replay(self, name):
        trace = await asyncio.wait_for(SCENARIOS[name](), 3)
        self.assertEqual(trace, json.loads((ROOT / f"{name}.json").read_text()))
        return trace

    async def test_streaming(self):
        agents = await self.replay("streaming")
        self.assertEqual(len(agents), 4)
        self.assertTrue(all(a["submitted"] for a in agents))
        leader, builder = agents[:2]
        results = [
            json.loads(m["content"]) for m in builder["messages"] if m["role"] == "tool"
        ]
        self.assertEqual(results[1]["notifications"][0]["output_chars"], 9)
        self.assertEqual(results[2]["stdout"], "building\n")
        self.assertNotIn("notifications", results[2])
        self.assertEqual(results[3]["notifications"][0]["output_chars"], 12)
        self.assertEqual(results[3]["notifications"][0]["exit_code"], 0)
        self.assertEqual(results[4]["stderr"], "ok\n")
        reports = [
            json.loads(m["content"]) for m in leader["messages"] if m["role"] == "tool"
        ]
        self.assertEqual(reports[3]["unread_submissions"], 3)
        self.assertEqual(len(reports[5]["submissions"]), 3)
        self.assertEqual(reports[3]["unread_by_sender"], {"agent_2": 1})

    async def test_research(self):
        events = await self.replay("research")
        evidence, answer = responses(events, "wait")
        self.assertEqual(evidence["reason"], "evidence_published")
        self.assertEqual(answer["reason"], "peer_submitted")
        self.assertNotIn("private draft", json.dumps(answer))
        self.assertTrue(
            responses(events, "evidence_library")[0]["evidence"][0]["quote_verified"]
        )

    async def test_deadlock(self):
        events = await self.replay("all_waiting")
        self.assertEqual(
            [r["reason"] for r in responses(events, "wait")],
            ["all_waiting", "inbox", "inbox", "inbox"],
        )
        self.assertTrue(
            all(len(r["messages"]) == 1 for r in responses(events, "read_messages"))
        )

    async def test_custom_queue(self):
        events = await self.replay("reviews")
        self.assertEqual(
            responses(events, "check_notifications"),
            [
                {"pending_reviews": []},
                {"pending_reviews": ["tests.py", "api.py"]},
                {"pending_reviews": []},
            ],
        )
        self.assertNotIn("Private API review", json.dumps(responses(events, "wait")))
        self.assertEqual(len(responses(events, "read_reviews")[0]["reviews"]), 2)


async def generate():
    for name, scenario in SCENARIOS.items():
        trace = await asyncio.wait_for(scenario(), 3)
        (ROOT / f"{name}.json").write_text(
            json.dumps(trace, indent=2, ensure_ascii=False) + "\n"
        )


if __name__ == "__main__":
    asyncio.run(generate())
