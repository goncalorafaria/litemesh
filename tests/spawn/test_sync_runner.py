import asyncio
import json
from copy import deepcopy
from functools import partial

from tmax_async_spawn.direct_runner import DirectSpawnRunner, RunnerConfig

sync_config = partial(RunnerConfig, spawn_mode="sync", terminal_mode="bash")


def call(name, **arguments):
    return {
        "id": name + "-call",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def reply(*calls, content=None):
    return {
        "message": {"role": "assistant", "content": content, "tool_calls": list(calls)},
        "output_tokens": 1,
    }


class Model:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.inputs = []

    async def complete(self, messages, tools, remaining):
        self.inputs.append((deepcopy(messages), deepcopy(tools)))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class Terminal:
    def __init__(self):
        self.commands = []
        self.submissions = []
        self.files = {}
        self.block = None
        self.entered = None

    async def bash(self, command, timeout):
        self.commands.append(command)
        if self.entered is not None:
            self.entered.set()
        if self.block is not None:
            await self.block.wait()
        if command == "write result":
            self.files["result"] = "child change"
        return {"stdout": self.files.get("result", ""), "exit_code": 0}

    async def submit(self, summary):
        self.submissions.append(summary)


def test_shared_files_fresh_child_history_and_parent_only_grading():
    model = Model(
        [
            reply(call("spawn", instructions="Write the result file.")),
            reply(call("bash", command="write result")),
            reply(call("submit", summary="Changed result; verified it.")),
            reply(call("bash", command="read result")),
            reply(call("submit", summary="Task done.")),
        ]
    )
    terminal = Terminal()
    runner = DirectSpawnRunner(sync_config(model="fake"), model, terminal)
    result = asyncio.run(runner.run("Parent secret task context."))
    assert result["submitted"]
    assert terminal.commands == ["write result", "read result"]
    assert terminal.submissions == ["Task done."]
    assert [a.parent_id for a in runner.agents] == [None, "agent_1"]
    child_opening = model.inputs[1][0]
    assert len(child_opening) == 2
    assert child_opening[0]["role"] == "system"
    assert child_opening[1] == {"role": "user", "content": "Write the result file."}
    assert "Parent secret" not in json.dumps(child_opening)
    parent_result = json.loads(model.inputs[3][0][-1]["content"])
    assert parent_result["summary"] == "Changed result; verified it."
    assert parent_result["submitted"] is True
    assert {"spawn", "bash", "submit"} == {
        t["function"]["name"] for t in model.inputs[0][1]
    }
    assert {"bash", "submit"} == {t["function"]["name"] for t in model.inputs[1][1]}


async def blocking_scenario():
    terminal = Terminal()
    terminal.block = asyncio.Event()
    terminal.entered = asyncio.Event()
    model = Model(
        [
            reply(call("spawn", instructions="Run command.")),
            reply(call("bash", command="slow")),
            reply(call("submit", summary="Child done.")),
            reply(call("submit", summary="Parent done.")),
        ]
    )
    runner = DirectSpawnRunner(sync_config(model="fake"), model, terminal)
    task = asyncio.create_task(runner.run("Task"))
    try:
        await asyncio.wait_for(terminal.entered.wait(), 1)
        await asyncio.sleep(0)
        assert len(model.inputs) == 2  # Neither child nor parent can generate again.
        assert not task.done()
        assert terminal.submissions == []
    finally:
        terminal.block.set()
    await asyncio.wait_for(task, 1)
    assert terminal.submissions == ["Parent done."]


def test_spawn_and_bash_really_block():
    asyncio.run(blocking_scenario())


def test_child_prose_does_not_submit():
    model = Model(
        [
            reply(call("spawn", instructions="Work.")),
            reply(content="I am finished."),
            reply(call("submit", summary="Handled incomplete child myself.")),
        ]
    )
    terminal = Terminal()
    runner = DirectSpawnRunner(sync_config(model="fake"), model, terminal)
    asyncio.run(runner.run("Task"))
    report = json.loads(model.inputs[2][0][-1]["content"])
    assert report["status"] == "missing_submit"
    assert report["submitted"] is False
    assert terminal.submissions == ["Handled incomplete child myself."]


def test_failed_child_returns_error_to_parent():
    model = Model(
        [
            reply(call("spawn", instructions="Work.")),
            RuntimeError("server unavailable"),
            reply(call("submit", summary="Recovered without child.")),
        ]
    )
    runner = DirectSpawnRunner(sync_config(model="fake"), model, Terminal())
    asyncio.run(runner.run("Task"))
    report = json.loads(model.inputs[2][0][-1]["content"])
    assert report["status"] == "failed"
    assert "server unavailable" in report["summary"]


def test_no_execution_after_submit_in_same_response():
    terminal = Terminal()
    model = Model(
        [reply(call("submit", summary="Done"), call("bash", command="must not run"))]
    )
    runner = DirectSpawnRunner(sync_config(model="fake"), model, terminal)
    asyncio.run(runner.run("Task"))
    assert terminal.commands == []
    assert terminal.submissions == ["Done"]
    assert "error" in json.loads(runner.agents[0].messages[-1]["content"])


def test_total_agent_limit():
    model = Model(
        [
            reply(call("spawn", instructions="Work.")),
            reply(call("submit", summary="Done")),
        ]
    )
    runner = DirectSpawnRunner(sync_config(model="fake", max_agents=1), model, Terminal())
    asyncio.run(runner.run("Task"))
    assert len(runner.agents) == 1
    assert "allowance exhausted" in model.inputs[1][0][-1]["content"]


def test_prompt_file_override(tmp_path):
    prompt = tmp_path / "subagent.txt"
    prompt.write_text("Custom general environment instructions.")
    model = Model(
        [
            reply(call("spawn", instructions="Specific assignment.")),
            reply(call("submit", summary="Child done")),
            reply(call("submit", summary="Done")),
        ]
    )
    runner = DirectSpawnRunner(
        sync_config(model="fake", subagent_prompt_file=str(prompt)), model, Terminal()
    )
    asyncio.run(runner.run("Task"))
    assert model.inputs[1][0][0]["content"] == prompt.read_text()
    assert model.inputs[1][0][1]["content"] == "Specific assignment."


def test_budget_exhaustion_is_not_submission():
    model = Model([reply(call("bash", command="inspect"))])
    terminal = Terminal()
    runner = DirectSpawnRunner(
        sync_config(model="fake", max_output_tokens_per_agent=1), model, terminal
    )
    result = asyncio.run(runner.run("Task"))
    assert result["status"] == "budget_exhausted"
    assert terminal.submissions == []
