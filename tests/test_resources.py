"""Resource packaging, prompt rendering, and import-boundary regressions."""

import ast
import json
from pathlib import Path

import tmax_subagent_async
from tmax_subagent_async.basic_inference_demo import prepare
from tmax_subagent_async.environments.terminal_streaming import StreamingTerminalEpisode
from tmax_subagent_async.resources import load_prompt, load_tool, render_prompt

ROOT = Path(tmax_subagent_async.__file__).parent


def test_prompts_render_without_reformatting_user_content():
    question = 'Fix this JSON: {"value": 1}'
    assert (
        render_prompt("initial_question", question=question, observation="{}")
        == question + "\nInitial observation: {}"
    )
    system = render_prompt(
        "agent_system",
        collaboration="Team",
        terminal="Terminal",
        name="agent_1",
        partners="agent_2",
        max_output_tokens_per_agent=64,
        context_tokens=128,
    )
    assert "Your name: agent_1." in system
    assert "generation allowance is 64 tokens" in system
    assert load_prompt("harness_directives")


def test_tool_schemas_are_complete_and_not_shared():
    expected = {
        "bash",
        "submit",
        "bash_start",
        "bash_read",
        "message",
        "read_messages",
        "check_notifications",
        "wait",
    }
    assert {path.stem for path in (ROOT / "tools").glob("*.json")} == expected
    for name in expected:
        schema = load_tool(name)
        assert schema["function"]["name"] == name
        assert schema["function"]["description"]
        assert schema["function"]["parameters"]["type"] == "object"
    load_tool("wait")["function"]["description"] = "mutated"
    assert load_tool("wait")["function"]["description"] != "mutated"


def test_smoke_scenario_is_not_injected():
    ordinary = StreamingTerminalEpisode({}).system_prompt()
    old_flag = StreamingTerminalEpisode({"streaming_smoke": True}).system_prompt()
    assert ordinary == old_flag
    assert "Pilot protocol" not in ordinary
    assert "sleep 5" not in ordinary


def test_runtime_has_no_function_local_or_dynamic_imports():
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert not any(
                    isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    for child in ast.walk(node)
                    if child is not node
                ), path
                assert not any(
                    isinstance(child, (ast.Import, ast.ImportFrom))
                    for child in ast.walk(node)
                ), path
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"import_module", "__import__"}, path


def test_external_prompt_change_changes_resume_identity(tmp_path):
    source = tmp_path / "tasks.jsonl"
    source.write_text(
        json.dumps(
            {
                "task_id": "test",
                "user_question": "Fix it",
                "sources": [{"archive_path": "tasks.zip", "archive_sha256": "hash"}],
                "tmax_link": {"container_image": "example/task:1"},
            }
        )
        + "\n"
    )
    catalog = tmp_path / "catalog.jsonl"
    hint = json.loads(
        (ROOT / "organization-strategies.jsonl").read_text().splitlines()[0]
    )
    hint["prompt_file"] = "leader.txt"
    catalog.write_text(json.dumps(hint) + "\n")
    prompt = tmp_path / "leader.txt"
    prompt.write_text("Leader assigns work.")
    config = dict(
        input_path=str(source),
        organization_catalog=str(catalog),
        concurrency=1,
        max_rows=1,
        output_tokens=64,
        context_tokens=128,
    )
    rows, before = prepare(config)
    assert rows[0]["organization_hint"]["prompt"] == prompt.read_text()
    prompt.write_text("Leader reviews work.")
    _, after = prepare(config)
    assert before["catalog_sha256"] != after["catalog_sha256"]
