"""One private response and one accepted judgment per VMAX episode."""

import hashlib
import json
from pathlib import Path

from literegistry_tool_client import FetchClient, TerminalExecutionClient
from literegistry_tool_client.asset_store import WebAssetStore
from literegistry_tool_client.output import (
    PlainJsonToolOutputDisplay,
    terminal_output_to_tool_content,
)
from literegistry_tool_client.submission import SubmitToolClient
from literegistry_tool_client.webterminal import WebTerminalExecutionClient

from litemesh import Budget, Mesh, Plugin, Role, tool

PROMPT_SHA256 = "c4c138d6bd91b2800a53eeaaee7f454078f410fa3156733133aeedae891dcf30"
FINAL_WARNING = (
    "This was your last allowed tool call. Record any remaining rubric judgment "
    "using submit; no final JSON answer is required."
)
BINARY_SCORES = {
    "pass": "Passes all of the requirements.",
    "fail": "Does not pass all of the requirements.",
}


def load_template(path=None):
    path = path or Path(__file__).with_name("prompt.json")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROMPT_SHA256:
        raise ValueError("VMAX prompt or tool schemas differ from the benchmark")
    spec = json.loads(raw)
    schemas = [{"type": "function", "function": item} for item in spec["tools"]]
    return spec["chat_template"], schemas


def format_scores(scores):
    lines = []
    for key, value in scores.items():
        if key.strip().lower() == "weight":
            continue
        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False)
        lines.append(f"{key} - {value}")
    return "\n".join(lines)


class Judgment(Plugin):
    def __init__(self, data, terminal, schemas):
        self.data = data
        self.terminal = terminal
        self.schemas = schemas
        self.assets = WebAssetStore(web_pages=data.web_pages)
        self.submit_client = SubmitToolClient()
        self.submissions = self.submit_client.new_session([data.rubric_index])

    def tools(self, paths=None):
        return self.schemas

    @tool
    async def trace_inspection(self, agent, command):
        if not isinstance(command, str):
            return {"error": "command must be a string"}
        return await self.terminal.execute(
            command=command,
            contents=self.data.output,
            asset_store=self.assets,
            truncation=2000,
        )

    @tool
    async def submit(self, agent, rubric_id, feedback, label):
        if not isinstance(feedback, str) or not feedback.strip():
            return {"error": "feedback must be a nonempty string"}
        if (
            not isinstance(label, str)
            or label.strip() not in self.data.scores
            or label.strip().lower() == "weight"
        ):
            return {"error": "Choose a permitted rubric label"}
        try:
            result = await self.submit_client.execute(
                rubric_id=rubric_id,
                feedback=feedback,
                label=label,
                submission_store=self.submissions,
            )
        except (ValueError, TypeError) as error:
            return {"error": str(error)}
        if result["success"] and self.submissions.all_completed:
            agent.submit()
        return result


class VMaxMesh(Mesh):
    parallel_tools = frozenset({"trace_inspection"})

    def __init__(self, task, config, *, terminal, template, store=None):
        messages, schemas = template
        judgment = Judgment(task.data, terminal, schemas)
        self.role = Role(starting_messages=messages, tools=[judgment])
        super().__init__(
            judgment,
            store=store,
            budgets={
                "turns": Budget(config.max_turns, resource="turns"),
                "tools": Budget(config.max_tool_calls),
                "time": Budget(config.rollout_timeout, resource="seconds"),
            },
        )
        self.judgment = judgment
        self.calls_left = config.max_tool_calls

    async def create_agents(self):
        data = self.judgment.data
        agent = self.role.create(
            "judge",
            slot="agent_1",
            inputs=data.input,
            indexed_rubrics=json.dumps(
                [{"rubric_id": str(data.rubric_index), "criteria": data.criteria}],
                ensure_ascii=False,
                indent=2,
            ),
            rubric=format_scores(data.scores),
        )
        await self.add_agent(agent)

    def accept_batch(self, agent, calls):
        # The original verifier counts even malformed calls and rejects an
        # oversized parallel batch before it can accidentally submit a verdict.
        return len(calls) <= self.calls_left

    def render_result(self, tool, direct):
        self.calls_left -= 1
        if tool == "trace_inspection" and "error" not in direct:
            text = terminal_output_to_tool_content(direct, truncation=2000)
        else:
            text = PlainJsonToolOutputDisplay().render(direct)
        if self.calls_left == 0:
            text += "\n\n" + FINAL_WARNING
        return text

    async def result(self):
        data = self.judgment.data
        store = self.judgment.submissions
        index = data.rubric_index
        if self.agents["judge"].status != "submitted" or not store.all_completed:
            return {
                "rubric_index": index,
                "route": "invalid",
                "label": None,
                "feedback": None,
            }
        verdict = store.get(index)
        return {
            "rubric_index": index,
            "route": "submit",
            "label": verdict["label"],
            "feedback": verdict["feedback"],
        }


def create_terminal(config, *, gateway=None):
    url = config.tool_server_url.rstrip("/")
    return WebTerminalExecutionClient(
        TerminalExecutionClient(
            server_url=url + "/terminal",
            gateway=gateway, truncation=2000,
        ),
        FetchClient(
            gateway=gateway,
            local_search_server_url=None if gateway else url + "/search",
            local_search_model_path=config.local_search_model_path,
        ),
    )
