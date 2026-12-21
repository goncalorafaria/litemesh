"""Observe tool calls and write search trace metadata without controlling agents."""

import time
from collections import defaultdict

from litemesh import Plugin


class SearchMetrics(Plugin):
    def __init__(self):
        self.started = time.monotonic()
        self.milestones = defaultdict(list)
        self.counters = {"inbox_reads": 0, "nonempty_inbox_reads": 0}
        self.voluntary_messages = []

    def on_call(self, mesh, name, tool, args, result):
        if tool == "message" and result.get("sent"):
            message = {"sender": name, "to": args["to"], "text": args["text"]}
            self.voluntary_messages.append(message)
            mesh.recorder.record("message", **message)
        elif tool == "read_messages" and "messages" in result:
            self.counters["inbox_reads"] += 1
            self.counters["nonempty_inbox_reads"] += bool(result["messages"])
            mesh.recorder.record(
                "inbox_read", agent=name, received=len(result["messages"])
            )
        elif tool == "wait":
            mesh.recorder.record(
                "agent_wait", agent=name, reason=result.get("reason", "invalid")
            )
        elif tool in {
            "search",
            "webterminal",
            "publish_evidence",
            "evidence_library",
            "submit",
        }:
            if tool == "submit" and result.get("accepted"):
                traces = [
                    agent.trace
                    for agent in mesh.agents.values()
                    if agent.trace is not None
                ]
                self.milestones[name].append(
                    {
                        "event": "submission",
                        "elapsed_seconds": time.monotonic() - self.started,
                        "team_input_tokens": sum(t.num_input_tokens for t in traces),
                        "team_output_tokens": sum(t.num_output_tokens for t in traces),
                    }
                )
            mesh.recorder.record(
                "research_tool",
                agent=name,
                tool=tool,
                arguments=args,
                progress=self.research(mesh, name),
            )

    def research(self, mesh, name, judgment=None):
        answers = mesh.submissions.answers
        submitted = name in answers
        return {
            "win": judgment["correct"] if judgment else 0,
            "evaluation": "judged" if judgment else "ungraded",
            "graded": judgment is not None,
            **({"judge": judgment} if judgment else {}),
            "submitted": int(submitted),
            "terminated": int(submitted),
            "answer": answers.get(name),
            "state": "SUBMITTED" if submitted else "RESEARCHING",
            "tool_calls": mesh.budgets["research"].calls[name],
            "milestones": self.milestones[name],
            "evidence": list(mesh.evidence.records),
        }

    def record_traces(self, mesh, judgments) -> None:
        events = mesh.recorder.snapshot()
        participants = [
            name for name in mesh.names if mesh.agents[name].trace is not None
        ]
        for name in participants:
            mesh.agents[name].record_trace_info(
                "search",
                {
                    "answer": mesh.submissions.answers.get(name, ""),
                    "members": list(mesh.names),
                    "seed": mesh.seed,
                    "events": events,
                    "public_name": name,
                    "agent_aliases": mesh.aliases,
                    "partner_presentation": {
                        agent_id: mesh.partner_orders[agent_id]
                        for agent_id in participants
                    },
                    "agent_name_pool_size": mesh.config.agent_name_pool_size,
                    "messaging_backend": "in_memory",
                    "voluntary_messages": len(self.voluntary_messages),
                    "direct_messages": sum(
                        message["to"] != "all" for message in self.voluntary_messages
                    ),
                    "broadcasts": sum(
                        message["to"] == "all" for message in self.voluntary_messages
                    ),
                    "counters": self.counters,
                    "tool_calls": mesh.agents[name].tool_calls,
                    "max_output_tokens_per_agent": mesh.config.max_output_tokens_per_agent,
                    "max_tool_calls": mesh.config.max_tool_calls,
                    "latency": mesh.agents[name].latency,
                    "research": self.research(mesh, name, judgments.get(name)),
                },
            )
