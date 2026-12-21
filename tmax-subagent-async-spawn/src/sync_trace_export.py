"""Export sync chat histories to RLTracer without inventing sampled tokens or timings."""

import json
from copy import deepcopy
from pathlib import Path

import fire

from litemesh.schemas import load_tool as load_mesh_tool

from .resources import load_tool


def export_episode(episode, task_name, source):
    task_id = episode["task_id"]
    agent_ids = [agent["agent_id"] for agent in episode.get("agents", [])]
    terminal = episode.get("terminal", {})
    score = terminal.get("score") if terminal.get("graded") else None
    traces = []
    for agent in episode.get("agents", []):
        messages = deepcopy(agent["messages"])
        call_names = {}
        for message in messages:
            for call in message.get("tool_calls") or []:
                call_names[call["id"]] = call["function"]["name"]
            if message["role"] == "tool" and message.get("tool_call_id") in call_names:
                message["name"] = call_names[message["tool_call_id"]]
        schemas = [
            load_tool("bash"),
            load_tool("parent_submit" if agent["parent_id"] is None else "submit"),
        ]
        if agent["depth"] < episode["config"].get("max_depth", 1):
            schemas.append(load_mesh_tool("sync_spawn"))
        traces.append(
            {
                "id": task_id + ":" + agent["agent_id"],
                "agent": {
                    "name": agent["agent_id"],
                    "config": {"model": episode["config"]["model"]},
                },
                "task": {
                    "data": {
                        "name": task_name,
                        "prompt": messages[1]["content"] if len(messages) > 1 else "",
                    }
                },
                "tools": schemas,
                "nodes": [
                    {"id": i, "parent": i - 1 if i else None, "message": message}
                    for i, message in enumerate(messages)
                ],
                "num_output_tokens": agent.get("output_tokens"),
                "metrics": {"correct_final_label": score, "team_success": score},
                "ok": agent["status"] == "submitted",
                "info": {
                    "group_id": task_name,
                    "source": str(source),
                    "parent_id": agent["parent_id"],
                    "status": agent["status"],
                    "export_format": "sync chat histories; no sampled-token data",
                    "society": {
                        "public_name": agent["agent_id"],
                        "members": agent_ids,
                        "initial": agent_ids[:1],
                        "final": agent_ids,
                        "fixed_leader": agent_ids[0],
                        "answer": agent.get("summary"),
                        "parent_id": agent["parent_id"],
                        "depth": agent["depth"],
                        "events": episode.get("events", []),
                        "discovery": {
                            key: terminal.get(key)
                            for key in ("submitted", "graded", "score", "container_id")
                        },
                    },
                },
            }
        )
    return {
        "id": task_id,
        "env": {"id": "tmax_subagent_sync", "name": "tblite-sync-eval"},
        "run": {"work": {"step": 1, "type": "eval"}},
        "traces": traces,
    }


def export_run(run):
    config = json.loads((run / "config.json").read_text())
    rows = [
        json.loads(line)
        for line in Path(config["input_path"]).read_text().splitlines()
        if line.strip()
    ]
    names = {
        row["task_id"]: row.get("benchmark_task_name", row["task_id"]) for row in rows
    }
    viewer = run / "rltracer"
    stream = viewer / "monitors/file/traces/stream"
    stream.mkdir(parents=True, exist_ok=True)
    report = {
        "episodes": 0,
        "agent_conversations": 0,
        "spawn_episodes": [],
        "without_conversations": [],
    }
    for source in sorted((run / "rollouts").glob("*.json")):
        episode = json.loads(source.read_text())
        if not episode.get("agents"):
            report["without_conversations"].append(str(source))
            continue
        record = export_episode(
            episode, names.get(episode["task_id"], episode["task_id"]), source
        )
        target = stream / (source.stem + ".jsonl")
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(target)
        report["episodes"] += 1
        report["agent_conversations"] += len(record["traces"])
        if len(record["traces"]) > 1:
            report["spawn_episodes"].append(
                {
                    "task": names[episode["task_id"]],
                    "task_id": episode["task_id"],
                    "agents": len(record["traces"]),
                }
            )
    (viewer / "export-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(run: str):
    print(json.dumps(export_run(Path(run)), indent=2))


def cli():
    fire.Fire(main)


if __name__ == "__main__":
    cli()
