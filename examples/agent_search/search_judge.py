"""Hidden-reference grading through the PrimeBeaker gateway."""

import asyncio
import json

from .clients import SearchClients

RUBRIC = """Does the submitted answer match the ground truth? Accept equivalent names or wording.
Ground truth: {answer}"""


def parse_judgment(response):
    judgments = response.get("judgments")
    if not isinstance(judgments, list) or len(judgments) != 1:
        raise RuntimeError("Expected exactly one answer-correctness judgment")
    label = judgments[0].get("label")
    label = label.strip().lower() if isinstance(label, str) else ""
    if label not in ("pass", "fail"):
        raise RuntimeError(
            "Invalid judge label; do not turn service failures into negative rewards"
        )
    return int(label == "pass")


async def judge_answer(row, answer, client):
    reference = row.get("answer")
    if reference is None or reference == "":
        raise ValueError("Graded search requires a hidden ground-truth answer")
    if not answer or not str(answer).strip():
        return {"correct": 0, "reason": "no submitted answer"}
    request = {
        "input": row["question"],
        "output": str(answer),
        "model": row["search_judge"]["model"],
        "rubrics": [
            RUBRIC.format(
                answer=reference
                if isinstance(reference, str)
                else json.dumps(reference)
            )
        ],
    }
    response = await client.verify_output(**request)
    return {
        "correct": parse_judgment(response),
        "request": request,
        "response": response,
        "endpoint": client.server_url,
    }


async def judge_team(row, names, answers, *, clients=None):
    """Share gateway discovery and HTTP connections across submissions."""
    if row.get("search_judge") is None:
        return {}
    if clients is None:
        clients = SearchClients()
    registry = row["search_judge"].get("registry")
    if registry and registry != clients.gateway_registry:
        raise ValueError(
            "Set SearchEnvConfig.gateway_registry before starting the environment"
        )
    client = clients.judge(row)
    results = await asyncio.gather(
        *(judge_answer(row, answers.get(name), client) for name in names)
    )
    return dict(zip(names, results, strict=True))
