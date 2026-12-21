"""Hidden-reference grading through the existing LiteRegistry rubric service."""

import asyncio
import json
import random

from literegistry import RegistryClient, get_kvstore
from literegistry_tool_client import JudgeClient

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


async def judge_answer(row, answer, config):
    reference = row.get("answer")
    if reference is None or reference == "":
        raise ValueError("Graded search requires a hidden ground-truth answer")
    if not answer or not str(answer).strip():
        return {"correct": 0, "reason": "no submitted answer"}
    registry = RegistryClient(get_kvstore(config["registry"]))
    endpoints = list(
        dict.fromkeys(await registry.get_all(config["service"], force=True))
    )
    if not endpoints:
        raise RuntimeError("No registered answer-judge service")
    random.shuffle(endpoints)
    request = {
        "input": row["question"],
        "output": str(answer),
        "model": config["model"],
        "rubrics": [
            RUBRIC.format(
                answer=reference
                if isinstance(reference, str)
                else json.dumps(reference)
            )
        ],
    }
    last_error = None
    for endpoint in endpoints[:2]:
        client = JudgeClient(
            endpoint.rstrip("/") + "/judge",
            service_model_path=config["service"],
            timeout=config.get("timeout", 7500),
            max_retries=1,
        )
        try:
            response = await client.verify_output(**request)
            return {
                "correct": parse_judgment(response),
                "request": request,
                "response": response,
                "endpoint": endpoint,
                "thinking_enabled": True,
            }
        except Exception as error:  # noqa: BLE001 - try the next registered judge
            last_error = error
    raise RuntimeError(
        "Answer judge failed; rollout must not train as an incorrect answer"
    ) from last_error


async def judge_team(row, names, answers):
    """Grade each agent once, including agents without an answer."""
    config = row.get("search_judge")
    if config is None:
        return {}
    results = await asyncio.gather(
        *(judge_answer(row, answers.get(name), config) for name in names)
    )
    return dict(zip(names, results, strict=True))
