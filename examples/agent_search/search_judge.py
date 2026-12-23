"""Hidden-reference grading through the PrimeBeaker gateway."""

import asyncio
import json

import aiohttp
from literegistry_tool_client import JudgeClient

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


def gateway_failure(error):
    # ToolClient wraps network failures and HTTP status codes in RuntimeError.
    return isinstance(
        error.__cause__, (aiohttp.ClientConnectionError, TimeoutError)
    ) or str(error).startswith(
        tuple(f"Judge request failed with HTTP {code} " for code in (502, 503, 504))
    )


async def judge_answer(row, answer, clients):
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
    config = row["search_judge"]
    for attempt in range(2):
        selected = clients.judge_gateway
        gateway = selected[0] if selected else row["search_gateway_url"].rstrip("/")
        client = JudgeClient(
            gateway + "/judge",
            service_model_path=config.get("service", "judge"),
            timeout=config.get("timeout", 7500),
            max_retries=1,
            http_session=clients.session,
        )
        try:
            response = await client.verify_output(**request)
            break
        except RuntimeError as error:
            if attempt or selected is None or not gateway_failure(error):
                raise
            await clients.refresh_judge_gateway(selected)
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
    if registry and registry != clients.judge_registry:
        raise ValueError(
            "Set SearchEnvConfig.judge_registry before starting the environment"
        )
    if clients.judge_registry and clients.judge_gateway is None:
        raise RuntimeError("Open SearchClients before grading with gateway discovery")
    results = await asyncio.gather(
        *(judge_answer(row, answers.get(name), clients) for name in names)
    )
    return dict(zip(names, results, strict=True))
