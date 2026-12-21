# Judge responses with VMAX

VMAX runs one independent LiteMesh episode per rubric. Each judge sees the request,
one criterion, and its allowed labels. The candidate answer goes to the restricted
LiteRegistry terminal as stdin. It enters the conversation only through the output
of `trace_inspection`. Each episode has its own page cache and submission store.

## Judge a response

Use Python 3.12 with an OpenAI-compatible model endpoint and a LiteRegistry
gateway serving `/terminal` and `/search`. Replace the example addresses and
model alias with the ones registered in your deployment.

```python
import asyncio
from vmax import VMaxConfig, judge

result = asyncio.run(judge(
    base_url="http://localhost:8000/v1",
    model="judge",
    config=VMaxConfig(tool_server_url="http://localhost:1213"),
    input="Name the capital of Portugal and state its country.",
    output="Lisbon, Portugal.",
    rubrics=["Names Lisbon.", "Names Portugal."],
))
for verdict in result["judgments"]:
    print(verdict["rubric_index"], verdict["label"], verdict["feedback"])
print(result["failed_rubric_indices"])
```

For an existing JudgeAPI deployment, pass
`config=VMaxConfig.from_profile("vmax.json")`. The profile supplies the model
unless you specify an alias. The template must match the benchmark checksum.
For repeated requests reuse `VMaxJudge(client, config)` with your own
`AsyncOpenAI` client and call `await judge_instance.evaluate(...)`.

The default limit is 65 turns and 64 tool calls per rubric. The model can
request up to 32,768 tokens per completion. Inspection uses the restricted
webterminal and limits stdout and stderr to 2,000 characters each. A cited
page can be read with `browse <url> | head` and a cached asset with
`cat <asset-id> | head`. No model-provided command runs on the harness host.

Only an accepted `submit` with the matching rubric ID, a permitted label and
nonempty feedback produces a verdict. A plain JSON answer leaves the rubric
unfinished. Batch evaluation retries unfinished rubrics twice by default.
If more than 20% remain unfinished the request raises an error. Partial results
list failed indices separately. Pass a list as `attempts` to retain
each attempt. Traces may contain inspected parts of the answer.

## Use Verifiers

Each JSONL row supplies a request, a candidate response and its rubric list.

```json
{"input":"Name the capital of Portugal.","output":"Lisbon.","rubrics":["Names Lisbon."]}
```

```python
from vmax import load_environment

env = load_environment("examples.jsonl", tool_server_url="http://localhost:1213")
```

The taskset expands each row into one task per criterion. A criterion can also
be an object with `criteria` and a `scores` mapping from labels to definitions.
The environment records the verdict in `trace.info["verdict"]`. The
`accepted` metric tracks a valid submission, regardless of the label.
