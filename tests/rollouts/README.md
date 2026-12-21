# Manual rollout scenarios

These files are test task instructions, not system prompts. A test driver can
supply `streaming.txt` as the rollout's user question in a disposable container.
The test driver should inspect the resulting trace for a nonfinal `bash_read`
response with output, followed by completion and verification of all six files.
The private TMax dataset workflow does not inject or automatically run these
scenarios. No live model/fleet rollout is launched by the unit tests.

## Four-agent regression traces

These JSON fixtures come from scripted calls to the harness. They use no model endpoint, Podman fleet, web service or judge.

- [Streaming](streaming.json) contains four chat histories. The leader spawns three workers. The builder sees 9 characters of progress, reads stdout, then sees 12 cumulative characters and exit code 0. The leader receives one DM and three reports.
- [Research](research.json) follows a shared page, a verified quote, a selective wait and private submissions.
- [All waiting](all_waiting.json) shows the leader waking first and broadcasting to unblock three peers.
- [Reviews](reviews.json) adds a test-only queue. Notifications show filenames. Only the assigned reviewer can read the notes.

The last three files log calls and replies separately. Match each `reply` to its `call` number to see which operations overlap.

With the project and development dependencies installed, run `python -m pytest -q tests/test_four_agent_traces.py` from the repository root. The tests rerun each script, compare it to the saved trace and check key behaviors. To intentionally refresh the snapshots, run `python tests/test_four_agent_traces.py` and review the JSON diff.
