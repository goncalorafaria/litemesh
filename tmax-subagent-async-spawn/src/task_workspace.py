"""One container, ordinary blocking execute calls, and parent-only private grading."""

import asyncio
import math
import time

from .private_tests import private_bundle


def parse_reward(value):
    try:
        score = float(value)
    except ValueError as error:
        raise RuntimeError("Missing or invalid verifier reward") from error
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError("Verifier reward must be finite and in [0,1]")
    return score


class TaskWorkspace:
    """Prepare the task files, send shell commands, and verify the submitted workspace."""

    def __init__(self, row, client, *, drain_commands=None):
        self.row = row
        self.client = client
        self.drain_commands = drain_commands
        self.bundle = None
        self.submitted = False
        self.graded = False
        self.score = None
        self.test_result = None

    @staticmethod
    def checked(result, operation):
        if not result.get("success"):
            raise RuntimeError(f"{operation} failed: {result}")
        return result

    async def start(self):
        await self.client.start()
        await self.prepare_workspace()

    async def prepare_workspace(self):
        self.bundle = private_bundle(self.row)
        self.checked(
            await self.client.execute(
                command="mkdir -p /workspace /logs/verifier && ([ -d /app ] || ln -s /workspace /app)",
                timeout=60,
                workdir="/",
            ),
            "workspace setup",
        )

    async def bash(self, command, timeout):
        if self.submitted:
            raise RuntimeError("The overall task has already been submitted")
        return await self.client.execute(
            command=command, timeout=timeout, workdir="/app"
        )

    async def submit(self, summary):
        if self.drain_commands is not None:
            await self.drain_commands()
        if self.submitted:
            raise RuntimeError("Overall task already submitted")
        self.submitted = True
        self.checked(
            await self.client.execute(
                command="rm -rf /tests && mkdir -p /tests /logs/verifier && base64 -d | tar -xz -C /",
                stdin=self.bundle,
                timeout=60,
                workdir="/",
            ),
            "private verifier installation",
        )
        self.checked(
            await self.client.execute(
                command="rm -f /logs/verifier/reward.txt", timeout=60, workdir="/"
            ),
            "reward reset",
        )
        self.test_result = await self.run_verifier(self.row.get("test_timeout", 60))
        if self.test_result.get("timed_out"):
            raise RuntimeError("Private verifier timed out")
        reward = self.checked(
            await self.client.execute(
                command="cat /logs/verifier/reward.txt", timeout=60, workdir="/"
            ),
            "reward read",
        )
        value = reward.get("stdout", "").strip()
        self.score = parse_reward(value)
        self.graded = True

    async def run_verifier(self, timeout):
        """Wait for private tests without shortening benchmark deadlines to the RPC cap."""
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0 < timeout <= 3600
        ):
            raise ValueError("Verifier timeout must be in (0, 3600]")
        # Agent-facing bash remains a normal blocking execute. Only private
        # grading uses a completion file, because fleet RPCs cap commands at 300s.
        status = "/logs/verifier/runner-status"
        log = "/logs/verifier/runner-output"
        command = (
            f"rm -f {status}; "
            f"( timeout --kill-after=5s {timeout:g}s bash /tests/test.sh > {log} 2>&1; "
            f"printf '%s' \"$?\" > {status}.tmp; mv {status}.tmp {status} ) "
            "</dev/null >/dev/null 2>&1 &"
        )
        self.checked(
            await self.client.execute(command=command, timeout=10, workdir="/app"),
            "verifier launch",
        )
        deadline = time.monotonic() + timeout + 30
        while time.monotonic() < deadline:
            result = self.checked(
                await self.client.execute(
                    command=f"if [ -f {status} ]; then cat {status}; else printf RUNNING; fi",
                    timeout=10,
                    workdir="/",
                ),
                "verifier status",
            )
            value = result.get("stdout", "").strip()
            if value != "RUNNING":
                code = int(value)
                output = self.checked(
                    await self.client.execute(
                        command=f"tail -c 32768 {log}", timeout=10, workdir="/"
                    ),
                    "verifier output",
                )
                return {
                    "exit_code": code,
                    "success": code == 0,
                    "timed_out": code in (124, 137),
                    "stdout": output.get("stdout", ""),
                    "stderr": "",
                }
            await asyncio.sleep(1)
        raise TimeoutError("Private verifier completion was not observed")

    async def close(self):
        if self.client.started:
            await self.client.close()

    def result(self):
        return {
            "submitted": self.submitted,
            "graded": self.graded,
            "score": self.score,
            "private_test_result": self.test_result,
            "container_id": self.client.container_id,
        }
