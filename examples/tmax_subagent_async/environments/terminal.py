"""Inference-only shared Podman task adapter with private, explicit submission.

TMaxEnv owns agents/messages/waits. One adapter owns one fresh container.
Short launch/poll requests preserve Podman affinity while task commands run
concurrently. Private Harbor tests are installed only after submit.
"""

import asyncio
import base64
import hashlib
import io
import re
import tarfile
import time
import tomllib
import zipfile
from functools import lru_cache
from pathlib import Path, PurePosixPath
from uuid import uuid4

from literegistry_podman_client import StreamingPodmanClient

from ..podman import TerminalCommands
from ..resources import load_prompt, load_tool, render_prompt


@lru_cache(maxsize=8)
def verified_archive(path, size, mtime_ns, expected):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Private task archive checksum mismatch")
    return path


def private_bundle(row):
    path = Path(row["terminal_archive"])
    stat = path.stat()
    verified_archive(
        str(path), stat.st_size, stat.st_mtime_ns, row["terminal_archive_sha256"]
    )
    task_id = row["id"]
    prefix = task_id + "/tests/"
    if not re.fullmatch(r"task_[0-9]+_[0-9a-f]+", task_id):
        raise ValueError("Invalid TMax task ID")
    buffer = io.BytesIO()
    with (
        zipfile.ZipFile(path) as source,
        tarfile.open(fileobj=buffer, mode="w:gz") as target,
    ):
        instruction = source.read(task_id + "/instruction.md").decode()
        if instruction != row["question"]:
            raise ValueError("Task instruction/archive mismatch")

        metadata = tomllib.loads(source.read(task_id + "/task.toml").decode())[
            "metadata"
        ]
        if (
            metadata["task_id"] != task_id
            or metadata["docker_image"] != row["container_image"]
        ):
            raise ValueError("Task image/archive mismatch")
        names = [
            n for n in source.namelist() if n.startswith(prefix) and not n.endswith("/")
        ]
        if prefix + "test.sh" not in names:
            raise ValueError("Missing private verifier")
        for name in names:
            relative = PurePosixPath(name[len(task_id) + 1 :])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe archive member")
            data = source.read(name)
            info = tarfile.TarInfo(str(relative))
            info.size = len(data)
            info.mode = (source.getinfo(name).external_attr >> 16) & 0o777 or 0o644
            target.addfile(info, io.BytesIO(data))
    return base64.b64encode(buffer.getvalue()).decode()


class TerminalEpisode:
    tool_names = {"bash", "submit"}
    command_execution = "native_blocking"

    def __init__(self, row):
        self.row = row
        self.pool = None
        self.session = None
        self.client = None
        self.names = []
        self.milestones = {}
        self.calls = {}
        self.sealed = False
        self.submitted_by = None
        self.submit_task = None
        self.score = 0.0
        self.graded = False
        self.failure = None
        self.cleanup = None
        self.started = time.monotonic()
        self.private_result = {}
        self.notify = None

    async def begin(self, names):
        self.names = list(names)
        self.milestones = {n: [] for n in names}
        self.calls = dict.fromkeys(names, 0)
        if self.row.get("organization_hint") and len(names) != 4:
            raise ValueError("Organization hints require four agents")
        self.bundle = await asyncio.to_thread(private_bundle, self.row)

        image = self.row["container_image"]
        first = image.split("/")[0]
        if "." not in first and ":" not in first and first != "localhost":
            image = "docker.io/" + image
        self.pool = StreamingPodmanClient(
            self.row["podman_gateway_url"], workdir="/", request_timeout=600
        )
        try:
            await self.pool.open()
            self.session = await self.pool.handshake(image=image, client_id="tmax-terminal-" + uuid4().hex)
            self.client = TerminalCommands(self.session)
            self.container_id = self.session.container_id
            # Same workspace preparation as the published Harbor Docker wrapper.
            out = await self.session.run_command(
                command="mkdir -p /workspace /output /logs/verifier /root && ([ -d /app ] || ln -sf /workspace /app)",
                timeout=60,
                workdir="/",
            )
            self.require_success(out, "workspace setup")

        except BaseException:
            await self.close()
            raise

    @staticmethod
    def require_success(out, phase):
        if out.get("success") is not True:
            raise RuntimeError("Podman " + phase + " failed: " + str(out)[:1000])

    def tools(self):
        return [load_tool("bash"), load_tool("submit")]

    def system_prompt(self):
        return load_prompt("terminal")

    def user_prompt_suffix(self):
        hint = self.row.get("organization_hint")
        if not hint:
            return ""
        names = sorted(self.names, key=lambda n: int(n.rsplit("_", 1)[1]))
        text = re.sub(
            r"\bagent_([1-4])\b", lambda m: names[int(m[1]) - 1], hint["prompt"]
        )
        return render_prompt("organization_hint", text=text)

    def observe(self, name, full=False):
        return {
            "state": self.state(name),
            "workspace": "shared task container",
            "workdir": "/app",
            "submission": "submit ends task work for the whole team",
            "grading": "Private results are withheld.",
        }

    def done(self, name):
        return self.sealed

    def state(self, name):
        return "SUBMITTED" if self.sealed else "WORKING"

    async def dispatch(self, name, kind, request):
        if name not in self.calls:
            raise ValueError("Unknown participant")
        if kind == "submit":
            summary = request.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                return {"error": "submit requires a nonempty summary"}
            if self.submit_task is None:
                self.sealed = True
                self.submitted_by = name
                self.milestones[name].append(
                    {
                        "event": "team_submission",
                        "elapsed_seconds": time.monotonic() - self.started,
                    }
                )
                self.submit_task = asyncio.create_task(self.grade())
                if callable(self.notify):
                    for peer in self.names:
                        self.notify(
                            peer,
                            {
                                "experiment": "terminal",
                                "state": "SUBMITTED",
                                "submitted_by": name,
                            },
                        )
            await asyncio.shield(self.submit_task)
            return {"submitted": True, "team_work_ended": True}
        if kind != "bash":
            return {"error": "Unknown terminal tool"}
        if self.sealed:
            return {
                "error": "The team already submitted; no more commands are accepted"
            }
        command = request.get("command")
        timeout = request.get("timeout", 60)
        if not isinstance(command, str) or not command.strip():
            return {"error": "bash requires a nonempty command"}
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0.1 <= timeout <= 60
        ):
            return {"error": "timeout must be between 0.1 and 60 seconds"}
        self.calls[name] += 1
        try:
            output = await self.client.execute(
                owner=name, command=command, timeout=timeout, workdir="/app"
            )
            if output.get("error") == "session_busy":
                return output
            # A nonzero command status is normal agent feedback, not infra failure.
            return {
                k: output.get(k)
                for k in ("stdout", "stderr", "exit_code", "success", "timed_out")
            }
        except Exception as error:
            self.failure = f"{type(error).__name__}: {error}"
            raise

    async def grade(self):
        try:
            await self.session.drain()
            # No model-facing tool receives tests, reference fixtures, or results.
            install = "base64 -d | tar -xz -C /"
            out = await self.session.run_command(
                command="rm -rf /tests && mkdir -p /tests /logs/verifier && " + install,
                stdin=self.bundle,
                timeout=60,
                workdir="/",
            )
            self.require_success(out, "private verifier installation")
            out = await self.session.run_command(
                command="rm -f /logs/verifier/reward.txt", timeout=60, workdir="/"
            )
            self.require_success(out, "reward reset")
            test = await self.session.run_command(
                command="bash /tests/test.sh",
                timeout=self.row.get("test_timeout", 60),
                workdir="/app",
            )
            self.private_result["test_output"] = test
            if test.get("timed_out"):
                raise RuntimeError("Private verifier timed out")
            probe = await self.session.run_command(
                command="cat /logs/verifier/reward.txt", timeout=60, workdir="/"
            )
            self.require_success(probe, "reward read")
            value = probe.get("stdout", "").strip()
            if value not in ("0", "1", "0.0", "1.0"):
                raise RuntimeError("Missing or invalid binary verifier reward")
            self.score = float(value)
            self.graded = True
        except Exception as error:
            self.failure = f"{type(error).__name__}: {error}"
            raise

    async def finalize_episode(self):
        if self.submit_task is not None:
            await asyncio.shield(self.submit_task)
        if self.failure:
            raise RuntimeError(self.failure)

    def metrics(self, name):
        return {
            "win": int(self.graded and self.score == 1),
            "submitted": int(self.sealed),
            "submitted_by": self.submitted_by,
            "graded": self.graded,
            "score": self.score,
            "container_id": getattr(self, "container_id", None),
            "tool_calls": self.calls.get(name, 0),
            "command_execution": self.command_execution,
            "command_events": self.session.events if self.session else [],
            "infrastructure_failure": self.failure,
            "milestones": self.milestones.get(name, []),
            "evaluation": "private_verifier" if self.graded else "ungraded",
            "cleanup": self.cleanup,
        }

    async def close(self):
        if self.submit_task is not None:
            await asyncio.gather(self.submit_task, return_exceptions=True)
        try:
            if self.session is not None and not self.session.closed:
                self.cleanup = await self.session.close()
        finally:
            if self.pool is not None:
                await self.pool.aclose()
