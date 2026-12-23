"""Validated private verifier archives; never exposed to agent histories."""

import base64
import hashlib
import io
import re
import tarfile
import tomllib
import zipfile
from functools import lru_cache
from pathlib import Path, PurePosixPath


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
