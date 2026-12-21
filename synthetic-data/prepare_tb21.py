"""Prepare the Terminal-Bench 2.1 general software and data task preset."""
import hashlib
import json
import subprocess
import tomllib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import fire

REVISION = "12b7565679ce5006230b820666353673a133db93"
TASKS = (
    "adaptive-rejection-sampler", "build-cython-ext", "cancel-async-tasks",
    "constraints-scheduling", "count-dataset-tokens", "distribution-search",
    "large-scale-text-editing", "largest-eigenval", "log-summary-date-ranges",
    "merge-diff-arc-agi-task", "overfull-hbox", "portfolio-optimization",
    "prove-plus-comm", "query-optimize", "regex-chess", "regex-log",
    "reshard-c4-data", "schemelike-metacircular-eval", "sqlite-with-gcov",
    "write-compressor",
)


def main(checkout: str, output: str):
    """Convert the pinned Harbor checkout to the collector's verified archive format."""
    source = Path(checkout)
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION or subprocess.check_output(["git", "-C", source, "status", "--porcelain", "--", "tasks"]):
        raise ValueError(f"Use a clean checkout of {REVISION}")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=root) as temp:
        archive = Path(temp) / "tasks.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for i, name in enumerate(TASKS):
                task = source / "tasks" / name
                metadata = tomllib.loads((task / "task.toml").read_text())
                image = metadata["environment"]["docker_image"]
                task_id = f"task_{i:06}_{hashlib.sha256(name.encode()).hexdigest()[:8]}"
                question = (task / "instruction.md").read_text()
                prefix = task_id + "/"
                bundle.writestr(prefix + "instruction.md", question)
                bundle.writestr(prefix + "task.toml", f'[metadata]\ntask_id = "{task_id}"\ndocker_image = "{image}"\n')
                if not (task / "tests/test.sh").is_file():
                    raise ValueError(f"Missing verifier for {name}")
                for path in sorted((task / "tests").rglob("*")):
                    if path.is_file():
                        bundle.write(path, prefix + path.relative_to(task).as_posix())
                rows.append(dict(task_id=task_id, benchmark="terminal-bench-2.1", benchmark_task_name=name,
                                 user_question=question, test_timeout=metadata["verifier"]["timeout_sec"],
                                 tmax_link={"container_image": image}))
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        destination = root / (digest + ".zip")
        archive.replace(destination)
        manifest = Path(temp) / "tasks.jsonl"
        with manifest.open("w") as stream:
            for row in rows:
                row["sources"] = [dict(archive_path=str(destination), archive_sha256=digest, revision=revision)]
                stream.write(json.dumps(row) + "\n")
        manifest.replace(root / manifest.name)
    print(f"{len(rows)} tasks prepared in {root}")


if __name__ == "__main__":
    fire.Fire(main)
