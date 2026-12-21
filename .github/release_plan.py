"""Assign stable patch numbers by position on main, independent of CI run order."""

import json
import os
import subprocess

BASE = "21afbd16bef9c470a10a10cc2663127778e11c51"  # Last main commit before 0.1.1


def plan(before, head):
    history = subprocess.check_output(
        ["git", "rev-list", "--first-parent", head], text=True
    ).splitlines()
    commits = list(reversed(history[:history.index(BASE)]))
    start = 0 if before == BASE else commits.index(before) + 1
    return [
        {"sha": sha, "version": f"0.1.{patch}"}
        for patch, sha in enumerate(commits, 1)
        if patch > start
    ]


if __name__ == "__main__":
    head = os.environ["GITHUB_SHA"]
    before = os.environ["BEFORE"] or subprocess.check_output(
        ["git", "rev-parse", f"{head}^"], text=True
    ).strip()
    print(json.dumps(plan(before, head)))
