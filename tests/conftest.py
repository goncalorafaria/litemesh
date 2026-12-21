"""Every regression runs with the removed projects explicitly unavailable."""

import importlib.abc
import sys


class BlockRemovedProjects(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {
            "society_distill_harness",
            "jtc",
            "search_subagent_async",
        }:
            raise ImportError(f"Removed project dependency: {fullname}")


sys.meta_path.insert(0, BlockRemovedProjects())
