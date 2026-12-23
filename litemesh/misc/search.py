"""Search and browse through LiteRegistry, with page IDs scoped to one rollout."""

import re

from literegistry_tool_client import SearchClient, WebTerminalExecutionClient
from literegistry_tool_client.asset_store import WebAssetStore

from ..plugin import Plugin, tool


class Search(Plugin):
    def __init__(self, client: SearchClient):
        self.client = client

    def validate(self, tool, args):
        if not isinstance(args.get("query"), str) or not args["query"].strip():
            return "query must be a nonempty string."
        return None

    @tool
    async def search(self, agent, query):
        raw = await self.client.execute(query=query, num_results=10)
        if not isinstance(raw, dict) or raw.get("success") is False:
            raise RuntimeError(f"Search service failure: {raw}")
        data = raw.get("data") or {}
        results = data.get("organic") or data.get("results") or []
        # Never return full document bodies through discovery.
        return {
            "results": [
                {
                    "title": r.get("title", ""),
                    "url": r.get("link") or r.get("url"),
                    "snippet": str(r.get("snippet") or r.get("description") or "")[
                        :1000
                    ],
                }
                for r in results
            ]
        }


class WebTerminal(Plugin):
    def __init__(self, client: WebTerminalExecutionClient):
        self.client = client
        self.assets = WebAssetStore()

    def validate(self, tool, args):
        if not isinstance(args.get("command"), str) or not args["command"].strip():
            return "command must be a nonempty string."
        return None

    @tool
    async def webterminal(self, agent, command):
        try:
            result = await self.client.execute(asset_store=self.assets, command=command)
        except ValueError as error:
            result = {
                "success": False,
                "stdout": "",
                "stderr": str(error),
                "exit_code": 2,
            }
        except RuntimeError as error:
            # Invalid commands and oversized output are repairable tool errors.
            if not re.search(r"HTTP (?:400|413|422)\b", str(error)):
                raise
            detail = str(error)
            if re.search(r"HTTP 413\b", detail):
                detail = "Output limit exceeded. Narrow the command with rg, head, or a smaller sed line range."
            result = {"success": False, "stdout": "", "stderr": detail, "exit_code": 2}
        if not isinstance(result, dict):
            raise RuntimeError("Terminal returned a non-object response")  # noqa: TRY004 - gateway failure
        return result
