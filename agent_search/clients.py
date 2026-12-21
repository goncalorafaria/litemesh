"""LiteRegistry providers for the search and webterminal plugins."""

import asyncio
import re

import aiohttp
from literegistry_tool_client import FetchClient, SearchClient, TerminalExecutionClient
from literegistry_tool_client.asset_store import WebAssetStore


class SearchClients:
    """One gateway/model cache and HTTP pool per serving environment."""

    def __init__(self):
        self.clients = {}
        self.session = None

    async def open(self):
        if self.session is None:
            self.clients.clear()
            self.session = aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar())

    async def close(self):
        self.clients.clear()
        if self.session is not None:
            await self.session.close()
            self.session = None

    def for_row(self, row):
        gateway = row["search_gateway_url"].rstrip("/")
        search_url = f"{gateway}/search"
        search_model = row.get("search_model_path")
        fetch_model = row.get("fetch_model_path")
        # Local corpora resolve URLs through the same index unless explicitly overridden.
        if fetch_model is None and (search_model or "").startswith("localsearch:"):
            fetch_model = search_model

        key = (gateway, search_model, fetch_model)
        if key in self.clients:
            return self.clients[key]

        search_client = SearchClient(
            search_url, model_path=search_model, timeout=60, max_retries=2
        )
        fetch = FetchClient(
            local_search_server_url=search_url,
            local_search_model_path=fetch_model,
            timeout=60,
            max_retries=2,
            max_content_length=64000,
        )
        terminal = TerminalExecutionClient(
            f"{gateway}/terminal", timeout=60, max_retries=2, truncation=10000
        )
        clients = (search_client, fetch, terminal)
        # These LiteRegistry constructors don't expose ToolClient's session argument.
        if self.session is not None:
            for client in clients:
                client._http_session = self.session
        self.clients[key] = clients
        return clients


class GatewaySearch:
    def __init__(self, client=None):
        self.client = client

    async def search(self, name, args):
        raw = await self.client.execute(query=args["query"], num_results=10)
        if not isinstance(raw, dict) or raw.get("success") is False:
            raise RuntimeError(f"Search service failure: {raw}")
        data = raw.get("data") or {}
        results = data.get("organic") or data.get("results") or []
        # Never return full document bodies through discovery.
        result = {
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
        return result


class GatewayPages:
    def __init__(self, client=None):
        self.client = client
        self.assets = WebAssetStore()
        self.lock = asyncio.Lock()

    async def webterminal(self, name, args):
        # Avoid concurrent cache misses for the same page. Other agents may still search/generate.
        try:
            async with self.lock:
                result = await self.client.execute(
                    asset_store=self.assets, command=args["command"]
                )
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
