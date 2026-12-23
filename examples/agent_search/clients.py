"""Reusable LiteRegistry clients for search rollouts."""

import aiohttp
from literegistry_tool_client import (
    FetchClient,
    JudgeClient,
    SearchClient,
    TerminalExecutionClient,
)
from literegistry_tool_client.gateway import GatewayDiscovery


class SearchClients:
    """One gateway and HTTP pool per serving environment."""

    def __init__(self, gateway_registry=None):
        self.clients = {}
        self.judges = {}
        self.gateway_registry = gateway_registry
        self.gateway = None
        self.session = None

    async def open(self):
        if self.session is not None:
            return
        if self.gateway_registry:
            self.gateway = GatewayDiscovery(self.gateway_registry)
            await self.gateway.open()
        self.clients.clear()
        self.judges.clear()
        self.session = aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar())

    async def close(self):
        self.clients.clear()
        self.judges.clear()
        self.gateway = None
        if self.session is not None:
            await self.session.close()
            self.session = None

    def connection(self, row, path):
        if self.gateway_registry:
            if self.gateway is None:
                raise RuntimeError("Open SearchClients before using gateway discovery")
            return {"gateway": self.gateway, "http_session": self.session}
        return {
            "server_url": row["search_gateway_url"].rstrip("/") + path,
            "http_session": self.session,
        }

    def judge(self, row) -> JudgeClient:
        config = row["search_judge"]
        connection = self.connection(row, "/judge")
        service = config.get("service", "judge")
        timeout = config.get("timeout", 7500)
        key = (connection.get("server_url"), service, timeout)
        if key not in self.judges:
            self.judges[key] = JudgeClient(
                **connection,
                service_model_path=service,
                timeout=timeout,
                max_retries=2 if self.gateway else 1,
            )
        return self.judges[key]

    def for_row(self, row):
        search = self.connection(row, "/search")
        search_model = row.get("search_model_path")
        fetch_model = row.get("fetch_model_path")
        # Local corpora resolve URLs through the same index unless explicitly overridden.
        if fetch_model is None and (search_model or "").startswith("localsearch:"):
            fetch_model = search_model

        key = (search.get("server_url"), search_model, fetch_model)
        if key in self.clients:
            return self.clients[key]

        search_client = SearchClient(
            **search, model_path=search_model, timeout=60, max_retries=2
        )
        fetch = FetchClient(
            gateway=self.gateway,
            http_session=self.session,
            local_search_server_url=search.get("server_url"),
            local_search_model_path=fetch_model,
            timeout=60,
            max_retries=2,
            max_content_length=64000,
        )
        terminal = TerminalExecutionClient(
            **self.connection(row, "/terminal"),
            timeout=60,
            max_retries=2,
            truncation=10000,
        )
        clients = (search_client, fetch, terminal)
        self.clients[key] = clients
        return clients
