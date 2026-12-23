"""Reusable LiteRegistry clients for search rollouts."""

from functools import partial

import aiohttp
from literegistry.coop.endpoints import wait_for_endpoint
from literegistry_podman_client import GatewayDiscovery
from literegistry_tool_client import FetchClient, SearchClient, TerminalExecutionClient


async def healthy_gateway(location):
    record = await wait_for_endpoint(
        location, "gateway", timeout=30, healthcheck="http"
    )
    return record.uri


class SearchClients:
    """One gateway/model cache and HTTP pool per serving environment."""

    def __init__(self, judge_registry=None):
        self.clients = {}
        self.judge_registry = judge_registry
        self.discovery = None
        self.judge_gateway = None
        self.session = None

    async def open(self):
        if self.session is None:
            if self.judge_registry:
                location = self.judge_registry.removeprefix("head+")
                self.discovery = GatewayDiscovery(partial(healthy_gateway, location))
                self.judge_gateway = await self.discovery.resolve()
            self.clients.clear()
            self.session = aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar())

    async def close(self):
        self.clients.clear()
        self.discovery = None
        self.judge_gateway = None
        if self.session is not None:
            await self.session.close()
            self.session = None

    async def refresh_judge_gateway(self, failed):
        # Concurrent failures share one lookup. Late failures cannot evict its result.
        if self.judge_gateway == failed:
            self.discovery.invalidate(*failed)
            self.judge_gateway = await self.discovery.resolve()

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
