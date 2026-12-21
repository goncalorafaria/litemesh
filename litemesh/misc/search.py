"""Each research tool has a narrow provider or storage interface."""

from typing import Protocol

from ..plugin import Plugin, tool


class SearchProvider(Protocol):
    async def search(self, name: str, args: dict) -> dict: ...


class PageStore(Protocol):
    async def webterminal(self, name: str, args: dict) -> dict: ...


class Search(Plugin):
    def __init__(self, provider: SearchProvider):
        self.provider = provider

    def validate(self, tool, args):
        if not isinstance(args.get("query"), str) or not args["query"].strip():
            return "query must be a nonempty string."
        return None

    @tool
    async def search(self, agent, query):
        return await self.provider.search(agent.id, {"query": query})


class WebTerminal(Plugin):
    def __init__(self, store: PageStore):
        self.store = store

    def validate(self, tool, args):
        if not isinstance(args.get("command"), str) or not args["command"].strip():
            return "command must be a nonempty string."
        return None

    @tool
    async def webterminal(self, agent, command):
        return await self.store.webterminal(agent.id, {"command": command})
