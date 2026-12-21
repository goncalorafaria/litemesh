"""Bridge LiteRegistry's URL fetch interface to a rollout's web_assets collection."""

from litemesh import Storage


class WebAssets:
    def __init__(self, storage: Storage, fetch):
        self.pages = storage.collection("web_assets")
        self.fetch = fetch

    async def execute(self, *, url):
        # LiteRegistry assigns opaque IDs locally. Persist only successful page bodies.
        content = await self.pages.get(url)
        if content is not None:
            return {"success": True, "data": {"content": content}}
        response = await self.fetch.execute(url=url)
        if response.get("success") is True:
            data = response.get("data") or {}
            body = data.get("content", data.get("text"))
            if body is not None:
                await self.pages.set(url, str(body))
        return response
