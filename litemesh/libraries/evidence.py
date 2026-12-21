"""Evidence entries require a verbatim quote from a page this team fetched."""

import hashlib

from ..schemas import load_tool
from ..storage import Storage
from .shared import SharedLibrary


class EvidenceLibrary(SharedLibrary):
    def __init__(self, storage: Storage):
        super().__init__(
            storage,
            "evidence",
            write=load_tool("publish_evidence"),
            query=load_tool("evidence_library"),
            event="evidence_published",
        )
        self.pages = storage.collection("web_assets")

    async def prepare(self, fields):
        body = await self.pages.get(fields["url"])
        if body is None:
            raise ValueError("Inspect this URL with webterminal before publishing.")
        if not isinstance(body, str) or fields["quote"] not in body:
            raise ValueError("Quote does not occur verbatim in the fetched page.")
        return {
            **fields,
            "source_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "quote_verified": True,
            "claim_verified": False,
        }
