"""Named JSON collections. Each backend instance belongs to one rollout."""

from copy import deepcopy
from hashlib import sha256
from typing import Any, Protocol
from uuid import uuid4


class Collection(Protocol):
    async def get(self, key: str) -> Any:
        """Read a snapshot, returning None for missing keys."""
        ...

    async def set(self, key: str, value: Any) -> None: ...
    async def delete(self, key: str) -> None: ...


class MemoryCollection:
    """A prefix view over one rollout's dictionary."""

    def __init__(self, data=None, name=""):
        self.data = {} if data is None else data
        self.prefix = f"{name}." if name else ""

    def __getitem__(self, key):
        return self.data[self.prefix + key]

    def __setitem__(self, key, value):
        self.data[self.prefix + key] = value

    def __delitem__(self, key):
        del self.data[self.prefix + key]

    async def get(self, key):
        return deepcopy(self.data.get(self.prefix + key))

    async def set(self, key, value):
        self[key] = deepcopy(value)

    async def delete(self, key):
        self.data.pop(self.prefix + key, None)


class CacheCollection:
    """A namespace on an already started LiteRegistry CacheServiceClient."""

    def __init__(self, client, namespace, ttl_seconds):
        self.client = client
        self.namespace = namespace
        self.ttl_seconds = ttl_seconds

    def key(self, key):
        # URLs can exceed the cache server's 1024-character key limit.
        return f"{self.namespace}:{sha256(key.encode()).hexdigest()}"

    async def get(self, key):
        response = await self.client.get(self.key(key))
        return response.value if response.hit else None

    async def set(self, key, value):
        await self.client.set(self.key(key), value, ttl_seconds=self.ttl_seconds)

    async def delete(self, key):
        await self.client.delete(self.key(key))


class CacheStorage:
    """Use a fresh namespace for each team sharing the same HTTP client."""

    def __init__(self, client, *, ttl_seconds=3600):
        self.client = client
        self.namespace = f"agent-harness:{uuid4().hex}"
        self.ttl_seconds = ttl_seconds

    def collection(self, name):
        return CacheCollection(
            self.client, f"{self.namespace}:{name}", self.ttl_seconds
        )
