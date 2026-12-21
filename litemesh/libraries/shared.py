"""A team library with schema-checked writes and exact-match queries."""

import asyncio

from jsonschema import Draft202012Validator

from ..plugin import Tool
from ..schemas import load_tool
from ..storage import Storage
from ..watchers import Watch


class SharedLibrary(Tool):
    def __init__(
        self,
        storage: Storage,
        name: str,
        *,
        write: dict,
        query: dict,
        event: str | None = None,
    ):
        self.name = name
        self.collection = storage.collection(name)
        self.event = event
        self.lock = asyncio.Lock()
        self.records = []  # Latest snapshot for synchronous trace observers.
        self.write = write["function"]["name"]
        self.query = query["function"]["name"]
        self.schemas = (write, query)
        self.validators = {}
        for schema in self.schemas:
            function = schema["function"]
            params = function["parameters"]
            Draft202012Validator.check_schema(params)
            if (
                params.get("type") != "object"
                or params.get("additionalProperties") is not False
            ):
                raise ValueError("Library tools require strict object schemas")
            self.validators[function["name"]] = Draft202012Validator(params)

    def get_tool_names(self):
        return (self.write, self.query)

    def tools(self, paths=None):
        schemas = []
        for schema in self.schemas:
            fn = schema["function"]
            if paths and fn["name"] in paths:
                schema = load_tool(fn["name"], paths=paths)
                if schema["function"]["parameters"] != fn["parameters"]:
                    raise ValueError(
                        "Library parameters must match the stored record schema"
                    )
            schemas.append(schema)
        return schemas

    def watchers(self):
        return (self.watch_published(),) if self.event else ()

    def watch_published(self, *, sender=None):
        if not self.event:
            raise ValueError("This library does not publish events")
        return Watch(self.event, sender=sender)

    async def prepare(self, fields):
        """Validate against external sources or add derived fields before saving."""
        return fields

    def should_notify(self, record):
        return True

    async def dispatch(self, mesh, name, tool, args):
        error = next(self.validators[tool].iter_errors(args), None)
        if error:
            return {"error": f"{error.json_path}: {error.message}"}
        if tool == self.query:
            return await self.read(mesh, name, args)
        try:
            fields = await self.prepare(args)
        except ValueError as error:
            return {"error": str(error)}
        async with self.lock:
            records = await self.collection.get("records") or []
            key = f"{self.name}_{len(records) + 1}"
            record = {**fields, "author": name, "id": key}
            records.append(record)
            await self.collection.set("records", records)
            self.records = records
        if self.event and self.should_notify(record):
            await mesh.publish(self.event, name, key)
        return {"success": True, "id": key}

    async def read(self, mesh, name, filters):
        records = await self.collection.get("records") or []
        matches = [
            record
            for record in records
            if all(
                key in record and record[key] == value for key, value in filters.items()
            )
        ]
        if self.event:
            for record in matches:
                await mesh.store.acknowledge(name, self.event, record["id"])
        return {self.name: matches}
