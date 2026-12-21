import json
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from tmax_async_spawn.basic_inference_demo import collection_env
from tmax_async_spawn.mesh import TerminalSpawnEpisode
from tmax_subagent_async.run_config import read_config

from litemesh import MemoryStore, Mesh, MeshEnv, MeshEpisode, Messaging, Plugin, tool
from litemesh.schemas import load_tool


class Notes(Plugin):
    @tool
    async def annotate(self, agent, text):
        return {"author": agent.id, "text": text}

    async def reset(self):
        raise AssertionError("Private helper exposed")


def description(mesh, name, key):
    return next(
        s["function"]["description"]
        for s in mesh.schemas(name)
        if s["function"]["name"] == key
    )


class ToolTests(IsolatedAsyncioTestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def save(self, filename, data):
        path = self.root / filename
        path.write_text(json.dumps(data))
        return str(path)

    async def test_config_selects_schema_for_leader_and_child(self):
        schema = load_tool("message")
        schema["function"]["description"] = "Coordinate tests"
        self.save("local.json", schema)
        path = self.root / "run.toml"
        path.write_text(
            'input_path="data.jsonl"\nhead="head+sqlite:///tmp/test"\n[tools.messaging]\nmessage="local.json"\n'
        )
        env = collection_env(read_config(path))
        async with (
            TerminalSpawnEpisode(None, env.config) as mesh,
            MeshEpisode(Messaging(MemoryStore())) as baseline,
        ):
            leader = await mesh.create_leader("Review")
            child = await mesh.spawning.create(mesh, "Test", leader)
            await baseline.join("peer")
            self.assertNotEqual(
                description(baseline, "peer", "message"), "Coordinate tests"
            )
            for agent in [leader, child]:
                self.assertEqual(
                    description(mesh, agent.id, "message"), "Coordinate tests"
                )
            await mesh.dispatch(leader.id, "message", {"to": child.id, "text": "Go"})
            result = await mesh.dispatch(child.id, "read_messages", {})
            self.assertEqual(result["messages"][0]["from"], leader.id)

    async def test_only_decorated_methods_receive_the_real_caller(self):
        schema = load_tool("message")
        fn = schema["function"]
        fn["name"] = "annotate"
        del fn["parameters"]["properties"]["to"]
        fn["parameters"]["required"] = ["text"]
        paths = {"notes": {"annotate": self.save("note.json", schema)}}
        async with MeshEpisode(Notes(), tool_schemas=paths) as mesh:
            await mesh.join("alice")
            self.assertEqual(
                await mesh.dispatch("alice", "annotate", {"text": "OK"}),
                {"author": "alice", "text": "OK"},
            )
            for args in (
                {},
                {"agent": "bob", "text": "x"},
                {"mesh": None, "text": "x"},
            ):
                self.assertIn("error", await mesh.dispatch("alice", "annotate", args))
            self.assertIn("error", await mesh.dispatch("alice", "reset", {}))

    async def test_invalid_override_fails_before_join(self):
        for key in ("wrong_name", "wrong_args"):
            schema = load_tool("message")
            if key == "wrong_name":
                schema["function"]["name"] = "read_messages"
            else:
                schema["function"]["parameters"]["properties"]["agent"] = {
                    "type": "string"
                }
            paths = {"messaging": {"message": self.save(key, schema)}}
            async with MeshEpisode(
                Messaging(MemoryStore()), tool_schemas=paths
            ) as mesh:
                with self.assertRaisesRegex(ValueError, "message"):
                    await mesh.join("alice")
                self.assertFalse(mesh.agents)


class ProbeEpisode(MeshEpisode):
    def __init__(self, config, storage):
        super().__init__(store=storage)
        self.log = config.log

    async def create_agents(self, task):
        self.log.append("create")
        return []

    async def result(self):
        self.log.append("result")
        return "done"

    async def close(self):
        self.log.append("close")
        await super().close()


class ProbeMesh(Mesh):
    @asynccontextmanager
    async def launch(self, task):
        async with ProbeEpisode(self.config, self.store_factory()) as episode:
            await episode.create_agents(task)
            yield episode


class ProbeEnv(MeshEnv):
    mesh_type = ProbeMesh

    def __init__(self):
        self.config = SimpleNamespace(inference_backend="openai", log=[])
        self.mesh = self.mesh_type(self.config)

    async def record_result(self, task, mesh, result, group_id):
        self.config.log.append(result)
        raise RuntimeError("judge failed")


class LifecycleTests(IsolatedAsyncioTestCase):
    async def test_record_before_close_even_on_failure(self):
        env = ProbeEnv()
        with (
            patch("litemesh.environment.Runner.run") as run,
            self.assertRaisesRegex(RuntimeError, "judge failed"),
        ):
            await env.run(object(), None)
        run.assert_awaited_once_with()
        self.assertEqual(env.config.log, ["create", "result", "done", "close"])
