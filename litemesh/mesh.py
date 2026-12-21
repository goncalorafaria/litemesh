"""Route tools and events across agents and their registered tools."""

import json
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Protocol, runtime_checkable

from .agent import Agent
from .budget import Budget, BudgetLedger
from .coop import Notifications, Wait
from .describe import describe_mesh
from .dispatcher import Dispatcher
from .plugin import Plugin
from .recorder import EventRecorder
from .storage import MemoryStore, TeamStore
from .termination import AllFinished, Outcome, Termination
from .watchers import Watch

PluginFactory = Callable[[TeamStore], Plugin]


class Port:
    """One agent’s interface to the mesh, including tools and event filters."""

    def __init__(
        self, watchers: Iterable[Watch] | None = None, name=None, *, tools=None
    ):
        self.name = name
        self.watchers = tuple(watchers) if watchers is not None else ()
        self.tools = None if tools is None else tuple(tools)
        if self.tools is not None and watchers is not None:
            if any(isinstance(t, (Wait, Notifications)) for t in self.tools):
                raise ValueError("Choose watchers or explicit Wait and Notifications")
            self.tools = (
                Wait(self.watchers),
                Notifications(self.watchers),
                *self.tools,
            )

    def resolve(self, name, shared):
        tools = self.tools
        if tools is None:
            tools = (Wait(self.watchers), Notifications(self.watchers), *shared)
        bound = Port(
            name=name,
            tools=[
                replace(tool, name=name, subscriptions=tuple(tool.subscriptions))
                if isinstance(tool, (Wait, Notifications))
                else tool
                for tool in tools
            ],
        )
        bound.routes = {}
        for tool in bound.tools:
            for key in tool.get_tool_names():
                if key in bound.routes:
                    raise ValueError(f"Duplicate port tool: {key}")
                bound.routes[key] = tool
        bound.wait = bound.routes.get("wait")
        bound.notifications = bound.routes.get("check_notifications")
        bound.watchers = tuple(
            dict.fromkeys(
                rule
                for tool in (bound.wait, bound.notifications)
                if tool
                for rule in tool.subscriptions
            )
        )
        return bound

    def schemas(self, agent, overrides):
        return [
            schema
            for plugin in self.tools
            for schema in plugin.bound_schemas(agent, overrides)
        ]


@runtime_checkable
class EventSummary(Protocol):
    def watchers(self) -> tuple[Watch, ...]: ...

    def summarize(self, events: list[dict]) -> dict | None: ...


class Mesh:
    """One live execution with its own agents, plugins, store and budget usage."""

    parallel_tools: frozenset[str] = frozenset()
    coordination_names = (*Wait.get_tool_names(), *Notifications.get_tool_names())

    def __init__(
        self,
        *sources: Plugin | PluginFactory,
        plugins: Iterable[Plugin | PluginFactory] = (),
        store: TeamStore | None = None,
        budgets: dict[str, Budget] | None = None,
        recorder: EventRecorder | None = None,
        termination: Termination | None = None,
        tool_schemas=None,
    ):
        self.store = MemoryStore() if store is None else store
        self.termination = termination if termination is not None else AllFinished()
        self.outcome: Outcome | None = None
        self.tool_schemas = tool_schemas or {}
        self.plugins = tuple(
            plugin if isinstance(plugin, Plugin) else plugin(self.store)
            for plugin in (*sources, *plugins)
        )
        self.recorder = EventRecorder() if recorder is None else recorder
        self.budgets = BudgetLedger(budgets, recorder=self.recorder)
        self.agents: dict[str, Agent] = {}
        self.routes = {}
        self.dispatcher = Dispatcher(self)
        self.schedule = None
        self.published_events = {
            rule.event
            for plugin in self.plugins
            if not plugin.private_events
            for rule in plugin.watchers()
        }
        self.tools = [plugin for plugin in self.plugins if plugin.get_tool_names()]
        self.summaries = [
            source for source in self.plugins if isinstance(source, EventSummary)
        ]
        for plugin in self.plugins:
            for rule in plugin.subscriptions:
                self.dispatcher.link(rule, plugin)
        for tool in self.tools:
            for name in tool.get_tool_names():
                if name in self.routes or name in self.coordination_names:
                    raise ValueError(f"Duplicate tool: {name}")
                self.routes[name] = tool

    def describe(self) -> str:
        """Return the current agents, available tools, watcher filters and configured limits."""
        return describe_mesh(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        await self.close()

    async def close(self):
        try:
            for plugin in self.plugins:
                await plugin.close()
        finally:
            for agent in self.active_agents():
                agent.finish("cancelled")
            await self.store.close()

    @property
    def events(self):
        return {rule.event for source in self.plugins for rule in source.watchers()}

    @classmethod
    async def fixed(
        cls,
        ports: Iterable[Port],
        *sources: Plugin | PluginFactory,
        plugins: Iterable[Plugin | PluginFactory] = (),
        store=None,
        budgets=None,
        recorder=None,
        termination: Termination | None = None,
        tool_schemas=None,
    ):
        """Register all peers before the first model turn. There are no child reports."""
        mesh = cls(
            *sources,
            plugins=plugins,
            store=store,
            budgets=budgets,
            recorder=recorder,
            termination=termination,
            tool_schemas=tool_schemas,
        )
        try:
            for index, port in enumerate(ports, 1):
                await mesh.bind(port, name=port.name or f"agent_{index}")
            if not mesh.agents:
                raise ValueError("A fixed team needs at least one agent")
        except BaseException:
            await mesh.close()
            raise
        return mesh

    @property
    def ports(self):
        """Resolved ports by agent ID. Each agent owns its port."""
        return {name: agent.port for name, agent in self.agents.items()}

    def active_agents(self):
        return [agent for agent in self.agents.values() if agent.is_running()]

    def parent_of(self, name):
        parent_id = self.agents[name].parent_id
        return self.agents[parent_id] if parent_id is not None else None

    def children_of(self, name):
        parent = self.agents[name]
        return [agent for agent in self.agents.values() if agent.parent_id == parent.id]

    def next_agent_id(self):
        index = len(self.agents) + 1
        while f"agent_{index}" in self.agents:
            index += 1
        return f"agent_{index}"

    async def add_agent(self, agent: Agent):
        """Register a fully configured agent after its inbox is ready."""
        if self.outcome is not None:
            raise ValueError("Rollout already ended")
        name = agent.id
        if not name or name == "all" or name in self.agents:
            raise ValueError("An agent needs a unique, non-reserved name")
        if agent.parent_id is not None and agent.parent_id not in self.agents:
            raise ValueError("Register the parent before its children")
        port = agent.port or Port()
        if port.name is not None and port.name != name:
            raise ValueError("Port and agent IDs disagree")
        port = port.resolve(name, self.tools)
        if any(w.event not in self.events for w in port.watchers):
            raise ValueError("Unknown event")
        if self.tool_schemas:
            port.schemas(agent, self.tool_schemas)
        await self.store.join(name, port.watchers)
        if self.outcome is not None:
            await self.store.finish(name)
            raise ValueError("Rollout ended during registration")
        agent.register(port, self.agents.get(agent.parent_id))
        self.agents[name] = agent
        return agent

    def schemas(self, agent=None):
        if agent is not None:
            participant = self.agents[agent]
            return participant.port.schemas(participant, self.tool_schemas)
        schemas = [a.port.schemas(a, self.tool_schemas) for a in self.agents.values()]
        if not schemas or any(item != schemas[0] for item in schemas[1:]):
            raise ValueError("Specify an agent for per-agent schemas")
        return schemas[0]

    async def join(self, name, watchers=None, *, tools=None):
        if watchers is None and tools is None:
            watchers = [
                w
                for plugin in self.plugins
                if plugin.watch_by_default
                for w in plugin.watchers()
            ]
        await self.bind(Port(watchers, name, tools=tools))

    async def bind(self, port: Port, *, name=None):
        await self.add_agent(Agent(name or port.name, starting_messages=[], port=port))

    async def check_termination(self):
        if self.outcome is not None:
            return
        outcome = self.termination.evaluate(self.agents)
        if outcome is None:
            return

        # Seal all remaining ports before yielding to another submit or spawn.
        self.outcome = outcome
        peers = self.active_agents()
        for peer in peers:
            peer.finish("team_submitted" if outcome.satisfied else "cancelled")
        self.recorder.record(
            "rollout_ended",
            policy=type(self.termination).__name__,
            satisfied=outcome.satisfied,
            submitted_by=outcome.submitted_by,
        )
        for peer in peers:
            await self.store.finish(peer.id)

    async def finish(self, name, parent=None, report=None):
        self.agents[name].finish("finished")
        await self.check_termination()
        if name in await self.store.active_members():
            for plugin in self.plugins:
                await plugin.on_finish(self, name, parent, report)
        await self.store.finish(name)

    async def watch(self, name, watch: Watch, *, enabled=True):
        """Only the harness may change notification and wait permissions."""
        if watch.event not in self.events:
            raise ValueError("Unknown event")
        port = self.agents[name].port
        tools = []
        for tool in port.tools:
            if isinstance(tool, (Wait, Notifications)):
                rules = set(tool.subscriptions)
                if enabled:
                    rules.add(watch)
                else:
                    rules.discard(watch)
                tool = replace(tool, subscriptions=tuple(rules))
            tools.append(tool)
        if not port.wait and not port.notifications:
            raise ValueError("No event consumers on this port")
        await self.store.watch(name, watch, enabled)
        self.agents[name].set_port(Port(tools=tools).resolve(name, self.tools))

    async def publish(
        self, event, sender, resource_id, *, exclude_sender=False, **data
    ):
        if event not in self.published_events:
            raise ValueError("Unknown plugin event")
        notice = {**data, "event": event, "from": sender, "resource_id": resource_id}
        await self.dispatcher.push(notice, exclude_sender=exclude_sender)

    async def deliver(self, queue, recipients, event, payload):
        """Queue private data and propagate only the public event metadata."""
        if event["event"] not in self.events:
            raise ValueError("Unknown event")
        await self.store.deliver(queue, recipients, event, payload)
        await self.dispatcher.push(event, recipients=recipients)

    async def wait(
        self, name, timeout_seconds=60, events=None, resource_id=None, sender=None
    ):
        if not self.agents[name].port.wait:
            raise ValueError("Wait unavailable")
        return await self.agents[name].port.wait.run(
            self.store, name, timeout_seconds, events, resource_id, sender
        )

    async def notifications(self, name, *, acknowledge=False):
        if not self.agents[name].port.notifications:
            return {}
        return await self.agents[name].port.notifications.read(
            self.store, name, acknowledge=acknowledge, summaries=self.summaries
        )

    async def dispatch(self, name, tool, args):
        """Exactly one result per call. Events never create independent trace turns."""
        direct = await self.execute(name, tool, args)
        return await self.tool_result(name, tool, direct)

    def accept_batch(self, agent, calls):
        """Allow a protocol to reject an entire turn before its first side effect."""
        return True

    def render_result(self, tool, result):
        return json.dumps(result, ensure_ascii=False)

    async def tool_result(self, name, tool, direct):
        if tool == "check_notifications" or not self.agents[name].port.notifications:
            return direct
        updates = await self.notifications(name)
        # Keep the direct output intact even when a tool uses a summary field name.
        if updates.keys() & direct.keys():
            return {"result": direct, **updates}
        return {**direct, **updates}

    async def execute(self, name, tool, args):
        if self.outcome is not None:
            return {"error": "Rollout already ended"}
        result = await self.dispatcher.execute(name, tool, args)
        if not self.agents[name].is_running():
            await self.check_termination()
        return result
