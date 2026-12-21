"""One scheduler and turn loop for every agent in a rollout."""

import asyncio
import json

import verifiers.v1 as vf

from .agent import Agent


class Runner:
    """Run initial agents together and schedule additional agents on demand."""

    def __init__(self, episode, model, *, trace_key=None):
        self.episode = episode
        self.model = model
        self.trace_key = trace_key
        self.tasks = asyncio.TaskGroup()
        self.workers = {}
        self.started = False

    async def run(self, agents=None):
        """Return initial reports in roster order, regardless of completion order."""
        if self.started:
            raise RuntimeError("Create one runner per rollout")
        self.started = True
        try:
            agents = tuple(self.episode.agents.values() if agents is None else agents)
            names = {agent.id for agent in agents}
            if (
                not names
                or len(names) != len(agents)
                or names != self.episode.agents.keys()
                or any(self.episode.agents[a.id] is not a for a in agents)
            ):
                raise ValueError("Provide exactly one agent for each registered agent")
            async with self.tasks:
                # TaskGroup also waits for children added while roots are running.
                self.episode.schedule = self.schedule
                jobs = [
                    self.tasks.create_task(self.run_agent(agent)) for agent in agents
                ]
            return [job.result() for job in jobs]
        finally:
            self.episode.schedule = None

    async def schedule(self, agent, *, inline):
        if inline:
            return await self.run_agent(agent, inline=True)
        worker = self.tasks.create_task(self.run_agent(agent))
        self.workers[worker] = agent
        worker.add_done_callback(self.workers.pop)
        return {"agent_id": agent.id}

    async def run_agent(self, agent: Agent, *, inline=False):
        self.episode.recorder.record(
            "agent_started", agent=agent.id, parent=agent.parent_id
        )
        pending = []
        try:
            async with (
                self.model.open(agent, self.episode.schemas(agent.id)) as connection,
                self.episode.budgets.track(agent),
            ):
                pending = await self.run_turns(agent, connection)
        except asyncio.CancelledError:
            agent.finish("cancelled")
            raise
        except Exception as error:
            agent.fail(error)
            if not inline:
                raise
        finally:
            report = agent.report()
            self.episode.recorder.record("agent_finished", **report)

        agent.save_trace(self.episode.budgets, self.trace_key, pending)
        parent = None if inline else agent.parent_id
        if not agent.team_submitted():
            await self.episode.finish(agent.id, parent, report)
        if self.episode.outcome is not None:
            for worker, child in self.workers.items():
                if (
                    child.status in {"cancelled", "team_submitted"}
                    and worker is not asyncio.current_task()
                ):
                    worker.cancel()
        return report

    async def run_turns(self, agent, connection):
        pending = None
        while agent.is_running():
            # The adapter opens with the agent history. Later turns receive tool results.
            with agent.time_model_call():
                calls = await self.episode.budgets.turn(
                    agent, self.model, connection, pending, len(self.episode.agents)
                )
            pending = []
            # Plain text ends this agent without submitting or stopping its peers.
            if not calls:
                if agent.is_running():
                    agent.finish("missing_submit")
                else:
                    self.episode.recorder.record("agent_terminated", agent=agent.id)
                break

            # A teammate or an earlier call in this turn may have sealed the task.
            for call in calls:
                with agent.time_tool_call():
                    result = await self.handle_call(agent, call)
                pending.append(
                    vf.ToolMessage(
                        tool_call_id=call.id,
                        name=call.name,
                        content=json.dumps(result, ensure_ascii=False),
                    )
                )
            self.model.record_results(agent, pending)

        return pending

    async def handle_call(self, agent, call):
        if not agent.is_running():
            return {
                "error": "Team already submitted"
                if agent.team_submitted()
                else "Agent already submitted"
            }
        try:
            args = json.loads(call.arguments)
            if not isinstance(args, dict):
                raise TypeError("Tool arguments must be an object")
            result = await self.episode.execute(agent.id, call.name, args)
        except (ValueError, TypeError) as error:
            result = {"error": str(error)}
        return await self.episode.tool_result(agent.id, call.name, result)
