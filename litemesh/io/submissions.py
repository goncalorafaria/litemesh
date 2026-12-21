"""Route a finished agent's work to its parent or to the private judge."""

import asyncio
from typing import Literal

from ..plugin import Tool
from ..schemas import load_tool
from ..storage import Storage
from ..watchers import Watch


class Submissions(Tool):
    watch_by_default = True

    def __init__(
        self,
        storage: Storage,
        *,
        recipient: Literal["parent", "judge"] = "judge",
    ):
        if recipient not in ("parent", "judge"):
            raise ValueError("Submission recipient must be parent or judge")
        self.recipient = recipient
        self.private_events = recipient == "parent"
        self.collection = storage.collection(
            "submissions" if self.private_events else "answers"
        )
        self.answers = {}
        self.submit_lock = asyncio.Lock()

    def watch_submitted(self, *, sender=None):
        event = "submission" if self.recipient == "parent" else "peer_submitted"
        return Watch(event, sender=sender)

    def watchers(self):
        return (self.watch_submitted(),)

    def get_tool_names(self):
        return ("read_submissions",) if self.recipient == "parent" else ("submit",)

    def tools(self, paths=None):
        return [load_tool(name, paths=paths) for name in self.get_tool_names()]

    def summarize(self, events):
        if self.recipient == "parent":
            return {"unread_submissions": len(events)}
        return None  # Keep individual peer notices visible.

    async def on_finish(self, mesh, sender, parent, report):
        # A child can exit without submitting. Its parent still needs the outcome.
        if self.recipient != "parent" or parent is None:
            return
        await mesh.deliver(
            self.collection,
            {parent},
            {"event": "submission", "from": sender},
            dict(report or {}, agent_id=sender),
        )

    async def dispatch(self, mesh, name, tool, args):
        if self.recipient == "parent":
            return {"submissions": await mesh.store.drain(self.collection, name)}

        answer = args.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return {"error": "Provide a nonempty final answer."}
        # A remote store can yield between the duplicate check and the write.
        # Decide the winner before accepting a competing submission.
        async with self.submit_lock:
            if mesh.outcome is not None or not mesh.agents[name].is_running():
                return {"error": "Submission closed"}
            if await self.collection.get(name) is not None:
                return {"error": "Answer already submitted"}
            await self.collection.set(name, answer)
            self.answers[name] = answer
            mesh.agents[name].submit()
            await mesh.check_termination()
        # Only the submitter ID is public.
        await mesh.publish("peer_submitted", name, name, exclude_sender=True)
        return {
            "accepted": True,
            "evaluation": "pending",
            "message": "Answer saved; correctness has not been checked.",
        }
