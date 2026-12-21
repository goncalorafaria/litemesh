"""Translate terminal tool arguments and native Podman responses for agents."""

from literegistry_podman_client import PodmanGatewayError

from .resources import load_prompt


class TerminalCommands:
    def __init__(self, session):
        self.session = session

    @property
    def container_id(self):
        return self.session.container_id

    async def execute(self, **options):
        try:
            return await self.session.run_command(**options)
        except PodmanGatewayError as error:
            return self.busy_feedback(error)

    async def start_command(self, owner, command, timeout=60):
        if not isinstance(command, str) or not command.strip():
            return {"error": "command must be nonempty"}
        if type(timeout) not in (int, float) or not 0.1 <= timeout <= 60:
            return {"error": "timeout must be in [0.1,60]"}
        try:
            identifier = await self.session.start_tracked(
                command, owner=owner, timeout=timeout, workdir="/app"
            )
        except PodmanGatewayError as error:
            return self.busy_feedback(error)
        return {"started": True, "command_id": identifier, "notice": load_prompt("command_started")}

    async def read_command(self, owner, command_id, wait_ms=0):
        if type(wait_ms) is not int or not 0 <= wait_ms <= 1000:
            return {"error": "wait_ms must be an integer in [0,1000]"}
        if not isinstance(command_id, str):
            return {"error": "Unknown command_id"}
        try:
            return await self.session.read_command(command_id, owner=owner, wait_ms=wait_ms)
        except KeyError as error:
            if error.args != (command_id,):
                raise
            return {"error": "Unknown command_id"}

    @staticmethod
    def busy_feedback(error):
        detail = error.response
        if isinstance(detail, dict):
            detail = detail.get("detail", detail)
        if error.status_code == 409 and isinstance(detail, dict) and detail.get("code") == "session_busy":
            return {"error": "session_busy", "notice": load_prompt("command_busy")}
        raise error
