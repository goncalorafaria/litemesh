"""Model-facing tools for the native buffered Podman client."""

from ..resources import load_prompt, load_tool
from .terminal import TerminalEpisode


class StreamingTerminalEpisode(TerminalEpisode):
    tool_names = {"bash_start", "bash_read", "submit"}
    command_execution = "native_buffered_streaming"

    def tools(self):
        return [load_tool("bash_start"), load_tool("bash_read"), load_tool("submit")]

    def system_prompt(self):
        return load_prompt("terminal_streaming")

    async def dispatch(self, name, kind, request):
        if kind == "submit":
            return await super().dispatch(name, kind, request)
        if name not in self.calls:
            raise ValueError("Unknown participant")
        if self.sealed:
            return {
                "error": "The team already submitted; no more task tools are accepted"
            }
        self.calls[name] += 1
        try:
            if kind == "bash_start":
                return await self.client.start_command(
                    name, request.get("command"), request.get("timeout", 60)
                )
            if kind == "bash_read":
                return await self.client.read_command(
                    name, request.get("command_id"), request.get("wait_ms", 0)
                )
            return {"error": "Unknown terminal tool"}
        except Exception as error:
            self.failure = f"{type(error).__name__}: {error}"
            raise
