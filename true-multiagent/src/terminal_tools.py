"""Select a terminal backend and route terminal tools while recording metrics."""

from .environments import terminal, terminal_streaming


class TerminalTools:
    def __init__(self, row, backend, *, members, events):
        adapters = {
            "concurrent": terminal.TerminalEpisode,
            "native_streaming": terminal_streaming.StreamingTerminalEpisode,
        }
        try:
            adapter = adapters[backend]
        except KeyError:
            raise ValueError(f"Unsupported terminal backend: {backend}") from None
        self.episode = adapter(row)
        self.members = members
        self.events = events

    def get_tool_names(self):
        return tuple(sorted(self.episode.tool_names))

    def tools(self):
        return self.episode.tools()

    async def dispatch(self, name, tool, request):
        experiment = self.episode
        members, events = self.members, self.events
        previous_milestones = len(experiment.milestones[name])
        result = await experiment.dispatch(name, tool, request)
        for milestone in experiment.milestones[name][previous_milestones:]:
            milestone["team_output_tokens"] = sum(
                (
                    t.num_output_tokens
                    for t in (
                        member.trace
                        for member in members.values()
                        if member.trace is not None
                    )
                )
            )
            milestone["team_input_tokens"] = sum(
                (
                    t.num_input_tokens
                    for t in (
                        member.trace
                        for member in members.values()
                        if member.trace is not None
                    )
                )
            )
        events.append(
            {
                "event": "terminal_tool",
                "agent": name,
                "tool": tool,
                "arguments": request,
                "progress": experiment.metrics(name),
            }
        )
        return result
