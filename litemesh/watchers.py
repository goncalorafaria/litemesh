from dataclasses import dataclass


@dataclass(frozen=True)
class Watch:
    event: str
    resource_id: str | None = None
    sender: str | None = None
    external: bool = False  # This event can arrive even when every agent is waiting.

    def matches(self, event):
        return (
            self.event == event["event"]
            and (
                self.resource_id is None or self.resource_id == event.get("resource_id")
            )
            and (self.sender is None or self.sender == event.get("from"))
        )


def matching_events(events, watchers):
    """Apply filters first so a final update only replaces progress for its subscribers."""
    matched = [event for event in events if any(w.matches(event) for w in watchers)]
    hidden = {
        (event["supersedes"], event["resource_id"], event.get("from"))
        for event in matched
        if "supersedes" in event
    }
    for event in matched:
        if (event["event"], event.get("resource_id"), event.get("from")) not in hidden:
            yield event
