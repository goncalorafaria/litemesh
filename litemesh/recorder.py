"""One chronological history per rollout, independent of agent notifications."""

import time
from copy import deepcopy


class EventRecorder:
    def __init__(self):
        self._events = []

    def record(self, event, **fields):
        # Tool arguments and research progress can change after the call.
        self._events.append({"event": event, "time": time.time(), **deepcopy(fields)})

    def snapshot(self):
        return deepcopy(self._events)
