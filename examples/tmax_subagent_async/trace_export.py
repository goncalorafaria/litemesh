"""Translate current TMax traces to the existing RLTracer metadata format."""

from copy import deepcopy


def rltracer_episode(episode, task_id):
    result = deepcopy(episode)
    result["run"] = {"work": {"step": 1, "type": "eval"}}
    for trace in result["traces"]:
        info = trace["info"]
        info["group_id"] = task_id
        current = info["tmax"]
        info["society"] = {
            **current,
            "initial": current["members"],
            "final": current["members"],
            "discovery": current["terminal"],
        }
    return result
