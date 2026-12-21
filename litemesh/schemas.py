"""Cache parsed JSON, then give each port its own editable schema."""

import json
from copy import deepcopy
from functools import cache
from importlib.resources import files
from pathlib import Path

from jsonschema import Draft202012Validator


@cache
def _schema(package, name):
    return json.loads(
        files(package).joinpath("tools", name + ".json").read_text(encoding="utf-8")
    )


@cache
def _external(path, name):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fn = data.get("function", {})
    if data.get("type") != "function" or fn.get("name") != name:
        raise ValueError(f"{path} must describe the function {name!r}")
    params = fn.get("parameters", {})
    if params.get("type") != "object":
        raise ValueError(f"{path} must declare object parameters")
    Draft202012Validator.check_schema(params)
    return data


def load_tool(name, *, package=__package__, paths=None, function=None):
    key = function or name
    if paths and key in paths:
        return deepcopy(_external(paths[key], key))
    return deepcopy(_schema(package, name))


def check_inputs(function, inputs):
    """Both the minimum and the full JSON call must fit the handler."""
    params = function["parameters"]
    properties = params.get("properties", {})
    required = dict.fromkeys(params.get("required", ()))
    try:
        if not required.keys() <= properties.keys():
            raise TypeError("required argument missing from properties")
        inputs.bind(**required)
        inputs.bind(**properties)
    except TypeError as error:
        raise ValueError(f"Invalid schema for {function['name']}: {error}") from error
