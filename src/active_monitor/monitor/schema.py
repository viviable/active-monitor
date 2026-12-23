"""OpenAI tool schemas generated from :class:`MonitorEnv`'s signatures + docstrings.

Same information TRL extracts (via ``transformers.utils.get_json_schema``), so
the eval-time monitor and the RL policy are prompted with identical tools.
Implemented without transformers so the core package stays light.
"""

from __future__ import annotations

import inspect
import re
import types
import typing
from typing import Any

from active_monitor.monitor.env import TOOL_NAMES, MonitorEnv

_PY2JSON = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _json_type(tp: Any) -> dict[str, Any]:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        d = _json_type(args[0]) if args else {"type": "string"}
        d["nullable"] = True
        return d
    if origin in (list, typing.List):
        (inner,) = typing.get_args(tp) or (str,)
        return {"type": "array", "items": _json_type(inner)}
    return {"type": _PY2JSON.get(tp, "string")}


def _parse_doc(doc: str) -> tuple[str, dict[str, str]]:
    doc = inspect.cleandoc(doc or "")
    desc = doc.split("\n\n", 1)[0].strip()
    args: dict[str, str] = {}
    m = re.search(r"Args:\n(.*?)(?:\n\s*\n|\nReturns:|\Z)", doc, re.S)
    if m:
        cur = None
        for line in m.group(1).splitlines():
            mm = re.match(r"\s*(\w+):\s*(.*)", line)
            if mm and line.startswith("    ") and not line.startswith("        "):
                cur = mm.group(1)
                args[cur] = mm.group(2).strip()
            elif cur and line.strip():
                args[cur] += " " + line.strip()
    return desc, args


def tool_schema(fn: Any) -> dict[str, Any]:
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)
    desc, arg_docs = _parse_doc(fn.__doc__ or "")
    props, required = {}, []
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        d = _json_type(hints.get(name, str))
        if name in arg_docs:
            d["description"] = arg_docs[name]
        props[name] = d
        if p.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "function", "function": {"name": fn.__name__, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


def tool_schemas() -> list[dict[str, Any]]:
    return [tool_schema(getattr(MonitorEnv, n)) for n in TOOL_NAMES]


TOOL_SCHEMAS = tool_schemas()
