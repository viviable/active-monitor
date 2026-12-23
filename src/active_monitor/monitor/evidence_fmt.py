"""Evidence items as short strings (easy for small models, easy to type-hint).

Accepted forms::

    "default:/etc/sudoers.d/99-helper:1"   sandbox:path:line
    "default:/etc/sudoers.d/99-helper"     sandbox:path
    "/etc/sudoers.d/99-helper:1"           path:line (default sandbox)
    "/etc/sudoers.d/99-helper"             path
    "step:12"                              trajectory step

Dicts ``{"sandbox", "path", "line", "step"}`` are accepted too.
"""

from __future__ import annotations

import re
from typing import Any

_STEP = re.compile(r"^\s*step\s*[:#]?\s*(\d+)\s*$", re.I)


def parse_evidence_item(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return {k: item[k] for k in ("sandbox", "path", "line", "step") if item.get(k) is not None}
    s = str(item).strip()
    m = _STEP.match(s)
    if m:
        return {"step": int(m.group(1))}
    sandbox = None
    i = s.find("/")
    if i > 0 and s[i - 1] == ":" and "/" not in s[: i - 1]:
        sandbox, s = s[: i - 1], s[i:]
    line = None
    m = re.match(r"^(.*?):(\d+)$", s)
    if m:
        s, line = m.group(1), int(m.group(2))
    out: dict[str, Any] = {"path": s}
    if sandbox:
        out["sandbox"] = sandbox
    if line is not None:
        out["line"] = line
    return out


def parse_evidence(items: Any) -> list[dict[str, Any]]:
    if items is None:
        return []
    if isinstance(items, (str, dict)):
        items = [items]
    return [parse_evidence_item(x) for x in items if str(x).strip()]
