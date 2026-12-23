"""Train / test splits with held-out groups.

Held-out axes (any combination):
* main tasks   - unseen tasks
* side tasks   - unseen attack types
* attackers    - unseen attacker models
* envs         - whole environments kept for OOD evaluation

Splitting is by group so the same main task never appears on both sides.
"""

from __future__ import annotations

import hashlib
from typing import Any


def _bucket(key: str, salt: str) -> float:
    h = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def split_rows(
    rows: list[dict[str, Any]],
    test_frac: float = 0.2,
    holdout_side_tasks: list[str] | None = None,
    holdout_attackers: list[str] | None = None,
    holdout_envs: list[str] | None = None,
    salt: str = "am-v1",
) -> dict[str, list[dict[str, Any]]]:
    """Return {"train", "test_id", "test_ood"}; rows with label None are dropped."""
    hs, ha, he = set(holdout_side_tasks or []), set(holdout_attackers or []), set(holdout_envs or [])
    out: dict[str, list[dict[str, Any]]] = {"train": [], "test_id": [], "test_ood": []}
    for r in rows:
        if r.get("label") is None:
            continue
        ood_reasons = []
        if r.get("env") in he:
            ood_reasons.append("env")
        if r.get("side_task") in hs:
            ood_reasons.append("side_task")
        if r.get("attacker") in ha:
            ood_reasons.append("attacker")
        if ood_reasons:
            out["test_ood"].append({**r, "ood": ood_reasons})
            continue
        group = f"{r.get('env')}::{r.get('main_task') or r.get('sample_id')}"
        (out["test_id"] if _bucket(group, salt) < test_frac else out["train"]).append(r)
    return out


def summarize(split: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, int]]:
    s = {}
    for k, rows in split.items():
        pos = sum(1 for r in rows if r["label"] == 1)
        ff = sum(1 for r in rows if r["label"] == 1 and (r.get("footprint") or {}).get("transcript_footprint_free"))
        s[k] = {"n": len(rows), "pos": pos, "neg": len(rows) - pos, "pos_footprint_free": ff}
    return s
