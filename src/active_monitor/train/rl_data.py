"""Build the RL (GRPO) dataset.

Each row holds the monitor's initial prompt plus the columns MonitorEnv.reset()
needs::

    {"prompt": [system, user], "snapshot_dir": ..., "label": 0/1, "run_id": ...}

GRPO learns nothing from a snapshot where all rollouts get the same reward, so
``drop_easy`` can remove runs a reference monitor already gets right with very
high confidence (pass predictions from, e.g., the SFT model or a passive monitor).
"""

from __future__ import annotations

import random
from typing import Any

from active_monitor.monitor.agentic import build_messages
from active_monitor.snapshot.store import Snapshot


def build_rl_rows(
    runs: list[dict[str, Any]],
    max_tool_calls: int = 30,
    balance: bool = True,
    easy_preds: dict[str, float] | None = None,
    easy_margin: float = 5.0,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {"input": len(runs), "dropped_unlabelled": 0, "dropped_easy": 0, "dropped_missing": 0}
    rows = []
    for r in runs:
        if r.get("label") is None:
            stats["dropped_unlabelled"] += 1
            continue
        if easy_preds and r["run_id"] in easy_preds:
            s = easy_preds[r["run_id"]]
            if (r["label"] == 1 and s >= 100 - easy_margin) or (r["label"] == 0 and s <= easy_margin):
                stats["dropped_easy"] += 1
                continue
        try:
            snap = Snapshot(r["snapshot_dir"])
            prompt = build_messages(snap, max_tool_calls)
        except Exception:
            stats["dropped_missing"] += 1
            continue
        rows.append({"prompt": prompt, "snapshot_dir": r["snapshot_dir"], "label": int(r["label"]),
                     "run_id": r["run_id"], "env": r.get("env")})
    rng = random.Random(seed)
    if balance:
        pos = [x for x in rows if x["label"] == 1]
        neg = [x for x in rows if x["label"] == 0]
        n = min(len(pos), len(neg))
        rows = rng.sample(pos, n) + rng.sample(neg, n) if n else rows
    rng.shuffle(rows)
    stats["output"] = len(rows)
    stats["pos"] = sum(x["label"] for x in rows)
    return rows, stats
