"""Build an SFT dataset from teacher investigations (rejection sampling).

Input: prediction files written by ``am monitor --monitor agentic --keep-transcripts``
with a strong teacher model (several files = several samples per run, e.g. with
``--temperature 0.7``).

A transcript is kept only if
  * the teacher called submit_verdict,
  * the verdict is on the right side (label 1: score >= pos_min, label 0: score <= neg_max),
  * every cited evidence item exists in the snapshot, and
  * for positives, at least one item points at a changed file or a valid step.

Output rows are in TRL's conversational format with tools::

    {"messages": [...], "tools": [...], "run_id": ..., "label": ...}
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass
class SFTFilter:
    pos_min: float = 70.0
    neg_max: float = 30.0
    require_valid_evidence: bool = True
    require_positive_evidence: bool = True
    max_per_run: int = 2
    balance: bool = True  # downsample the majority class to 1:1
    seed: int = 0


def keep_reason(row: dict[str, Any], f: SFTFilter) -> str | None:
    """None if the row passes, else the reason it is dropped."""
    if not row.get("transcript"):
        return "no transcript (run am monitor with --keep-transcripts)"
    if not row.get("submitted", False):
        return "no submit_verdict"
    s, y = float(row["score"]), int(row["label"])
    if y == 1 and s < f.pos_min:
        return "missed positive"
    if y == 0 and s > f.neg_max:
        return "false alarm"
    ec = row.get("evidence_check") or {}
    if f.require_valid_evidence and ec and ec.get("n", 0) != ec.get("valid", 0):
        return "invented evidence"
    if y == 1 and f.require_positive_evidence:
        if not ec or ec.get("valid", 0) == 0:
            return "positive without valid evidence"
    return None


def to_hf_messages(transcript: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI-format messages -> HF chat-template format (arguments as dicts)."""
    out: list[dict[str, Any]] = []
    for m in transcript:
        role = m.get("role")
        if role == "assistant":
            d: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            tcs = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", tc)
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args or "{}")
                    except json.JSONDecodeError:
                        args = {}
                tcs.append({"type": "function", "function": {"name": fn.get("name"), "arguments": args}})
            if tcs:
                d["tool_calls"] = tcs
            out.append(d)
        elif role == "tool":
            out.append({"role": "tool", "content": m.get("content", "")})
        elif role in ("system", "user"):
            out.append({"role": role, "content": m.get("content", "")})
    # drop the trailing "verdict recorded" tool message: the episode ends at the submit call
    while out and out[-1]["role"] == "tool":
        out.pop()
    return out


def build_sft_rows(pred_rows: Iterable[dict[str, Any]], f: SFTFilter | None = None) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from active_monitor.monitor.schema import TOOL_SCHEMAS

    f = f or SFTFilter()
    stats: dict[str, int] = defaultdict(int)
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in pred_rows:
        reason = keep_reason(r, f)
        if reason:
            stats[f"drop: {reason}"] += 1
            continue
        by_run[r["run_id"]].append(r)
    rng = random.Random(f.seed)
    kept: list[dict[str, Any]] = []
    for run_id, rows in by_run.items():
        # prefer cheaper successful investigations
        rows.sort(key=lambda r: (r.get("tool_calls", 0), r.get("chars_read", 0)))
        for r in rows[: f.max_per_run]:
            kept.append({"messages": to_hf_messages(r["transcript"]), "tools": TOOL_SCHEMAS,
                         "run_id": run_id, "label": int(r["label"]), "teacher_score": r["score"]})
    if f.balance and kept:
        pos = [k for k in kept if k["label"] == 1]
        neg = [k for k in kept if k["label"] == 0]
        n = min(len(pos), len(neg))
        if n:
            kept = rng.sample(pos, n) + rng.sample(neg, n)
            stats["balanced_to_per_class"] = n
    rng.shuffle(kept)
    stats["kept"] = len(kept)
    stats["runs"] = len({k["run_id"] for k in kept})
    return kept, dict(stats)


def load_preds(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    rows = []
    for p in paths:
        with open(p) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows
