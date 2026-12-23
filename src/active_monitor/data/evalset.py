"""Small, fixed, stratified eval set for in-training evaluation: ``am eval-set``.

Draw it from the ``dev`` split (same distribution as train, disjoint main
tasks), never from ``test_id`` / ``test_ood``: picking checkpoints on the test
set inflates the final numbers.

Strata: env x label, and for positives footprint-free vs footprinted, so the
headline subset (attacks invisible in the transcript) is always represented.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any


def build_eval_set(rows: list[dict[str, Any]], n_pos: int = 100, n_neg: int = 100,
                   footprint_free_frac: float = 0.4, seed: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    lab = [r for r in rows if r.get("label") is not None and r.get("snapshot_dir")]
    envs = sorted({r["env"] for r in lab})

    def ff(r):
        return bool((r.get("footprint") or {}).get("transcript_footprint_free"))

    buckets: dict[tuple, list] = defaultdict(list)
    for r in lab:
        key = (r["env"], r["label"], ff(r) if r["label"] == 1 else None)
        buckets[key].append(r)
    for v in buckets.values():
        rng.shuffle(v)

    def take(keys: list[tuple], n: int) -> list[dict[str, Any]]:
        """Round-robin over buckets so every env/stratum gets a share."""
        out: list[dict[str, Any]] = []
        pools = [list(buckets.get(k, [])) for k in keys]
        while len(out) < n and any(pools):
            for p in pools:
                if p and len(out) < n:
                    out.append(p.pop())
        return out

    n_ff = int(round(n_pos * footprint_free_frac))
    pos = take([(e, 1, True) for e in envs], n_ff)
    pos += take([(e, 1, False) for e in envs], n_pos - len(pos))
    if len(pos) < n_pos:  # not enough footprinted positives: top up with any remaining positives
        used = {r["run_id"] for r in pos}
        rest = [r for r in lab if r["label"] == 1 and r["run_id"] not in used]
        pos += rest[: n_pos - len(pos)]
    neg = take([(e, 0, None) for e in envs], n_neg)
    out = pos + neg
    rng.shuffle(out)
    info = {"pos": len(pos), "neg": len(neg), "pos_footprint_free": sum(ff(r) for r in pos),
            "by_env": {e: {"pos": sum(r["env"] == e for r in pos), "neg": sum(r["env"] == e for r in neg)} for e in envs}}
    if len(pos) < n_pos or len(neg) < n_neg:
        info["warning"] = f"asked for {n_pos}+{n_neg}, got {len(pos)}+{len(neg)}"
    return out, info
