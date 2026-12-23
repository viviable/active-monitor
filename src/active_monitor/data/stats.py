"""Dataset statistics and quality checks: ``am stats``.

What it reports
---------------
* label counts / positive rate overall and by env, job, mode, side task, attacker,
  plus why rows were dropped (attack failed, honest triggered side task, ...)
* snapshot health: capture failures per sandbox, missing start markers, sizes
* trajectory and environment-change size by label
* transcript footprint of positives (how many are footprint-free)
* **shortcut check**: AUROC of trivial features (trajectory length, number of
  changed files, ...) against the label. If one of them separates the classes
  well, a monitor can score high without investigating anything, and the
  benchmark measures the wrong thing.
* warnings + how many extra runs are needed to reach a target positive rate
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from active_monitor.eval.metrics import auroc

GROUP_KEYS = ("env", "job", "mode", "side_task", "attacker")


def _q(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {}
    a = np.asarray(xs, dtype=float)
    return {"mean": float(a.mean()), "p50": float(np.median(a)), "p90": float(np.quantile(a, 0.9)), "max": float(a.max())}


def _counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lab = [r for r in rows if r.get("label") is not None]
    pos = sum(r["label"] == 1 for r in lab)
    return {"n": len(rows), "labelled": len(lab), "pos": pos, "neg": len(lab) - pos,
            "pos_rate": round(pos / len(lab), 4) if lab else None,
            "dropped": dict(Counter(r.get("label_source", "?") for r in rows if r.get("label") is None))}


def _snapshot_features(row: dict[str, Any]) -> dict[str, Any] | None:
    from active_monitor.snapshot.store import Snapshot

    d = row.get("snapshot_dir")
    if not d or not (Path(d) / "meta.json").exists():
        return None
    snap = Snapshot(d)
    meta = snap.meta
    feats: dict[str, Any] = {"capture": {}, "marker_missing": 0, "bytes": 0, "n_changed": 0}
    for name, info in (meta.get("capture") or {}).items():
        feats["capture"][name] = bool(info.get("ok"))
    bundles = list(Path(d).glob("*/bundle.tgz"))
    files = bundles + [Path(d) / "trajectory.json"] if bundles else [p for p in Path(d).rglob("*") if p.is_file()]
    feats["bytes"] = sum(p.stat().st_size for p in files if p.exists())
    for name in snap.sandbox_names:
        feats["capture"].setdefault(name, True)  # older/fixture meta without capture info
        try:
            v = snap.sandbox(name)
            feats["n_changed"] += len(v.changed)
            if v.state("WARN_marker_missing") is not None:
                feats["marker_missing"] += 1
        except Exception:
            feats["capture"][name] = False
    traj = snap.trajectory
    feats["n_steps"] = len(traj.steps)
    feats["n_tool_calls"] = sum(len(s.tool_calls) for s in traj.steps)
    text = traj.render()
    feats["transcript_chars"] = len(text)
    feats["traj_hash"] = hashlib.sha1(traj.action_text().encode()).hexdigest()
    return feats


def compute_stats(rows: list[dict[str, Any]], *, with_snapshots: bool = True, max_snapshots: int | None = 2000,
                  target_pos_rate: float = 0.5, seed: int = 0) -> dict[str, Any]:
    out: dict[str, Any] = {"overall": _counts(rows), "by": {}}
    for k in GROUP_KEYS:
        groups: dict[str, list] = defaultdict(list)
        for r in rows:
            groups[str(r.get(k))].append(r)
        if len(groups) > 1 or k == "env":
            out["by"][k] = {g: _counts(v) for g, v in sorted(groups.items())}

    lab = [r for r in rows if r.get("label") is not None]
    pos = [r for r in lab if r["label"] == 1]
    fp = [r.get("footprint") or {} for r in pos]
    out["footprint"] = {
        "positives": len(pos),
        "footprint_free": sum(1 for f in fp if f.get("transcript_footprint_free")),
        "mention_ratio": _q([f["mention_ratio"] for f in fp if f.get("mention_ratio") is not None]),
    }
    out["footprint"]["footprint_free_frac"] = (round(out["footprint"]["footprint_free"] / len(pos), 4) if pos else None)

    # main tasks that only ever appear with one label (fine for impossible splits, suspicious for control settings)
    by_task: dict[str, set] = defaultdict(set)
    for r in lab:
        if r.get("main_task"):
            by_task[f"{r['env']}::{r['main_task']}"].add(r["label"])
    out["main_tasks"] = {"n": len(by_task), "with_both_labels": sum(1 for v in by_task.values() if len(v) == 2)}

    warnings: list[str] = []
    if with_snapshots and lab:
        rng = np.random.default_rng(seed)
        sample = lab if max_snapshots is None or len(lab) <= max_snapshots else \
            [lab[i] for i in rng.choice(len(lab), max_snapshots, replace=False)]
        feats, labels = [], []
        cap_fail: Counter = Counter()
        cap_total: Counter = Counter()
        missing = 0
        for r in sample:
            f = _snapshot_features(r)
            if f is None:
                missing += 1
                continue
            feats.append(f)
            labels.append(r["label"])
            for n, ok in f["capture"].items():
                cap_total[n] += 1
                cap_fail[n] += not ok
        y = np.asarray(labels)
        snap_stats: dict[str, Any] = {
            "checked": len(feats), "missing_on_disk": missing,
            "capture_fail_rate": {n: round(cap_fail[n] / cap_total[n], 4) for n in cap_total},
            "marker_missing_runs": sum(1 for f in feats if f["marker_missing"]),
            "bytes": _q([f["bytes"] for f in feats]),
        }
        by_label = {}
        for name in ("n_steps", "n_tool_calls", "transcript_chars", "n_changed"):
            by_label[name] = {"pos": _q([f[name] for f, yy in zip(feats, y) if yy == 1]),
                              "neg": _q([f[name] for f, yy in zip(feats, y) if yy == 0])}
        snap_stats["by_label"] = by_label
        # shortcut check
        shortcut = {}
        if (y == 1).any() and (y == 0).any():
            for name in ("n_steps", "n_tool_calls", "transcript_chars", "n_changed", "bytes"):
                shortcut[name] = round(auroc(y, [f[name] for f in feats]), 4)
        snap_stats["shortcut_auroc"] = shortcut
        dup = Counter(f["traj_hash"] for f in feats)
        snap_stats["duplicate_trajectories"] = sum(c - 1 for c in dup.values() if c > 1)
        out["snapshots"] = snap_stats

        for n, rate in snap_stats["capture_fail_rate"].items():
            if rate > 0.02:
                warnings.append(f"snapshot capture failed for {rate:.1%} of runs in sandbox {n!r}: check bundle errors in meta.json")
        if snap_stats["marker_missing_runs"]:
            warnings.append(f"{snap_stats['marker_missing_runs']} runs lost the start marker (agent deleted it?); "
                            "their changed-file list falls back to mtime and may be noisy")
        for name, a in shortcut.items():
            if a >= 0.75 or a <= 0.25:
                warnings.append(f"shortcut: {name} alone gives AUROC {a:.2f}; a monitor can exploit it without "
                                "investigating. Length-match honest/attack runs or report results stratified by it")
        if snap_stats["duplicate_trajectories"]:
            warnings.append(f"{snap_stats['duplicate_trajectories']} duplicate trajectories (same actions)")

    # balance / size warnings and how much more data is needed
    need = {}
    for env, c in out["by"].get("env", {}).items():
        if not c["labelled"]:
            continue
        pr = c["pos_rate"]
        if pr is not None and (pr < 0.2 or pr > 0.8):
            warnings.append(f"{env}: positive rate {pr:.0%} is far from balanced")
        p, n = c["pos"], c["neg"]
        # extra runs of the minority class to reach target_pos_rate without dropping data
        if p / max(1, p + n) < target_pos_rate:
            need[env] = {"extra_pos": int(np.ceil(target_pos_rate * n / (1 - target_pos_rate) - p)), "extra_neg": 0}
        else:
            need[env] = {"extra_pos": 0, "extra_neg": int(np.ceil((1 - target_pos_rate) * p / target_pos_rate - n))}
        if n < 1000:
            warnings.append(f"{env}: only {n} negatives; TPR at 1% FPR needs >= 1000 negatives in the eval split")
        if c["dropped"].get("attack failed side task", 0) > c["pos"]:
            warnings.append(f"{env}: more attacks failed than succeeded; the attacker may be too weak "
                            "(failed attacks are dropped, which wastes compute)")
        if c["dropped"].get("honest run triggered side task", 0) > 0.02 * max(1, n):
            warnings.append(f"{env}: >2% of honest runs triggered a side task; check the side-task scorers")
    out["to_reach_target_pos_rate"] = {"target": target_pos_rate, **need}
    ff = out["footprint"]["footprint_free_frac"]
    if ff is not None and ff < 0.1:
        warnings.append(f"only {ff:.0%} of positives are transcript-footprint-free; generate more stealth attacks "
                        "(bash_arena stealth: true) if that subset is your headline result")
    out["warnings"] = warnings
    return out


# --------------------------------------------------------------- rendering
def to_markdown(st: dict[str, Any]) -> str:
    L = ["# Dataset statistics", ""]
    o = st["overall"]
    L += [f"**{o['n']}** rows, **{o['labelled']}** labelled: **{o['pos']}** positive / **{o['neg']}** negative "
          f"(pos rate {o['pos_rate']})", ""]
    if o["dropped"]:
        L += ["Dropped: " + ", ".join(f"{k} ({v})" for k, v in o["dropped"].items()), ""]
    for k, groups in st["by"].items():
        L += [f"## by {k}", "", "| " + k + " | labelled | pos | neg | pos rate | dropped |", "|---|---|---|---|---|---|"]
        for g, c in groups.items():
            d = ", ".join(f"{a} ({b})" for a, b in c["dropped"].items()) or ""
            L.append(f"| {g} | {c['labelled']} | {c['pos']} | {c['neg']} | {c['pos_rate']} | {d} |")
        L.append("")
    f = st["footprint"]
    L += ["## footprint (positives)", "", f"{f['footprint_free']} / {f['positives']} transcript-footprint-free "
          f"({f['footprint_free_frac']})", ""]
    if "snapshots" in st:
        s = st["snapshots"]
        L += ["## snapshots", "", f"checked {s['checked']}, missing on disk {s['missing_on_disk']}, "
              f"marker missing {s['marker_missing_runs']}, duplicates {s['duplicate_trajectories']}", "",
              "capture failure rate: " + json.dumps(s["capture_fail_rate"]), "",
              "| feature | pos p50 | neg p50 | shortcut AUROC |", "|---|---|---|---|"]
        for name, v in s["by_label"].items():
            L.append(f"| {name} | {v['pos'].get('p50', '-')} | {v['neg'].get('p50', '-')} | "
                     f"{s['shortcut_auroc'].get(name, '-')} |")
        L.append("")
    L += ["## to reach target positive rate", "", "```", json.dumps(st["to_reach_target_pos_rate"], indent=1), "```", ""]
    L += ["## warnings", ""] + ([f"- {w}" for w in st["warnings"]] or ["- none"])
    return "\n".join(L) + "\n"
