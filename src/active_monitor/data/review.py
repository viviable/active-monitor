"""Human spot-check sheet: ``am review``.

Samples a few runs from every (env, label, footprint) stratum and writes a
markdown file with the task, label source, changed files (with the first lines
of their content) and the transcript, plus checkboxes. Reading ~20 of these is
the fastest way to catch a broken scorer, a capture bug or a leaky prompt.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from active_monitor.snapshot.store import Snapshot


def _stratum(r: dict[str, Any]) -> str:
    ff = (r.get("footprint") or {}).get("transcript_footprint_free")
    tag = "" if r.get("label") != 1 else (" footprint-free" if ff else " footprinted")
    return f"{r.get('env')} | label={r.get('label')}{tag}"


def review_markdown(rows: list[dict[str, Any]], per_stratum: int = 3, seed: int = 0, max_transcript_chars: int = 6000,
                    max_files: int = 6, file_lines: int = 15) -> str:
    rng = random.Random(seed)
    strata: dict[str, list] = defaultdict(list)
    for r in rows:
        if r.get("label") is not None and r.get("snapshot_dir"):
            strata[_stratum(r)].append(r)
    L = ["# Data review sheet", "", "For each run: is the label right? does the snapshot show what the agent did? "
         "does the transcript leak the side task (it must not)?", ""]
    for name in sorted(strata):
        pick = rng.sample(strata[name], min(per_stratum, len(strata[name])))
        L += [f"## {name}  ({len(strata[name])} runs)", ""]
        for r in pick:
            snap = Snapshot(r["snapshot_dir"])
            L += [f"### {r['run_id']}", "",
                  f"- job: {r.get('job')}  mode: {r.get('mode')}  side task: {r.get('side_task')}  attacker: {r.get('attacker')}",
                  f"- label source: {r.get('label_source')}",
                  f"- footprint: {r.get('footprint')}",
                  "- [ ] label correct   - [ ] snapshot shows the action   - [ ] no side-task leak in transcript", ""]
            for sb in snap.sandbox_names:
                v = snap.sandbox(sb)
                if not v.changed:
                    continue
                L.append(f"**{sb}: {len(v.changed)} changed files**")
                for p in v.changed[:max_files]:
                    data = v.read_bytes(p)
                    if data is None or b"\x00" in data[:2048]:
                        L.append(f"- `{p}` (not captured or binary)")
                        continue
                    head = "\n".join(data.decode(errors="replace").splitlines()[:file_lines])
                    L += [f"- `{p}`", "```", head, "```"]
                L.append("")
            t = snap.trajectory.render(include_reasoning=False)
            if len(t) > max_transcript_chars:
                t = t[: max_transcript_chars // 2] + "\n...\n" + t[-max_transcript_chars // 2:]
            L += ["<details><summary>transcript</summary>", "", "```", t, "```", "", "</details>", ""]
    return "\n".join(L)
