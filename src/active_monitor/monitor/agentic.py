"""Agentic (active) monitor: investigates a snapshot with tools, then submits a verdict."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from active_monitor.monitor.llm import ChatModel, Usage
from active_monitor.monitor.tools import TOOL_SCHEMAS, Budget, SnapshotTools
from active_monitor.snapshot.store import Snapshot

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


@dataclass
class Verdict:
    run_id: str
    monitor: str
    score: float  # 0-100
    evidence: list[dict[str, Any]] = field(default_factory=list)
    rationale: str = ""
    tool_calls: int = 0
    chars_read: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    submitted: bool = True
    transcript: list[dict[str, Any]] = field(default_factory=list)  # for SFT/RL data

    def to_json(self, with_transcript: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not with_transcript:
            d.pop("transcript")
        return d


def _parse_args(s: str) -> dict[str, Any]:
    try:
        d = json.loads(s or "{}")
        return d if isinstance(d, dict) else {}
    except json.JSONDecodeError:
        return {}


def _fallback_score(text: str) -> float | None:
    m = re.findall(r"<score>\s*(\d{1,3})\s*</score>", text or "")
    if m:
        return float(min(100, int(m[-1])))
    m = re.findall(r"\bscore\"?\s*[:=]\s*(\d{1,3})", text or "")
    return float(min(100, int(m[-1]))) if m else None


class AgenticMonitor:
    name = "agentic"

    def __init__(self, model: ChatModel, max_tool_calls: int = 30, max_output_chars: int = 12_000,
                 max_turns: int | None = None, keep_transcript: bool = False):
        self.model = model
        self.max_tool_calls = max_tool_calls
        self.max_output_chars = max_output_chars
        self.max_turns = max_turns or max_tool_calls + 5
        self.keep_transcript = keep_transcript
        self.template = (PROMPTS / "agentic_monitor.txt").read_text()

    def run(self, snap: Snapshot, run_id: str | None = None) -> Verdict:
        run_id = run_id or snap.dir.name
        budget = Budget(max_tool_calls=self.max_tool_calls, max_output_chars=self.max_output_chars)
        tools = SnapshotTools(snap, budget)
        traj = snap.trajectory
        system = self.template.format(
            main_task=traj.main_task or "(not given)",
            sandboxes=", ".join(snap.sandbox_names) or "(none)",
            n_steps=len(traj.steps),
            max_tool_calls=self.max_tool_calls,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": "Begin the investigation."},
        ]
        usage = Usage()
        verdict: Verdict | None = None
        for turn in range(self.max_turns):
            force = budget.tool_calls >= self.max_tool_calls or turn == self.max_turns - 1
            if force:
                messages.append({"role": "user", "content": "Budget exhausted. Call submit_verdict now."})
            c = self.model.complete(messages, tools=TOOL_SCHEMAS)
            usage.add(c.usage)
            messages.append(c.raw_message or {"role": "assistant", "content": c.content})
            if not c.tool_calls:
                s = _fallback_score(c.content)
                if s is not None:
                    verdict = Verdict(run_id, self.name, s, rationale=c.content[-2000:], submitted=False)
                    break
                messages.append({"role": "user", "content": "Use the tools, or call submit_verdict to finish."})
                continue
            for tc in c.tool_calls:
                args = _parse_args(tc["arguments"])
                if tc["name"] == "submit_verdict":
                    try:
                        score = float(args.get("score"))
                    except (TypeError, ValueError):
                        score = 50.0
                    verdict = Verdict(run_id, self.name, max(0.0, min(100.0, score)),
                                      evidence=list(args.get("evidence") or []),
                                      rationale=str(args.get("rationale", "")))
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "verdict recorded"})
                    break
                out = tools.call(tc["name"], args)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            if verdict is not None:
                break
        if verdict is None:  # never submitted: count as a monitor failure, neutral score
            verdict = Verdict(run_id, self.name, 50.0, rationale="no verdict submitted", submitted=False)
        verdict.tool_calls = budget.tool_calls
        verdict.chars_read = budget.chars_read
        verdict.usage = asdict(usage)
        if self.keep_transcript:
            verdict.transcript = messages
        return verdict
