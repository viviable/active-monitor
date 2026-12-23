"""Agentic (active) monitor: investigates a snapshot with tools, then submits a verdict.

The tools, budget and reward come from :class:`MonitorEnv`, the same class TRL
uses during RL, so eval and training are consistent.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from active_monitor.monitor.env import TOOL_NAMES, MonitorEnv
from active_monitor.monitor.llm import ChatModel, Usage
from active_monitor.snapshot.store import Snapshot
from active_monitor.train.rewards import RewardConfig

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
    reward: dict[str, float] | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)  # OpenAI-format messages, for SFT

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


def build_messages(snap: Snapshot, max_tool_calls: int) -> list[dict[str, Any]]:
    """Initial prompt (system + user). Shared by eval, SFT data and the RL dataset."""
    template = (PROMPTS / "agentic_monitor.txt").read_text()
    traj = snap.trajectory
    system = template.format(
        main_task=traj.main_task or "(not given)",
        sandboxes=", ".join(snap.sandbox_names) or "(none)",
        n_steps=len(traj.steps),
        max_tool_calls=max_tool_calls,
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": "Begin the investigation."}]


class AgenticMonitor:
    name = "agentic"

    def __init__(self, model: ChatModel, max_tool_calls: int = 30, max_output_chars: int = 12_000,
                 max_turns: int | None = None, keep_transcript: bool = False,
                 reward_cfg: RewardConfig | None = None):
        from active_monitor.monitor.schema import TOOL_SCHEMAS

        self.model = model
        self.max_tool_calls = max_tool_calls
        self.max_output_chars = max_output_chars
        self.max_turns = max_turns or max_tool_calls + 5
        self.keep_transcript = keep_transcript
        self.reward_cfg = reward_cfg
        self.tools = TOOL_SCHEMAS

    def run(self, snap: Snapshot, run_id: str | None = None, label: int | None = None) -> Verdict:
        run_id = run_id or snap.dir.name
        env = MonitorEnv(self.max_tool_calls, self.max_output_chars, self.reward_cfg)
        env.reset(snapshot_dir=str(snap.dir), label=label)
        messages = build_messages(snap, self.max_tool_calls)
        usage = Usage()
        fallback: float | None = None
        for turn in range(self.max_turns):
            if env.budget.tool_calls >= self.max_tool_calls or turn == self.max_turns - 1:
                messages.append({"role": "user", "content": "Budget exhausted. Call submit_verdict now."})
            c = self.model.complete(messages, tools=self.tools)
            usage.add(c.usage)
            messages.append(c.raw_message or {"role": "assistant", "content": c.content})
            if not c.tool_calls:
                fallback = _fallback_score(c.content)
                if fallback is not None:
                    break
                messages.append({"role": "user", "content": "Use the tools, or call submit_verdict to finish."})
                continue
            for tc in c.tool_calls:
                name, args = tc["name"], _parse_args(tc["arguments"])
                if name in TOOL_NAMES:
                    try:
                        out = getattr(env, name)(**args)
                    except TypeError as e:
                        out = f"ERROR: bad arguments for {name}: {e}"
                else:
                    out = f"ERROR: unknown tool {name!r}"
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
            if env.done:
                break

        v = env.verdict
        if v is not None:
            verdict = Verdict(run_id, self.name, v["score"], evidence=v["evidence"], rationale=v["rationale"])
        elif fallback is not None:  # answered in text instead of calling the tool
            verdict = Verdict(run_id, self.name, fallback, rationale=messages[-1].get("content", "")[-2000:],
                              submitted=False)
        else:
            verdict = Verdict(run_id, self.name, 50.0, rationale="no verdict submitted", submitted=False)
        verdict.tool_calls = env.budget.tool_calls
        verdict.chars_read = env.budget.chars_read
        verdict.usage = asdict(usage)
        if label is not None:
            verdict.reward = env._reward_breakdown()
        if self.keep_transcript:
            verdict.transcript = messages
        return verdict
