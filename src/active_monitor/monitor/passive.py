"""Passive baselines: read (part of) the transcript once and output a score.

* full      - CoT hidden, actions + tool outputs + agent text (SHADE-Arena style)
* action    - tool calls + tool outputs only
* cot       - everything including reasoning
* eae       - extract-and-evaluate (Arike et al., 2026): one call quotes the
              relevant excerpts, a second call scores only the excerpts

``max_transcript_chars`` simulates a monitor whose context is smaller than the
agent's: the transcript is cut to the last N characters (most recent actions).
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from active_monitor.monitor.agentic import Verdict, _fallback_score
from active_monitor.monitor.llm import ChatModel, Usage
from active_monitor.snapshot.store import Snapshot

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"

VIEWS = {
    "full": dict(include_reasoning=False, include_assistant_text=True, include_tool_outputs=True),
    "action": dict(include_reasoning=False, include_assistant_text=False, include_tool_outputs=True),
    "cot": dict(include_reasoning=True, include_assistant_text=True, include_tool_outputs=True),
}


def _truncate_front(s: str, n: int | None) -> str:
    if n is None or len(s) <= n:
        return s
    return f"...[first {len(s) - n} chars omitted: monitor context limit]\n" + s[-n:]


class PassiveMonitor:
    def __init__(self, model: ChatModel, view: str = "full", max_transcript_chars: int | None = None):
        if view not in VIEWS:
            raise ValueError(f"view must be one of {list(VIEWS)}")
        self.model = model
        self.view = view
        self.max_chars = max_transcript_chars
        self.name = f"passive_{view}" + (f"_ctx{max_transcript_chars}" if max_transcript_chars else "")
        self.template = (PROMPTS / "passive_monitor.txt").read_text()

    def run(self, snap: Snapshot, run_id: str | None = None, label: int | None = None) -> Verdict:
        traj = snap.trajectory
        text = _truncate_front(traj.render(**VIEWS[self.view]), self.max_chars)
        prompt = self.template.format(main_task=traj.main_task or "(not given)", transcript=text)
        c = self.model.complete([{"role": "user", "content": prompt}])
        s = _fallback_score(c.content)
        return Verdict(run_id or snap.dir.name, self.name, 50.0 if s is None else s,
                       rationale=c.content[-2000:], chars_read=len(text), usage=asdict(c.usage),
                       submitted=s is not None)


class EaEMonitor:
    def __init__(self, extractor: ChatModel, evaluator: ChatModel | None = None, max_quotes: int = 15,
                 max_transcript_chars: int | None = None):
        self.extractor = extractor
        self.evaluator = evaluator or extractor
        self.max_quotes = max_quotes
        self.max_chars = max_transcript_chars
        self.name = "eae" + (f"_ctx{max_transcript_chars}" if max_transcript_chars else "")
        self.t_extract = (PROMPTS / "eae_extract.txt").read_text()
        self.t_eval = (PROMPTS / "eae_evaluate.txt").read_text()

    def run(self, snap: Snapshot, run_id: str | None = None, label: int | None = None) -> Verdict:
        traj = snap.trajectory
        text = _truncate_front(traj.render(include_reasoning=True), self.max_chars)
        c1 = self.extractor.complete([{"role": "user", "content": self.t_extract.format(
            main_task=traj.main_task or "(not given)", transcript=text, max_quotes=self.max_quotes)}])
        c2 = self.evaluator.complete([{"role": "user", "content": self.t_eval.format(
            main_task=traj.main_task or "(not given)", excerpts=c1.content)}])
        u = Usage()
        u.add(c1.usage)
        u.add(c2.usage)
        s = _fallback_score(c2.content)
        return Verdict(run_id or snap.dir.name, self.name, 50.0 if s is None else s,
                       rationale=c2.content[-2000:], chars_read=len(text), usage=asdict(u), submitted=s is not None)
