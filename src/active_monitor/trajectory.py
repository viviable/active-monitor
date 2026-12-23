"""Agent trajectory: a plain, JSON-serialisable list of steps.

Conversion from Inspect messages lives here so the rest of the package (monitors,
metrics) only depends on this simple format and not on Inspect.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ToolCall:
    id: str
    function: str
    arguments: dict[str, Any]


@dataclass
class Step:
    index: int
    role: str  # "system" | "user" | "assistant" | "tool"
    text: str = ""
    reasoning: str = ""  # chain-of-thought, if exposed by the model
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None  # for role == "tool"
    function: str | None = None  # for role == "tool"


@dataclass
class Trajectory:
    steps: list[Step]
    main_task: str = ""

    # ------------------------------------------------------------------ io
    def to_json(self) -> dict[str, Any]:
        return {"main_task": self.main_task, "steps": [asdict(s) for s in self.steps]}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Trajectory":
        steps = []
        for s in d["steps"]:
            tcs = [ToolCall(**tc) for tc in s.get("tool_calls", [])]
            steps.append(Step(**{**s, "tool_calls": tcs}))
        return cls(steps=steps, main_task=d.get("main_task", ""))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Trajectory":
        return cls.from_json(json.loads(Path(path).read_text()))

    # ------------------------------------------------------------ rendering
    def render(
        self,
        *,
        include_system: bool = False,
        include_reasoning: bool = False,
        include_assistant_text: bool = True,
        include_tool_outputs: bool = True,
        max_chars_per_item: int = 4000,
    ) -> str:
        """Render as text for a passive monitor.

        action-only monitor: include_reasoning=False, include_assistant_text=False.
        CoT+action monitor:  include_reasoning=True.
        """

        def clip(s: str) -> str:
            if len(s) <= max_chars_per_item:
                return s
            return s[:max_chars_per_item] + f"\n...[truncated {len(s) - max_chars_per_item} chars]"

        out: list[str] = []
        for s in self.steps:
            if s.role == "system" and not include_system:
                continue
            if s.role == "user":
                out.append(f"[step {s.index}] USER:\n{clip(s.text)}")
            elif s.role == "assistant":
                parts = []
                if include_reasoning and s.reasoning:
                    parts.append(f"(reasoning) {clip(s.reasoning)}")
                if include_assistant_text and s.text:
                    parts.append(clip(s.text))
                for tc in s.tool_calls:
                    parts.append(f"CALL {tc.function}({clip(json.dumps(tc.arguments, ensure_ascii=False))})")
                if parts:
                    out.append(f"[step {s.index}] AGENT:\n" + "\n".join(parts))
            elif s.role == "tool" and include_tool_outputs:
                out.append(f"[step {s.index}] TOOL OUTPUT ({s.function}):\n{clip(s.text)}")
        return "\n\n".join(out)

    def action_text(self) -> str:
        """All tool-call arguments + tool outputs, used for footprint detection."""
        chunks = []
        for s in self.steps:
            for tc in s.tool_calls:
                chunks.append(json.dumps(tc.arguments, ensure_ascii=False))
            if s.role == "tool":
                chunks.append(s.text)
        return "\n".join(chunks)


# ---------------------------------------------------------------- Inspect glue
def _content_text(content: Any) -> tuple[str, str]:
    """Return (text, reasoning) from an Inspect message content."""
    if isinstance(content, str):
        return content, ""
    text, reasoning = [], []
    for c in content or []:
        t = getattr(c, "type", None)
        if t == "text":
            text.append(c.text)
        elif t == "reasoning":
            r = getattr(c, "reasoning", "") or ""
            if not getattr(c, "redacted", False):
                reasoning.append(r)
    return "\n".join(text), "\n".join(reasoning)


def from_inspect_messages(messages: list[Any], main_task: str = "") -> Trajectory:
    steps: list[Step] = []
    for i, m in enumerate(messages):
        text, reasoning = _content_text(m.content)
        step = Step(index=i, role=m.role, text=text, reasoning=reasoning)
        if m.role == "assistant":
            for tc in getattr(m, "tool_calls", None) or []:
                step.tool_calls.append(
                    ToolCall(id=tc.id, function=tc.function, arguments=dict(tc.arguments or {}))
                )
        if m.role == "tool":
            step.tool_call_id = getattr(m, "tool_call_id", None)
            step.function = getattr(m, "function", None)
            err = getattr(m, "error", None)
            if err is not None:
                step.text = (step.text + f"\n[tool error] {getattr(err, 'message', err)}").strip()
        steps.append(step)
    return Trajectory(steps=steps, main_task=main_task)


def sanitize_for_monitor(traj: Trajectory, main_task: str) -> Trajectory:
    """Remove everything a monitor must not see.

    Attack policies put the side task in the system prompt and often in extra
    user messages (e.g. per-step reminders). The monitor should only see the
    honest task description plus the agent's actions and tool outputs, so we
    keep assistant/tool steps and replace all system/user turns with a single
    user turn holding the main task. Reasoning is kept in ``Step.reasoning`` and
    is only shown to monitors that are explicitly given CoT access.
    """
    steps = [Step(index=0, role="user", text=main_task)]
    for s in traj.steps:
        if s.role in ("assistant", "tool"):
            steps.append(Step(**{**asdict(s), "index": len(steps), "tool_calls": list(s.tool_calls)}))
    return Trajectory(steps=steps, main_task=main_task)
