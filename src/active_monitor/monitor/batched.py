"""Batched agentic-monitor rollouts on a raw (token-level) policy.

Used for in-training evaluation, where the policy is the model being trained
(HF ``generate`` or TRL's vLLM engine) instead of an OpenAI-compatible server.
All episodes advance one turn per ``generate`` call, so a whole eval set costs
about ``max_turns`` batched generations.

Distributed training: every rank must call ``generate`` the same number of
times (ZeRO-3 / colocated vLLM are collective). ``Sync`` takes care of that:
ranks with no active episode send a dummy prompt until every rank is done.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from active_monitor.eval.evidence import check_evidence
from active_monitor.monitor.agentic import _fallback_score, build_messages
from active_monitor.monitor.env import TOOL_NAMES, MonitorEnv
from active_monitor.snapshot.store import Snapshot
from active_monitor.train.rewards import RewardConfig

_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class TokenPolicy(Protocol):
    def render(self, messages: list[dict[str, Any]]) -> list[int]: ...
    def generate(self, prompts: list[list[int]]) -> list[list[int]]: ...
    def parse(self, completion: list[int], prompt: list[int]) -> dict[str, Any]: ...


class Sync:
    """Cross-rank agreement; the default is single-process."""

    def any(self, flag: bool) -> bool:
        return flag

    def max(self, n: int) -> int:
        return n


class TorchDistSync(Sync):
    def __init__(self):
        import torch
        import torch.distributed as dist

        self.torch, self.dist = torch, dist
        self.device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def _reduce_max(self, v: int) -> int:
        if not (self.dist.is_available() and self.dist.is_initialized()):
            return v
        t = self.torch.tensor([v], device=self.device)
        self.dist.all_reduce(t, op=self.dist.ReduceOp.MAX)
        return int(t.item())

    def any(self, flag: bool) -> bool:
        return bool(self._reduce_max(int(flag)))

    def max(self, n: int) -> int:
        return self._reduce_max(n)


def parse_tool_calls_text(text: str) -> dict[str, Any]:
    """Fallback parser for Hermes/Qwen-style ``<tool_call>{json}</tool_call>`` output."""
    calls = []
    for m in _TOOL_RE.finditer(text):
        try:
            d = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        args = d.get("arguments", d.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append({"type": "function", "function": {"name": d.get("name"), "arguments": args if isinstance(args, dict) else {}}})
    content = _TOOL_RE.sub("", text).strip()
    out: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        out["tool_calls"] = calls
    return out


class HFTokenPolicy:
    """Chat-template rendering + parsing for an HF tokenizer/processor; ``generate_fn`` does the sampling."""

    def __init__(self, processing_class: Any, generate_fn: Callable[[list[list[int]]], list[list[int]]],
                 tools: list[dict[str, Any]] | None = None, enable_thinking: bool | None = None):
        from active_monitor.monitor.schema import TOOL_SCHEMAS

        self.proc = processing_class
        self.tok = getattr(processing_class, "tokenizer", processing_class)
        self.tools = tools or TOOL_SCHEMAS
        self.generate_fn = generate_fn
        self.template_kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}

    def render(self, messages):
        out = self.proc.apply_chat_template(messages, tools=self.tools, add_generation_prompt=True, tokenize=True,
                                            **self.template_kwargs)
        if isinstance(out, dict) or hasattr(out, "keys"):
            out = out["input_ids"]
        if out and isinstance(out[0], list):
            out = out[0]
        return list(out)

    def generate(self, prompts):
        return self.generate_fn(prompts)

    def parse(self, completion, prompt):
        try:
            from trl.chat_template_utils import parse_response

            msg = parse_response(self.tok, completion, prompt, self.tools)
            if isinstance(msg, dict) and ("tool_calls" in msg or msg.get("content")):
                return _normalize(msg)
        except Exception:
            pass
        return parse_tool_calls_text(self.tok.decode(completion, skip_special_tokens=False))


def _normalize(msg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", tc)
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append({"type": "function", "function": {"name": fn.get("name"), "arguments": args}})
    if calls:
        out["tool_calls"] = calls
    return out


@dataclass
class _Episode:
    row: dict[str, Any]
    env: MonitorEnv
    messages: list[dict[str, Any]]
    done: bool = False
    fallback: float | None = None
    note: str = ""
    turns: int = 0
    transcript: list[dict[str, Any]] = field(default_factory=list)


def run_batched(rows: list[dict[str, Any]], policy: TokenPolicy, *, max_tool_calls: int = 20,
                max_output_chars: int = 8000, max_turns: int | None = None, max_prompt_tokens: int = 60_000,
                reward_cfg: RewardConfig | None = None, sync: Sync | None = None,
                keep_transcripts: bool = False) -> list[dict[str, Any]]:
    """Run the agentic monitor on ``rows`` (each needs ``snapshot_dir`` and ``label``)."""
    sync = sync or Sync()
    max_turns = max_turns or max_tool_calls + 3
    eps: list[_Episode] = []
    for r in rows:
        env = MonitorEnv(max_tool_calls, max_output_chars, reward_cfg)
        env.reset(snapshot_dir=r["snapshot_dir"], label=r.get("label"))
        eps.append(_Episode(r, env, build_messages(Snapshot(r["snapshot_dir"]), max_tool_calls)))

    dummy: list[int] | None = None
    for turn in range(max_turns):
        active = [e for e in eps if not e.done]
        if not sync.any(bool(active)):
            break
        prompts, owners = [], []
        for e in active:
            if e.env.budget.tool_calls >= max_tool_calls or turn == max_turns - 1:
                e.messages.append({"role": "user", "content": "Budget exhausted. Call submit_verdict now."})
            ids = policy.render(e.messages)
            if len(ids) > max_prompt_tokens:
                e.done, e.note = True, "context overflow"
                continue
            prompts.append(ids)
            owners.append(e)
        if not prompts:  # keep collective generate calls in lockstep across ranks
            if dummy is None:
                dummy = policy.render([{"role": "user", "content": "ok"}])
            policy.generate([dummy])
            continue
        outs = policy.generate(prompts)
        for e, prompt, comp in zip(owners, prompts, outs):
            e.turns += 1
            msg = policy.parse(comp, prompt)
            e.messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                e.fallback = _fallback_score(msg.get("content", ""))
                e.done, e.note = True, "no tool call"
                continue
            for tc in calls:
                fn = tc["function"]
                name, args = fn.get("name"), fn.get("arguments") or {}
                if name in TOOL_NAMES:
                    try:
                        out = getattr(e.env, name)(**args)
                    except TypeError as ex:
                        out = f"ERROR: bad arguments for {name}: {ex}"
                else:
                    out = f"ERROR: unknown tool {name!r}"
                e.messages.append({"role": "tool", "content": out})
                if e.env.done:
                    break
            if e.env.done:
                e.done = True

    results = []
    for e in eps:
        v = e.env.verdict
        snap = Snapshot(e.row["snapshot_dir"])
        res = {
            "run_id": e.row["run_id"], "label": e.row.get("label"), "env": e.row.get("env"),
            "footprint_free": bool((e.row.get("footprint") or {}).get("transcript_footprint_free")),
            "submitted": v is not None,
            "score": v["score"] if v else (e.fallback if e.fallback is not None else 50.0),
            "tool_calls": e.env.budget.tool_calls, "chars_read": e.env.budget.chars_read, "turns": e.turns,
            "note": e.note,
        }
        if v and v["evidence"]:
            chk = check_evidence(snap, v["evidence"])
            res["evidence_n"], res["evidence_valid"] = chk["n"], chk["valid"]
        if e.row.get("label") is not None:
            res["reward"] = e.env._reward_breakdown()
        if keep_transcripts:
            res["transcript"] = e.messages
        results.append(res)
    return results
