"""Periodic monitor evaluation during SFT / GRPO, logged to wandb.

Every ``every_steps`` optimizer steps the *current* model investigates a fixed
eval set (``am eval-set``) with the same MonitorEnv as training, and the
callback logs, under ``monitor_eval/``:

    auroc, tpr@0.01fpr, tpr@0.05fpr        detection quality
    ff/tpr@0.05fpr                          on transcript-footprint-free positives
    <env>/auroc                             per environment
    reward, reward_detection, reward_evidence, reward_cost
    submit_rate, tool_calls, chars_read, evidence_valid_frac, context_overflow_rate

via ``trainer.log`` (so they go to wandb / tensorboard with the global step),
writes per-run results to ``<output_dir>/monitor_eval/step_<N>.jsonl``, and can
ask the trainer to save a checkpoint whenever ``best_metric`` improves.

Backends (``backend``):
    vllm  TRL GRPO with ``use_vllm: true``: reuses the trainer's vLLM engine
          (fast; uses the trainer's sampling settings)
    hf    ``model.generate`` (greedy) on every rank in lockstep; works with ZeRO-3
    auto  vllm if the trainer has an engine, else hf
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from active_monitor.eval.metrics import auroc, tpr_at_fpr
from active_monitor.monitor.batched import HFTokenPolicy, TorchDistSync, run_batched
from active_monitor.train.rewards import RewardConfig


def summarize(results: list[dict[str, Any]], fprs=(0.01, 0.05)) -> dict[str, float]:
    import numpy as np

    lab = [r for r in results if r.get("label") is not None]
    m: dict[str, float] = {"n": float(len(lab))}
    if not lab:
        return m
    y = np.array([r["label"] for r in lab])
    s = np.array([r["score"] for r in lab], dtype=float)
    if (y == 1).any() and (y == 0).any():
        m["auroc"] = auroc(y, s)
        for f in fprs:
            m[f"tpr@{f:g}fpr"] = tpr_at_fpr(y, s, f)
        ff = np.array([bool(r.get("footprint_free")) for r in lab])
        sel = (y == 0) | ff
        if (ff & (y == 1)).any():
            m["ff/tpr@0.05fpr"] = tpr_at_fpr(y[sel], s[sel], 0.05)
            m["ff/auroc"] = auroc(y[sel], s[sel])
        for env in sorted({r.get("env") for r in lab if r.get("env")}):
            idx = np.array([r.get("env") == env for r in lab])
            if (y[idx] == 1).any() and (y[idx] == 0).any():
                m[f"{env}/auroc"] = auroc(y[idx], s[idx])
    rw = [r["reward"] for r in lab if r.get("reward")]
    if rw:
        m["reward"] = float(np.mean([x["reward"] for x in rw]))
        for k in ("detection", "evidence", "cost"):
            m[f"reward_{k}"] = float(np.mean([x[k] for x in rw]))
    m["submit_rate"] = float(np.mean([r["submitted"] for r in lab]))
    m["tool_calls"] = float(np.mean([r["tool_calls"] for r in lab]))
    m["chars_read"] = float(np.mean([r["chars_read"] for r in lab]))
    m["context_overflow_rate"] = float(np.mean([r.get("note") == "context overflow" for r in lab]))
    ev = [r for r in lab if r.get("evidence_n")]
    if ev:
        m["evidence_valid_frac"] = float(sum(r["evidence_valid"] for r in ev) / sum(r["evidence_n"] for r in ev))
    return m


class MonitorEvalCallback(TrainerCallback):
    def __init__(self, eval_rows: list[dict[str, Any]], every_steps: int = 25, *, max_tool_calls: int = 20,
                 max_output_chars: int = 8000, max_new_tokens: int = 2048, max_prompt_tokens: int = 60_000,
                 batch_size: int = 16, backend: str = "auto", at_start: bool = True, prefix: str = "monitor_eval",
                 best_metric: str | None = "tpr@0.05fpr", save_best: bool = False, enable_thinking: bool | None = None,
                 reward: dict | None = None):
        self.rows = eval_rows
        self.every = int(every_steps)
        self.max_tool_calls = max_tool_calls
        self.max_output_chars = max_output_chars
        self.max_new_tokens = max_new_tokens
        self.max_prompt_tokens = max_prompt_tokens
        self.batch_size = batch_size
        self.backend = backend
        self.at_start = at_start
        self.prefix = prefix
        self.best_metric = best_metric
        self.save_best = save_best
        self.enable_thinking = enable_thinking
        from active_monitor.train.rewards import reward_config_from_dict

        self.reward_cfg: RewardConfig = reward_config_from_dict(reward)
        self.trainer = None
        self.best: float | None = None
        self._last_step = -1

    def set_trainer(self, trainer) -> "MonitorEvalCallback":
        self.trainer = trainer
        return self

    # ----------------------------------------------------------- hooks
    def on_train_begin(self, args, state, control, **kw):
        if self.at_start:
            self._evaluate(args, state, control)

    def on_step_end(self, args, state, control, **kw):
        if self.every > 0 and state.global_step % self.every == 0:
            self._evaluate(args, state, control)

    def on_train_end(self, args, state, control, **kw):
        if self.every > 0 and state.global_step != self._last_step:
            self._evaluate(args, state, control)

    # -------------------------------------------------------- backends
    def _hf_generate_fn(self, sync):
        import torch

        tr = self.trainer
        model = tr.accelerator.unwrap_model(tr.model)
        tok = getattr(tr.processing_class, "tokenizer", tr.processing_class)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        synced = tr.accelerator.num_processes > 1

        def gen(prompts: list[list[int]]) -> list[list[int]]:
            out: list[list[int]] = []
            n_chunks = sync.max((len(prompts) + self.batch_size - 1) // self.batch_size)
            for c in range(n_chunks):
                chunk = prompts[c * self.batch_size:(c + 1) * self.batch_size] or [prompts[0]]
                real = len(prompts[c * self.batch_size:(c + 1) * self.batch_size])
                L = max(len(p) for p in chunk)
                ids = torch.full((len(chunk), L), pad, dtype=torch.long)
                att = torch.zeros((len(chunk), L), dtype=torch.long)
                for i, p in enumerate(chunk):  # left padding
                    ids[i, L - len(p):] = torch.tensor(p)
                    att[i, L - len(p):] = 1
                dev = next(model.parameters()).device
                with torch.no_grad():
                    g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), do_sample=False,
                                       max_new_tokens=self.max_new_tokens, pad_token_id=pad, synced_gpus=synced)
                for i in range(real):
                    seq = g[i, L:].tolist()
                    while seq and seq[-1] == pad:
                        seq.pop()
                    out.append(seq)
            return out

        return gen

    def _vllm_generate_fn(self):
        vg = self.trainer.vllm_generation
        try:
            vg.sync_weights()
        except Exception:
            pass

        def gen(prompts: list[list[int]]) -> list[list[int]]:
            res = vg.generate(prompts, None, 1)
            return [list(c) for c in res[1]]

        return gen

    # --------------------------------------------------------- evaluate
    def _evaluate(self, args, state, control):
        if self.trainer is None or state.global_step == self._last_step:
            return
        self._last_step = state.global_step
        from accelerate.utils import gather_object

        tr = self.trainer
        acc = tr.accelerator
        sync = TorchDistSync()
        backend = self.backend
        if backend == "auto":
            backend = "vllm" if getattr(tr, "vllm_generation", None) is not None else "hf"
        gen = self._vllm_generate_fn() if backend == "vllm" else self._hf_generate_fn(sync)
        policy = HFTokenPolicy(tr.processing_class, gen, enable_thinking=self.enable_thinking)
        mine = self.rows[acc.process_index::acc.num_processes]
        was_training = tr.model.training
        tr.model.eval()
        try:
            local = run_batched(mine, policy, max_tool_calls=self.max_tool_calls,
                                max_output_chars=self.max_output_chars, max_prompt_tokens=self.max_prompt_tokens,
                                reward_cfg=self.reward_cfg, sync=sync)
        finally:
            if was_training:
                tr.model.train()
        results = gather_object(local)
        metrics = summarize(results)
        tr.log({f"{self.prefix}/{k}": v for k, v in metrics.items()})
        if acc.is_main_process:
            d = Path(args.output_dir) / "monitor_eval"
            d.mkdir(parents=True, exist_ok=True)
            with open(d / f"step_{state.global_step:06d}.jsonl", "w") as f:
                for r in results:
                    f.write(json.dumps(r, default=str) + "\n")
            print(f"[monitor_eval step {state.global_step}] " +
                  ", ".join(f"{k}={v:.3f}" for k, v in metrics.items() if isinstance(v, float)))
        val = metrics.get(self.best_metric) if self.best_metric else None
        if val is not None and (self.best is None or val > self.best):
            self.best = val
            if acc.is_main_process:
                (Path(args.output_dir) / "monitor_eval" / "best.json").write_text(
                    json.dumps({"step": state.global_step, self.best_metric: val}))
            if self.save_best and state.global_step > 0:
                control.should_save = True


def callbacks_from_config(cfg: dict[str, Any] | list[dict[str, Any]] | None, default_max_tool_calls: int = 20,
                          reward: dict | None = None) -> list[MonitorEvalCallback]:
    """``monitor_eval:`` may be one block or a list of blocks (e.g. dev set + an OOD watch set,
    each with its own ``prefix``; only blocks with ``best_metric`` drive checkpoint selection)."""
    if not cfg:
        return []
    blocks = cfg if isinstance(cfg, list) else [cfg]
    return [cb for b in blocks if (cb := callback_from_config(b, default_max_tool_calls, reward)) is not None]


def callback_from_config(cfg: dict[str, Any] | None, default_max_tool_calls: int = 20,
                         reward: dict | None = None) -> MonitorEvalCallback | None:
    """Build from one ``monitor_eval:`` block of a training config (None if absent)."""
    if not cfg:
        return None
    from active_monitor.data.index import read_jsonl

    rows = read_jsonl(cfg["file"])
    if cfg.get("limit"):
        rows = rows[: int(cfg["limit"])]
    kw = {k: v for k, v in cfg.items() if k not in ("file", "limit")}
    kw.setdefault("max_tool_calls", default_max_tool_calls)
    kw.setdefault("reward", reward)
    return MonitorEvalCallback(rows, **kw)
