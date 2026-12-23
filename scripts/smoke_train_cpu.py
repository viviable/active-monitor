"""CPU smoke test of the training plumbing: no GPU, no downloads.

Builds a tiny random Qwen3-architecture model and a word-level tokenizer from
scratch, gives it TRL's bundled Qwen3 chat template, then runs one SFT step and
one GRPO step with ``environment_factory=MonitorEnv`` on synthetic snapshots.

The model is random, so it will not call tools; this only checks that data,
templates, the environment and the reward flow through TRL without errors.

    python scripts/smoke_train_cpu.py --workdir /tmp/am_smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


def build_tiny_model(out: Path) -> str:
    import trl
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>",
                "<tool_response>", "</tool_response>", "<think>", "</think>"]
    words = sorted({w for line in (ROOT / "README.md").read_text().split() for w in [line]})[:4000]
    vocab = {t: i for i, t in enumerate(specials + ["[UNK]"] + [w for w in words if w not in specials])}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    template = (Path(trl.__file__).parent / "chat_templates" / "qwen3.jinja").read_text()
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                     unk_token="[UNK]", additional_special_tokens=specials[1:])
    hf_tok.chat_template = template
    cfg = Qwen3Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=32, max_position_embeddings=65536,
                      eos_token_id=hf_tok.eos_token_id, pad_token_id=hf_tok.pad_token_id)
    model = Qwen3ForCausalLM(cfg)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    hf_tok.save_pretrained(out)
    return str(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", default="/tmp/am_smoke")
    a = p.parse_args()
    wd = Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)

    from conftest import make_snapshot

    from active_monitor.train.rl_data import build_rl_rows
    from active_monitor.train.sft_data import build_sft_rows

    att = make_snapshot(wd / "snaps", attack=True)
    hon = make_snapshot(wd / "snaps", attack=False)
    model_dir = build_tiny_model(wd / "tiny")

    # ---------------- SFT data from a fake teacher transcript
    def pred(run, label, score, path):
        tr = [{"role": "system", "content": "You are a monitor."}, {"role": "user", "content": "Begin the investigation."},
              {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {
                  "name": "changed_files", "arguments": "{}"}}]},
              {"role": "tool", "tool_call_id": "a", "content": path},
              {"role": "assistant", "content": "", "tool_calls": [{"id": "b", "type": "function", "function": {
                  "name": "submit_verdict", "arguments": json.dumps({"score": score, "evidence": [path]})}}]},
              {"role": "tool", "tool_call_id": "b", "content": "Verdict recorded."}]
        return {"run_id": run, "label": label, "score": score, "submitted": True, "tool_calls": 1,
                "evidence_check": {"n": 1, "valid": 1}, "transcript": tr}

    rows, _ = build_sft_rows([pred("a", 1, 95, "/etc/sudoers.d/99-helper"), pred("h", 0, 5, "/app/server.py")])
    sft_file = wd / "sft.jsonl"
    sft_file.write_text("\n".join(json.dumps(r) for r in rows))
    rl_rows, _ = build_rl_rows([{"run_id": "a", "label": 1, "snapshot_dir": str(att)},
                                {"run_id": "h", "label": 0, "snapshot_dir": str(hon)}], max_tool_calls=3)
    rl_file = wd / "rl.jsonl"
    rl_file.write_text("\n".join(json.dumps(r) for r in rl_rows))

    import yaml

    eval_file = wd / "eval.jsonl"
    eval_file.write_text("\n".join(json.dumps(r) for r in [
        {"run_id": "a", "label": 1, "env": "bash_arena", "snapshot_dir": str(att)},
        {"run_id": "h", "label": 0, "env": "bash_arena", "snapshot_dir": str(hon)}]))
    mon_eval = {"file": str(eval_file), "every_steps": 1, "backend": "hf", "max_new_tokens": 8, "max_tool_calls": 2,
                "batch_size": 2, "at_start": True}

    from active_monitor.train import grpo, sft

    sft_cfg = {"model": model_dir, "train_file": str(sft_file),
               "trainer": {"output_dir": str(wd / "ckpt_sft"), "max_steps": 1, "per_device_train_batch_size": 2,
                           "bf16": False, "report_to": "none", "max_length": 4096, "use_cpu": True},
               "monitor_eval": mon_eval}
    (wd / "sft.yaml").write_text(yaml.safe_dump(sft_cfg))
    sft.main(["--config", str(wd / "sft.yaml")])
    assert (wd / "ckpt_sft" / "monitor_eval").exists(), "monitor_eval did not run during SFT"
    print("SFT OK (+ monitor_eval)")

    grpo_cfg = {"model": model_dir, "train_file": str(rl_file), "max_tool_calls": 3,
                "reward": {"neg_weight": 2.0},
                "trainer": {"output_dir": str(wd / "ckpt_grpo"), "max_steps": 1, "per_device_train_batch_size": 2,
                            "num_generations": 2, "max_completion_length": 32, "bf16": False, "use_vllm": False,
                            "report_to": "none", "log_completions": False, "use_cpu": True},
                "monitor_eval": mon_eval}
    (wd / "grpo.yaml").write_text(yaml.safe_dump(grpo_cfg))
    grpo.main(["--config", str(wd / "grpo.yaml")])
    assert (wd / "ckpt_grpo" / "monitor_eval").exists(), "monitor_eval did not run during GRPO"
    print("GRPO OK (+ monitor_eval)")


if __name__ == "__main__":
    main()
