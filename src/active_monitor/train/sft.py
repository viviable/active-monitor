"""SFT cold start for the active monitor (TRL SFTTrainer).

    accelerate launch -m active_monitor.train.sft --config configs/sft_qwen9b.yaml

Config keys:
    model:        HF model id or local path
    train_file:   JSONL from ``am sft-data`` (messages + tools)
    eval_file:    optional
    lora:         optional dict of peft.LoraConfig kwargs (omit for full fine-tuning)
    trainer:      dict passed straight to trl.SFTConfig (output_dir, learning_rate, ...)
    monitor_eval: optional, periodic agentic eval on a fixed eval set (see train/eval_callback.py)

Loss is on assistant turns only (tool outputs and prompts are masked). TRL
swaps in a training chat template with generation markers for supported
families (Qwen3 / Qwen3.5 among them); for other models set
``trainer.chat_template_path`` to a template with {% generation %} markers.

Requires the ``train`` extra.
"""

from __future__ import annotations

import argparse

import yaml


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    files = {"train": cfg["train_file"]}
    if cfg.get("eval_file"):
        files["eval"] = cfg["eval_file"]
    ds = load_dataset("json", data_files=files)
    keep = ["messages", "tools"]
    ds = ds.remove_columns([c for c in ds["train"].column_names if c not in keep])

    targs = {"assistant_only_loss": True, "max_length": 32768, "bf16": True, **cfg.get("trainer", {})}
    peft_config = None
    if cfg.get("lora"):
        from peft import LoraConfig

        peft_config = LoraConfig(task_type="CAUSAL_LM", **cfg["lora"])

    trainer = SFTTrainer(
        model=cfg["model"],
        args=SFTConfig(**targs),
        train_dataset=ds["train"],
        eval_dataset=ds.get("eval"),
        peft_config=peft_config,
    )
    from active_monitor.train.eval_callback import callbacks_from_config

    for cb in callbacks_from_config(cfg.get("monitor_eval"), default_max_tool_calls=int(cfg.get("max_tool_calls", 20)), reward=cfg.get("reward")):
        trainer.add_callback(cb.set_trainer(trainer))
    trainer.train()
    trainer.save_model(targs["output_dir"])


if __name__ == "__main__":
    main()
