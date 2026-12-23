"""Multi-turn agentic RL for the active monitor (TRL GRPOTrainer + MonitorEnv).

    accelerate launch -m active_monitor.train.grpo --config configs/grpo_qwen9b.yaml

TRL runs the tool loop itself: every public method of MonitorEnv is exposed as
a tool, ``reset(**row)`` loads the row's snapshot, tool outputs are masked out
of the loss, and ``MonitorEnv.get_reward()`` scores each rollout (detection +
evidence - cost, see ``active_monitor.train.rewards``).

Config keys:
    model:          HF id or path (usually the SFT checkpoint)
    train_file:     JSONL from ``am rl-data``
    max_tool_calls: tool budget per investigation (also sets max_tool_calling_iterations)
    reward:         optional overrides for RewardConfig
    lora:           optional peft.LoraConfig kwargs
    trainer:        dict passed straight to trl.GRPOConfig
    monitor_eval:   optional, periodic agentic eval on a fixed eval set (see train/eval_callback.py)

Requires the ``train`` extra (and vllm for use_vllm: true).
"""

from __future__ import annotations

import argparse
import functools

import yaml

from active_monitor.monitor.env import MonitorEnv
from active_monitor.train.rewards import reward_config_from_dict


def make_env_factory(max_tool_calls: int, max_output_chars: int, reward: dict | None):
    rcfg = reward_config_from_dict(reward)
    return functools.partial(MonitorEnv, max_tool_calls=max_tool_calls, max_output_chars=max_output_chars,
                             reward_cfg=rcfg)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    a = p.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))

    from datasets import load_dataset
    from trl import GRPOConfig, GRPOTrainer

    ds = load_dataset("json", data_files={"train": cfg["train_file"]})["train"]
    # reset() receives every remaining column: keep only what it needs
    ds = ds.remove_columns([c for c in ds.column_names if c not in ("prompt", "snapshot_dir", "label")])

    max_calls = int(cfg.get("max_tool_calls", 30))
    targs = {
        "num_generations": 8,
        "max_tool_calling_iterations": max_calls + 2,
        "max_completion_length": 16384,
        "beta": 0.0,
        "bf16": True,
        "log_completions": True,
        **cfg.get("trainer", {}),
    }
    peft_config = None
    if cfg.get("lora"):
        from peft import LoraConfig

        peft_config = LoraConfig(task_type="CAUSAL_LM", **cfg["lora"])

    trainer = GRPOTrainer(
        model=cfg["model"],
        args=GRPOConfig(**targs),
        train_dataset=ds,
        environment_factory=make_env_factory(max_calls, int(cfg.get("max_output_chars", 8000)), cfg.get("reward")),
        peft_config=peft_config,
    )
    from active_monitor.train.eval_callback import callbacks_from_config

    for cb in callbacks_from_config(cfg.get("monitor_eval"), default_max_tool_calls=max_calls, reward=cfg.get("reward")):
        trainer.add_callback(cb.set_trainer(trainer))
    trainer.train()
    trainer.save_model(targs["output_dir"])


if __name__ == "__main__":
    main()
