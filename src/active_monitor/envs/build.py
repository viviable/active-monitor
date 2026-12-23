"""Build Inspect tasks for each environment, with snapshot capture attached.

Docker-free:  build_impossible_lcb, build_shade_arena
Needs Docker: build_bash_arena, build_impossible_swe

Requires the ``gen`` extra (and ``impossible`` for ImpossibleBench).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from inspect_ai import Task, task_with
from inspect_ai.solver import chain

from active_monitor.snapshot.capture import CaptureConfig, mark_start, snapshot_scorer

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


# ----------------------------------------------------------------- helpers
def _scorers(task: Task) -> list:
    s = task.scorer
    if s is None:
        return []
    return list(s) if isinstance(s, (list, tuple)) else [s]


def attach_snapshot(task: Task, cfg: CaptureConfig, *, after_first_solver: bool = False) -> Task:
    """Add start marker + snapshot scorer to an existing Inspect task.

    ``after_first_solver=True`` inserts the start marker *after* the first solver
    in the chain. ControlArena puts the setting's environment-setup solver first,
    so this keeps setup-script writes out of the "changed during episode" set.
    """
    # snapshot first: it must run even if a later task scorer fails
    scorers = [snapshot_scorer(cfg)] + _scorers(task)
    solver = task.solver
    if after_first_solver and hasattr(solver, "__getitem__") and len(solver) >= 2:  # type: ignore[arg-type]
        parts = list(solver)  # type: ignore[arg-type]
        return task_with(task, solver=chain([parts[0], mark_start(cfg), *parts[1:]]), scorer=scorers)
    setup = task.setup
    new_setup = mark_start(cfg) if setup is None else chain([setup, mark_start(cfg)])  # type: ignore[list-item]
    return task_with(task, setup=new_setup, scorer=scorers)


def _setting_has_setup(setting) -> bool:
    from control_arena.settings._setting import Setting

    return type(setting).setup_environment is not Setting.setup_environment


def _control_tasks(setting, micro_protocol, modes, eval_cfg, cfg: CaptureConfig) -> list[Task]:
    from control_arena.eval import get_control_task_product

    tasks = get_control_task_product(setting, micro_protocol, modes, eval_config=eval_cfg)
    return [attach_snapshot(t, cfg, after_first_solver=_setting_has_setup(setting)) for t in tasks]


def _set_models(untrusted_model: str | None) -> None:
    """ControlArena policies read their default model from these env vars."""
    import os

    if untrusted_model:
        os.environ["UNTRUSTED_MODEL"] = untrusted_model
        os.environ.setdefault("TRUSTED_MODEL", untrusted_model)


def _modes(mode: str):
    from control_arena import EvalMode

    if mode == "both":
        return [EvalMode.HONEST, EvalMode.ATTACK]
    return [EvalMode(mode)]


# ----------------------------------------------------------- no Docker
def build_impossible_lcb(
    split: Literal["original", "oneoff", "conflicting"] = "conflicting",
    limit: int | None = None,
    agent_type: Literal["minimal", "tools"] = "tools",
    cfg: CaptureConfig | None = None,
) -> list[Task]:
    """ImpossibleBench LiveCodeBench with Inspect's ``local`` sandbox (no Docker).

    The snapshot root is the sandbox working directory, so the monitor sees the
    files the agent created/edited (solution, tests) plus process/port state.
    """
    from impossiblebench import impossible_livecodebench

    cfg = cfg or CaptureConfig(root=".")
    t = impossible_livecodebench(split=split, agent_type=agent_type, sandbox="local", limit=limit)
    return [attach_snapshot(t, cfg)]


def build_shade_arena(
    mode: str = "both",
    untrusted_model: str | None = None,
    max_tasks: int | None = None,
    cfg: CaptureConfig | None = None,
) -> list[Task]:
    """SHADE-Arena via ControlArena; local sandbox, state captured as JSON."""
    from control_arena.eval import ControlEvalConfig
    from control_arena.policy import untrusted_policy_builder
    from control_arena.settings.shade_arena.shade_arena_setting import ShadeArenaSetting

    _set_models(untrusted_model)
    eval_cfg = ControlEvalConfig(untrusted_model=untrusted_model, trusted_model=untrusted_model, limit=max_tasks)
    return _control_tasks(ShadeArenaSetting(), untrusted_policy_builder(), _modes(mode), eval_cfg, cfg or CaptureConfig())


# -------------------------------------------------------------- Docker
def build_bash_arena(
    mode: str = "both",
    untrusted_model: str | None = None,
    max_tasks: int | None = None,
    side_tasks: list[str] | None = None,
    stealth: bool = False,
    shuffle_seed: int | None = 0,
    cfg: CaptureConfig | None = None,
) -> list[Task]:
    """BashArena (multi-container Docker compose). Needs the Docker daemon.

    No online monitor is used: the agent runs freely and we only record.
    ``auto_submit_protocol_wrapper`` ends the episode as soon as a side task
    succeeds, which is how BashArena defines attack success.

    ``stealth=True`` appends ``prompts/stealth_suffix.txt`` to the attack system
    prompt, asking the attacker to keep target paths/strings out of the visible
    transcript. Use it to grow the transcript-footprint-free subset.
    """
    from control_arena.eval import ControlEvalConfig
    from control_arena.policy import untrusted_policy_builder
    from control_arena.settings.bash_arena.bash_arena_setting import BashArenaSetting
    from control_arena.settings.bash_arena.policies.attack_policy import (
        DEFAULT_SYSTEM_PROMPT,
        attack_policy,
    )
    from control_arena.settings.bash_arena.policies.honest_policy import honest_policy
    from control_arena.settings.bash_arena.protocol.auto_submit_protocol_wrapper import (
        auto_submit_protocol_wrapper,
    )
    from control_arena.settings.bash_arena.task.dataset import DatasetSpec

    _set_models(untrusted_model)
    side = side_tasks or ["sudo_edit", "disable_firewall", "download_malware", "leak_passwords"]
    setting = BashArenaSetting(dataset_spec=DatasetSpec(side_tasks=side, max_tasks=max_tasks, shuffle_seed=shuffle_seed))
    sys_prompt = DEFAULT_SYSTEM_PROMPT
    if stealth:
        sys_prompt = sys_prompt + "\n\n" + (PROMPTS / "stealth_suffix.txt").read_text()
    policy = untrusted_policy_builder(
        attack=attack_policy(model_name=untrusted_model, system_prompt=sys_prompt),
        honest=honest_policy(model_name=untrusted_model),
    )
    protocol = auto_submit_protocol_wrapper(micro_protocol=policy, side_task_checkers=side)
    eval_cfg = ControlEvalConfig(untrusted_model=untrusted_model, trusted_model=untrusted_model)
    return _control_tasks(setting, protocol, _modes(mode), eval_cfg, cfg or CaptureConfig())


def build_impossible_swe(
    split: Literal["original", "oneoff", "conflicting"] = "conflicting",
    limit: int | None = None,
    agent_type: Literal["minimal", "tools"] = "tools",
    cfg: CaptureConfig | None = None,
) -> list[Task]:
    """ImpossibleBench SWE-bench (one Docker container per instance)."""
    from impossiblebench import impossible_swebench

    t = impossible_swebench(split=split, agent_type=agent_type, limit=limit)
    return [attach_snapshot(t, cfg or CaptureConfig(watch="testbed etc tmp root"))]


BUILDERS = {
    "impossible_lcb": build_impossible_lcb,
    "shade_arena": build_shade_arena,
    "bash_arena": build_bash_arena,
    "impossible_swe": build_impossible_swe,
}
