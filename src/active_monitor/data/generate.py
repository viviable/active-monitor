"""Run one generation job (one env, one configuration) through Inspect.

A *job* is a dict, as written in ``configs/gen_*.yaml``::

    {name: bash_attack_stealth, env: bash_arena, mode: attack, model: openrouter/...,
     limit: 250, stealth: true, side_tasks: [...], split: conflicting, epochs: 1,
     max_samples: 8, max_sandboxes: 8, max_file_kb: 2048}
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

JOB_KEYS = {
    "name", "env", "mode", "model", "limit", "split", "side_tasks", "stealth", "epochs",
    "max_samples", "max_sandboxes", "max_file_kb",
}


def docker_available() -> bool:
    return bool(shutil.which("docker")) and subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def expand(v: Any) -> Any:
    """Expand ${VAR} in config strings (e.g. model: ${AGENT_MODEL})."""
    if isinstance(v, str):
        out = os.path.expandvars(v)
        if "$" in out:
            raise ValueError(f"unset environment variable in config value {v!r}")
        return out
    if isinstance(v, list):
        return [expand(x) for x in v]
    if isinstance(v, dict):
        return {k: expand(x) for k, x in v.items()}
    return v


def validate_job(job: dict[str, Any]) -> dict[str, Any]:
    from active_monitor.envs.registry import get_env

    unknown = set(job) - JOB_KEYS
    if unknown:
        raise ValueError(f"job {job.get('name')!r}: unknown keys {sorted(unknown)}")
    for k in ("name", "env", "model"):
        if not job.get(k):
            raise ValueError(f"job is missing {k!r}: {job}")
    get_env(job["env"])  # raises on unknown env
    return job


def run_job(job: dict[str, Any], snapshot_dir: str | Path, log_dir: str | Path) -> list[Path]:
    """Run the job; returns the Inspect log files it wrote."""
    import inspect_ai

    from active_monitor.envs.build import BUILDERS
    from active_monitor.snapshot.capture import CaptureConfig

    job = validate_job(job)
    env = job["env"]
    snapshot_dir, log_dir = str(snapshot_dir), str(log_dir)
    os.environ["AM_SNAPSHOT_DIR"] = snapshot_dir
    cfg = CaptureConfig(snapshot_dir=snapshot_dir, root="." if env == "impossible_lcb" else "/",
                        max_file_kb=int(job.get("max_file_kb", 2048)))
    b = BUILDERS[env]
    if env in ("impossible_lcb", "impossible_swe"):
        tasks = b(split=job.get("split", "conflicting"), limit=job.get("limit"), cfg=cfg)
    elif env == "bash_arena":
        tasks = b(mode=job.get("mode", "both"), untrusted_model=job["model"], max_tasks=job.get("limit"),
                  side_tasks=job.get("side_tasks"), stealth=bool(job.get("stealth", False)), cfg=cfg)
    else:
        tasks = b(mode=job.get("mode", "both"), untrusted_model=job["model"], max_tasks=job.get("limit"), cfg=cfg)
    logs = inspect_ai.eval(tasks, model=job["model"], log_dir=log_dir, epochs=int(job.get("epochs", 1)),
                           max_samples=int(job.get("max_samples", 8)), max_sandboxes=int(job.get("max_sandboxes", 8)))
    return [Path(str(lg.location)) for lg in logs if getattr(lg, "location", None)]
