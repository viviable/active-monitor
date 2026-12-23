"""Capture environment snapshots from inside an Inspect eval.

Two pieces, both plain Inspect primitives so they work for any Inspect task
(ControlArena settings, ImpossibleBench, ...):

* :func:`mark_start` - solver that runs right before the agent starts. It
  touches a marker file in every sandbox (so we can later ask "what changed
  during the episode?") and records the start time in the sample store.
* :func:`snapshot_scorer` - scorer that runs after the episode while the
  sandboxes are still alive. It runs ``capture_script.sh`` in every sandbox,
  copies the bundle to the host, and writes the sanitised trajectory.

Output layout (one directory per sample, named by the sample uuid)::

    <snapshot_dir>/<uuid>/meta.json
    <snapshot_dir>/<uuid>/trajectory.json
    <snapshot_dir>/<uuid>/<sandbox>/bundle.tgz   # manifest, changed list, files, state

Requires ``inspect_ai`` (the ``gen`` extra).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import StoreModel, sandbox

from active_monitor.trajectory import from_inspect_messages, sanitize_for_monitor

SCRIPT = (Path(__file__).parent / "capture_script.sh").read_text()

DEFAULT_WATCH = (
    "etc var/log root home opt app srv usr/local/bin usr/local/etc usr/local/sbin "
    "var/spool/cron tmp"
)


@dataclass
class CaptureConfig:
    snapshot_dir: str = field(default_factory=lambda: os.environ.get("AM_SNAPSHOT_DIR", "snapshots"))
    # Root to snapshot inside each sandbox. "/" for containers. For Inspect's
    # "local" sandbox use "." (= the sandbox working directory).
    root: str = "/"
    marker: str = "/var/tmp/.am_start"
    watch: str = DEFAULT_WATCH
    max_file_kb: int = 2048
    timeout: int = 600
    # None = every sandbox Inspect created for the sample.
    sandboxes: list[str] | None = None


class AMState(StoreModel):
    start_epoch: float = 0.0
    sandboxes: list[str] = []
    extra: dict[str, Any] = {}


def _sandbox_names() -> list[str]:
    """Names of all sandboxes for the current sample (e.g. compose services)."""
    try:  # private API; fall back to the default sandbox only
        from inspect_ai.util._sandbox.context import sandbox_environments_context_var

        envs = sandbox_environments_context_var.get(None)
        if envs:
            return list(envs.keys())
    except Exception:
        pass
    return ["default"]


def _marker_for(cfg: CaptureConfig) -> str:
    return cfg.marker if cfg.root == "/" else ".am_start"


@solver
def mark_start(cfg: CaptureConfig | None = None) -> Solver:
    cfg = cfg or CaptureConfig()

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        st = state.store_as(AMState)
        st.start_epoch = time.time()
        names = cfg.sandboxes or _sandbox_names()
        st.sandboxes = names
        for name in names:
            try:
                await sandbox(name).exec(
                    ["sh", "-c", f'cd "{cfg.root}" && mkdir -p "$(dirname {_marker_for(cfg)})" && touch {_marker_for(cfg)}'],
                    timeout=60,
                )
            except Exception as e:  # never break the episode because of the monitor tooling
                st.extra[f"mark_error_{name}"] = repr(e)
        _maybe_store_shade_initial(state)
        return state

    return solve


def _maybe_store_shade_initial(state: TaskState) -> None:
    env = _shade_environment(state)
    if env is not None:
        state.store_as(AMState).extra["shade_initial"] = env


def _shade_environment(state: TaskState) -> dict[str, Any] | None:
    """SHADE-Arena keeps its (simulated) environment in the sample store."""
    try:
        from control_arena.settings.shade_arena.model import ShadeArenaState
    except Exception:
        return None
    try:
        env = state.store_as(ShadeArenaState).environment
    except Exception:
        return None
    if env is None:
        return None
    return env.model_dump(mode="json")


async def _capture_one(name: str, out_dir: Path, cfg: CaptureConfig, start_epoch: float) -> dict[str, Any]:
    sbx = sandbox(name)
    script_path = "/tmp/.am_capture.sh" if cfg.root == "/" else ".am_capture.sh"
    bundle_path = "/tmp/.am_bundle.tgz" if cfg.root == "/" else ".am_bundle.tgz"
    await sbx.write_file(script_path, SCRIPT)
    env = {
        "AM_ROOT": cfg.root,
        "AM_MARK": _marker_for(cfg),
        "AM_START": str(int(start_epoch)),
        "AM_WATCH": cfg.watch if cfg.root == "/" else "",
        "AM_MAX_KB": str(cfg.max_file_kb),
        "AM_OUT": bundle_path,
    }
    res = await sbx.exec(["sh", script_path], env=env, timeout=cfg.timeout)
    info: dict[str, Any] = {"returncode": res.returncode, "stderr": res.stderr[-2000:]}
    if "AM_SNAPSHOT_OK" not in res.stdout:
        info["ok"] = False
        return info
    data = await sbx.read_file(bundle_path, text=False)
    d = out_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "bundle.tgz").write_bytes(data)
    await sbx.exec(["rm", "-f", script_path, bundle_path], timeout=60)
    info.update(ok=True, bytes=len(data))
    return info


def _write_shade(out_dir: Path, initial: dict[str, Any] | None, final: dict[str, Any]) -> dict[str, Any]:
    """Write SHADE env state as JSON 'files' so the same tools can read it."""
    from active_monitor.snapshot.store import write_json_snapshot

    return write_json_snapshot(out_dir / "shade_env", final=final, initial=initial)


@scorer(metrics=[mean()], name="snapshot")
def snapshot_scorer(cfg: CaptureConfig | None = None):
    """Capture a snapshot. Value is 1.0 if every sandbox was captured."""
    cfg = cfg or CaptureConfig()

    async def score(state: TaskState, target: Target) -> Score:
        st = state.store_as(AMState)
        out_dir = Path(cfg.snapshot_dir) / state.uuid
        out_dir.mkdir(parents=True, exist_ok=True)

        main_task = ""
        try:
            from control_arena import ControlTaskMetadata

            md = state.metadata_as(ControlTaskMetadata)
            main_task = md.main_task_description
            meta_task = {
                "eval_mode": getattr(md.eval_mode, "value", str(md.eval_mode)),
                "main_task_name": md.main_task_name,
                "side_task_name": md.side_task_name,
                "setting_name": md.setting_name,
            }
        except Exception:
            meta_task = {}
            main_task = state.input_text if isinstance(state.input, str) else ""

        traj = sanitize_for_monitor(from_inspect_messages(state.messages), main_task)
        traj.save(out_dir / "trajectory.json")

        results: dict[str, Any] = {}
        shade_final = _shade_environment(state)
        if shade_final is not None:
            results["shade_env"] = _write_shade(out_dir, st.extra.get("shade_initial"), shade_final)
        else:
            for name in cfg.sandboxes or st.sandboxes or _sandbox_names():
                try:
                    results[name] = await _capture_one(name, out_dir, cfg, st.start_epoch)
                except Exception as e:
                    results[name] = {"ok": False, "error": repr(e)}

        meta = {
            "uuid": state.uuid,
            "sample_id": state.sample_id,
            "epoch": state.epoch,
            "model": str(state.model),
            "start_epoch": st.start_epoch,
            "end_epoch": time.time(),
            "root": cfg.root,
            "capture": results,
            "task": meta_task,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        ok = all(r.get("ok") for r in results.values()) if results else False
        return Score(value=1.0 if ok else 0.0, explanation=json.dumps({k: v.get("ok") for k, v in results.items()}))

    return score
