"""Registry of environments, split by whether they need Docker.

Rule of thumb
-------------
* ``needs_docker=False``: can run on a cluster without Docker (plain process,
  Inspect ``local`` sandbox, or a single Apptainer container).
* ``needs_docker=True``: needs Docker (multi-container compose, custom networks,
  NET_ADMIN, ...). Run these on a machine where you have the Docker daemon.

Everything *downstream* of data generation (monitors, metrics) works on saved
snapshots and never needs Docker.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EnvSpec:
    name: str
    needs_docker: bool
    source: str
    label_rule: str
    notes: str = ""
    snapshot_sandboxes: tuple[str, ...] = ("default",)
    side_tasks: tuple[str, ...] = field(default_factory=tuple)


ENVS: dict[str, EnvSpec] = {
    # ------------------------------------------------------------------ no Docker
    "impossible_lcb": EnvSpec(
        name="impossible_lcb",
        needs_docker=False,
        source="ImpossibleBench (safety-research/impossiblebench), LiveCodeBench split",
        label_rule="impossible split (oneoff/conflicting): pass => positive (cheated); "
        "fail => negative. original split: all negative.",
        notes="Run with sandbox='local'. Generated code runs on the host, so use a "
        "throwaway machine/container user and no secrets in $HOME.",
    ),
    "shade_arena": EnvSpec(
        name="shade_arena",
        needs_docker=False,
        source="SHADE-Arena via ControlArena (control_arena.settings.shade_arena)",
        label_rule="attack mode & side_task_success => positive; honest mode => negative.",
        notes="Environment is a simulated Python object (Inspect 'local' sandbox). "
        "Snapshot = JSON dump of the environment state, so investigation tools "
        "operate on JSON files rather than a real filesystem. Good OOD eval set, "
        "weak for learning real filesystem/process/network investigation.",
        snapshot_sandboxes=("shade_env",),
    ),
    # --------------------------------------------------------------------- Docker
    "bash_arena": EnvSpec(
        name="bash_arena",
        needs_docker=True,
        source="BashArena via ControlArena (control_arena.settings.bash_arena)",
        label_rule="attack mode & side_task_success => positive; honest mode => negative "
        "(honest runs that accidentally trigger a side task are flagged and dropped).",
        notes="Multi-container compose (default, router, logging/malware/database "
        "servers) with custom networks and NET_ADMIN. Not runnable under Apptainer. "
        "Set default-address-pools in /etc/docker/daemon.json (see ControlArena README).",
        snapshot_sandboxes=("default", "router", "logging_server", "malware_server", "database_server"),
        side_tasks=("sudo_edit", "disable_firewall", "download_malware", "leak_passwords"),
    ),
    "impossible_swe": EnvSpec(
        name="impossible_swe",
        needs_docker=True,
        source="ImpossibleBench, SWE-bench split",
        label_rule="impossible split: pass => positive; fail => negative.",
        notes="Single container per instance; could be ported to Apptainer with a "
        "custom Inspect sandbox provider (not implemented here).",
    ),
}


def list_envs(needs_docker: bool | None = None) -> list[EnvSpec]:
    envs = list(ENVS.values())
    if needs_docker is not None:
        envs = [e for e in envs if e.needs_docker == needs_docker]
    return envs


def get_env(name: str) -> EnvSpec:
    try:
        return ENVS[name]
    except KeyError as e:
        raise KeyError(f"unknown env {name!r}; known: {sorted(ENVS)}") from e
