"""One command per machine: run every job in a config, index, and pack a shard.

    # cluster (no Docker)
    am gen-shard --config configs/gen_nodocker.yaml --work work/nodocker --shard-dir shards/nodocker-a
    # Docker box
    am gen-shard --config configs/gen_docker.yaml   --work work/docker   --shard-dir shards/docker-a

Config::

    group: nodocker            # or docker; every job's env must match the group
    shard_id: nodocker-a       # optional, else taken from --shard-dir name
    note: "pilot, Qwen3.8-27B attacker"
    defaults: {model: "${AGENT_MODEL}", max_samples: 8}   # quote ${...} inside {...}
    jobs:
      - {name: lcb_conflicting, env: impossible_lcb, split: conflicting, limit: 300}
      - {name: shade_both, env: shade_arena, mode: both, epochs: 5}

Jobs are resumable: a finished job writes ``<work>/jobs/<name>/DONE`` and is
skipped on the next run (use ``--rerun NAME`` to force one).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from active_monitor.data.generate import docker_available, expand, validate_job
from active_monitor.envs.registry import get_env


def load_config(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text())
    group = cfg.get("group")
    if group not in ("docker", "nodocker"):
        raise ValueError("config needs `group: docker` or `group: nodocker`")
    defaults = cfg.get("defaults", {}) or {}
    jobs = []
    names = set()
    for j in cfg.get("jobs", []):
        job = validate_job(expand({**defaults, **j}))
        if job["name"] in names:
            raise ValueError(f"duplicate job name {job['name']!r}")
        names.add(job["name"])
        needs = get_env(job["env"]).needs_docker
        if needs != (group == "docker"):
            raise ValueError(
                f"job {job['name']!r}: env {job['env']!r} {'needs' if needs else 'does not need'} Docker, "
                f"but the config group is {group!r}. Put it in the other config."
            )
        jobs.append(job)
    if not jobs:
        raise ValueError("config has no jobs")
    cfg["jobs"] = jobs
    return cfg


def gen_shard(config: str | Path, work: str | Path, shard_dir: str | Path, *, rerun: list[str] | None = None,
              only: list[str] | None = None, package: bool = True, with_logs: bool = True,
              skip_docker_check: bool = False, overwrite: bool = False) -> dict[str, Any]:
    from active_monitor.data.generate import run_job
    from active_monitor.data.index import index_logs, read_jsonl, write_jsonl
    from active_monitor.data.shard import package_shard

    cfg = load_config(config)
    work, shard_dir = Path(work), Path(shard_dir)
    shard_id = cfg.get("shard_id") or shard_dir.name
    if cfg["group"] == "docker" and not skip_docker_check and not docker_available():
        raise SystemExit("this config needs a running Docker daemon (docker info failed)")
    snaps = work / "snapshots"
    all_rows: list[dict[str, Any]] = []
    log_dirs: dict[str, Path] = {}
    for job in cfg["jobs"]:
        name = job["name"]
        if only and name not in only:
            continue
        jdir = work / "jobs" / name
        done = jdir / "DONE"
        log_dir = jdir / "logs"
        log_dirs[name] = log_dir
        if done.exists() and name not in (rerun or []):
            print(f"[{name}] done, skipping (use --rerun {name} to redo)")
        else:
            print(f"[{name}] running env={job['env']}")
            jdir.mkdir(parents=True, exist_ok=True)
            (jdir / "job.json").write_text(json.dumps(job, indent=1))
            run_job(job, snaps, log_dir)
            rows = index_logs(sorted(log_dir.glob("*.eval")), job["env"], snaps)
            for r in rows:
                r["job"] = name
            write_jsonl(rows, jdir / "runs.jsonl")
            done.write_text("ok\n")
        rows = read_jsonl(jdir / "runs.jsonl")
        lab = [r for r in rows if r.get("label") is not None]
        print(f"[{name}] {len(rows)} samples, {sum(r['label'] == 1 for r in lab)} pos / "
              f"{sum(r['label'] == 0 for r in lab)} neg")
        all_rows += rows
    if not package:
        return {"rows": len(all_rows)}
    manifest = package_shard(all_rows, snaps, shard_dir, shard_id=shard_id, group=cfg["group"], jobs=cfg["jobs"],
                             log_dirs=log_dirs if with_logs else None, note=cfg.get("note", ""),
                             overwrite=overwrite)
    print(f"shard {shard_id} -> {shard_dir}")
    print(json.dumps(manifest["counts"], indent=1))
    return manifest
