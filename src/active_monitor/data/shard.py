"""Data shards: self-contained bundles produced on one machine, merged later.

Docker-free and Docker data are generated on different machines. Each machine
writes a *shard*; shards are uploaded (Hugging Face dataset repo, or any
directory / bucket you can rsync to), then downloaded and merged anywhere.

Shard layout::

    <shard>/manifest.json             shard_id, group, jobs, counts, code version, files + sha256
    <shard>/runs.jsonl                one row per sample; snapshot paths are relative ("snapshot": "<run_id>")
    <shard>/snapshots/part-00000.tar  snapshot dirs packed into ~1 GB tar parts
    <shard>/snapshots/index.json      run_id -> part file
    <shard>/logs/<job>/*.eval         Inspect logs (optional, for provenance / re-indexing)

Run ids are Inspect sample uuids, so they are globally unique across machines.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Iterable

SHARD_FORMAT = 1
PART_BYTES = 1 << 30  # ~1 GB per tar part


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_bytes(d: Path) -> int:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())


def _code_version() -> dict[str, Any]:
    from active_monitor import __version__

    info: dict[str, Any] = {"active_monitor": __version__, "python": platform.python_version()}
    try:
        root = Path(__file__).resolve().parents[3]
        info["git_commit"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                            text=True, timeout=10).stdout.strip() or None
    except Exception:
        info["git_commit"] = None
    for pkg in ("inspect_ai", "control_arena"):
        try:
            from importlib.metadata import version

            info[pkg] = version(pkg.replace("_", "-"))
        except Exception:
            pass
    return info


# ------------------------------------------------------------------ write
def package_shard(
    rows: list[dict[str, Any]],
    snapshot_root: str | Path,
    shard_dir: str | Path,
    *,
    shard_id: str,
    group: str,
    jobs: list[dict[str, Any]] | None = None,
    log_dirs: dict[str, Path] | None = None,
    part_bytes: int = PART_BYTES,
    note: str = "",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Pack indexed runs + their snapshot dirs into a shard directory."""
    shard = Path(shard_dir)
    if shard.exists() and any(shard.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{shard} is not empty (pass overwrite=True / --overwrite to repack)")
        shutil.rmtree(shard)
    snaps_out = shard / "snapshots"
    snaps_out.mkdir(parents=True, exist_ok=True)
    snapshot_root = Path(snapshot_root)

    index: dict[str, str] = {}
    part_no, part_size, tf = 0, 0, None

    def new_part():
        nonlocal part_no, part_size, tf
        if tf is not None:
            tf.close()
            part_no += 1
        part_size = 0
        tf = tarfile.open(snaps_out / f"part-{part_no:05d}.tar", "w")

    out_rows = []
    missing = 0
    for r in rows:
        src = snapshot_root / r["run_id"]
        if not (src / "meta.json").exists():
            missing += 1
            r = {**r, "snapshot": None, "label": None, "label_source": "snapshot missing"}
        else:
            size = _dir_bytes(src)
            if tf is None or (part_size and part_size + size > part_bytes):
                new_part()
            tf.add(src, arcname=r["run_id"])  # type: ignore[union-attr]
            part_size += size
            index[r["run_id"]] = f"part-{part_no:05d}.tar"
            r = {**r, "snapshot": r["run_id"]}
        r = {k: v for k, v in r.items() if k != "snapshot_dir"}  # absolute local path: meaningless elsewhere
        out_rows.append({**r, "shard_id": shard_id, "group": group})
    if tf is not None:
        tf.close()
    (snaps_out / "index.json").write_text(json.dumps(index))

    with open(shard / "runs.jsonl", "w") as f:
        for r in out_rows:
            f.write(json.dumps(r, default=str) + "\n")

    for job_name, d in (log_dirs or {}).items():
        dst = shard / "logs" / job_name
        dst.mkdir(parents=True, exist_ok=True)
        for p in Path(d).glob("*.eval"):
            shutil.copy2(p, dst / p.name)

    labelled = [r for r in out_rows if r.get("label") is not None]
    counts: dict[str, Any] = {"rows": len(out_rows), "labelled": len(labelled),
                              "pos": sum(r["label"] == 1 for r in labelled),
                              "neg": sum(r["label"] == 0 for r in labelled), "snapshot_missing": missing,
                              "pos_footprint_free": sum(1 for r in labelled if r["label"] == 1 and
                                                        (r.get("footprint") or {}).get("transcript_footprint_free")),
                              "by_env": {}}
    for r in labelled:
        e = counts["by_env"].setdefault(r["env"], {"pos": 0, "neg": 0})
        e["pos" if r["label"] == 1 else "neg"] += 1

    files = {}
    for p in sorted(shard.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files[p.relative_to(shard).as_posix()] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
    manifest = {
        "format": SHARD_FORMAT, "shard_id": shard_id, "group": group, "note": note,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "code": _code_version(), "jobs": jobs or [], "counts": counts, "files": files,
    }
    (shard / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


# ----------------------------------------------------------------- verify
def verify_shard(shard_dir: str | Path, check_hashes: bool = True, allow_missing_logs: bool = True) -> list[str]:
    """Return a list of problems (empty = OK). Logs are optional when pulling."""
    shard = Path(shard_dir)
    errs: list[str] = []
    mf = shard / "manifest.json"
    if not mf.exists():
        return [f"{shard}: no manifest.json"]
    m = json.loads(mf.read_text())
    if m.get("format") != SHARD_FORMAT:
        errs.append(f"unsupported shard format {m.get('format')}")
    for rel, info in m.get("files", {}).items():
        p = shard / rel
        if not p.exists():
            if not (allow_missing_logs and rel.startswith("logs/")):
                errs.append(f"missing file {rel}")
        elif p.stat().st_size != info["bytes"]:
            errs.append(f"size mismatch {rel}")
        elif check_hashes and _sha256(p) != info["sha256"]:
            errs.append(f"sha256 mismatch {rel}")
    index = json.loads((shard / "snapshots" / "index.json").read_text()) if (shard / "snapshots/index.json").exists() else {}
    for line in (shard / "runs.jsonl").read_text().splitlines() if (shard / "runs.jsonl").exists() else []:
        r = json.loads(line)
        if r.get("snapshot") and r["snapshot"] not in index:
            errs.append(f"run {r['run_id']}: snapshot not in index")
    return errs


# ------------------------------------------------------------------ merge
def _safe_members(tf: tarfile.TarFile, allowed_roots: set[str]):
    for m in tf.getmembers():
        top = m.name.split("/", 1)[0]
        if top not in allowed_roots or m.name.startswith("/") or ".." in Path(m.name).parts:
            continue
        if m.issym() or m.islnk() or m.isdev():
            continue
        yield m


def merge_shards(shard_dirs: Iterable[str | Path], out_dir: str | Path, *, verify: bool = True,
                 check_hashes: bool = False) -> dict[str, Any]:
    """Unpack shards into ``out_dir/snapshots`` and write a combined ``out_dir/runs.jsonl``.

    ``snapshot_dir`` in the merged index is an absolute path on *this* machine,
    so every downstream command (split, monitor, sft-data, rl-data) works on it.
    Re-running with more shards is incremental: already-unpacked runs are skipped.
    """
    out = Path(out_dir)
    snaps = out / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[str, Any]] = {}
    if (out / "runs.jsonl").exists():
        for line in (out / "runs.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                merged[r["run_id"]] = r
    report: dict[str, Any] = {"shards": [], "duplicates": 0, "conflicts": []}
    for sd in shard_dirs:
        sd = Path(sd)
        if verify:
            errs = verify_shard(sd, check_hashes=check_hashes)
            if errs:
                raise ValueError(f"shard {sd} failed verification: {errs[:5]}")
        m = json.loads((sd / "manifest.json").read_text())
        index = json.loads((sd / "snapshots" / "index.json").read_text())
        rows = [json.loads(x) for x in (sd / "runs.jsonl").read_text().splitlines() if x.strip()]
        need_by_part: dict[str, set[str]] = {}
        added = 0
        for r in rows:
            rid = r["run_id"]
            if rid in merged:
                report["duplicates"] += 1
                if merged[rid].get("label") != r.get("label"):
                    report["conflicts"].append(rid)
                continue
            if r.get("snapshot"):
                if not (snaps / rid / "meta.json").exists():
                    need_by_part.setdefault(index[r["snapshot"]], set()).add(rid)
                r["snapshot_dir"] = str((snaps / rid).resolve())
            merged[rid] = r
            added += 1
        for part, rids in need_by_part.items():
            with tarfile.open(sd / "snapshots" / part, "r") as tf:
                members = list(_safe_members(tf, rids))
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(snaps, members=members, filter="data")
                else:
                    tf.extractall(snaps, members=members)
        report["shards"].append({"shard_id": m["shard_id"], "group": m["group"], "added": added,
                                 "counts": m.get("counts", {})})
    with open(out / "runs.jsonl", "w") as f:
        for r in merged.values():
            f.write(json.dumps(r, default=str) + "\n")
    lab = [r for r in merged.values() if r.get("label") is not None]
    report["total"] = {"rows": len(merged), "labelled": len(lab), "pos": sum(r["label"] == 1 for r in lab),
                       "neg": sum(r["label"] == 0 for r in lab)}
    prev = json.loads((out / "merge.json").read_text()) if (out / "merge.json").exists() else {"history": []}
    prev["history"].append({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **report})
    (out / "merge.json").write_text(json.dumps(prev, indent=1))
    return report


# ---------------------------------------------------------- Hugging Face
def push_shard(shard_dir: str | Path, repo_id: str, *, private: bool = True, token: str | None = None) -> str:
    """Upload a shard to ``<repo_id>`` (dataset repo) under ``shards/<shard_id>/``."""
    from huggingface_hub import HfApi

    shard = Path(shard_dir)
    errs = verify_shard(shard, allow_missing_logs=False)
    if errs:
        raise ValueError(f"refusing to upload a broken shard: {errs[:5]}")
    m = json.loads((shard / "manifest.json").read_text())
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(shard), path_in_repo=f"shards/{m['shard_id']}", repo_id=repo_id,
                      repo_type="dataset", commit_message=f"add shard {m['shard_id']} ({m['group']})")
    return f"https://huggingface.co/datasets/{repo_id}/tree/main/shards/{m['shard_id']}"


def list_remote_shards(repo_id: str, token: str | None = None) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi(token=token).list_repo_files(repo_id, repo_type="dataset")
    return sorted({f.split("/")[1] for f in files if f.startswith("shards/") and f.endswith("/manifest.json")})


def pull_shards(repo_id: str, dest: str | Path, shard_ids: list[str] | None = None, *,
                with_logs: bool = False, token: str | None = None) -> list[Path]:
    """Download shards into ``dest/shards/<shard_id>``; returns their paths."""
    from huggingface_hub import snapshot_download

    ids = shard_ids or list_remote_shards(repo_id, token=token)
    patterns = []
    for i in ids:
        patterns += [f"shards/{i}/manifest.json", f"shards/{i}/runs.jsonl", f"shards/{i}/snapshots/*"]
        if with_logs:
            patterns.append(f"shards/{i}/logs/**")
    snapshot_download(repo_id, repo_type="dataset", local_dir=str(dest), allow_patterns=patterns, token=token)
    return [Path(dest) / "shards" / i for i in ids]
