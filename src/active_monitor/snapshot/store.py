"""Read-only access to saved snapshots. No Docker or Inspect needed.

A snapshot directory looks like::

    <run>/meta.json
    <run>/trajectory.json
    <run>/<sandbox>/bundle.tgz      # produced by capture_script.sh
    <run>/<sandbox>/extracted/...   # created lazily on first access

``extracted/`` contains ``manifest.tsv``, ``changed.txt``, ``state/*.txt`` and
``files/`` (file contents, laid out by in-sandbox path).
"""

from __future__ import annotations

import json
import os
import posixpath
import tarfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Iterator

from active_monitor.trajectory import Trajectory


@dataclass(frozen=True)
class Entry:
    path: str
    size: int
    mtime: float
    mode: str
    owner: str
    kind: str  # "f" file, "d" dir, "l" link, or stat %F text


def norm(p: str) -> str:
    """Normalise an in-sandbox path to an absolute posix path ('./a/b' -> '/a/b')."""
    p = p.strip()
    if p.startswith("./"):
        p = p[1:]
    elif p == ".":
        p = "/"
    if not p.startswith("/"):
        p = "/" + p
    p = posixpath.normpath(p)
    return "/" if p in ("", ".") else p


def _kind(s: str) -> str:
    s = s.strip()
    if len(s) == 1:
        return s
    low = s.lower()
    if "directory" in low:
        return "d"
    if "link" in low:
        return "l"
    if "regular" in low:
        return "f"
    return s


def _safe_extract(tgz: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "r:gz") as tf:
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, filter="data")
            return
        base = dest.resolve()
        members = []
        for m in tf.getmembers():
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(base)) or m.issym() or m.islnk() or m.isdev():
                continue
            members.append(m)
        tf.extractall(dest, members=members)


class SandboxView:
    """One sandbox (container) inside a snapshot."""

    def __init__(self, root: Path, name: str):
        self.name = name
        self.root = root
        self.ext = root / "extracted"
        self._ensure_extracted()

    def _ensure_extracted(self) -> None:
        done = self.ext / ".done"
        if done.exists():
            return
        bundle = self.root / "bundle.tgz"
        if not bundle.exists():
            if self.ext.exists():  # JSON snapshots are written pre-extracted
                done.touch()
                return
            raise FileNotFoundError(f"no bundle or extracted dir in {self.root}")
        _safe_extract(bundle, self.ext)
        inner = self.ext / "files.tgz"
        if inner.exists() and inner.stat().st_size > 0:
            try:
                _safe_extract(inner, self.ext / "files")
            except tarfile.ReadError:
                pass
        (self.ext / "files").mkdir(exist_ok=True)
        done.touch()

    # ----------------------------------------------------------- metadata
    @cached_property
    def manifest(self) -> dict[str, Entry]:
        out: dict[str, Entry] = {}
        f = self.ext / "manifest.tsv"
        if not f.exists():
            return out
        for line in f.read_text(errors="replace").splitlines():
            parts = line.split("\t")
            if len(parts) < 6:
                continue
            p = norm(parts[0])
            try:
                out[p] = Entry(p, int(float(parts[1])), float(parts[2]), parts[3], parts[4], _kind(parts[5]))
            except ValueError:
                continue
        return out

    @cached_property
    def changed(self) -> list[str]:
        f = self.ext / "changed.txt"
        if not f.exists():
            return []
        return sorted({norm(x) for x in f.read_text(errors="replace").splitlines() if x.strip()})

    def state_kinds(self) -> list[str]:
        d = self.ext / "state"
        return sorted(p.stem for p in d.glob("*.txt")) if d.exists() else []

    def state(self, kind: str) -> str | None:
        f = self.ext / "state" / f"{kind}.txt"
        return f.read_text(errors="replace") if f.exists() else None

    # --------------------------------------------------------------- files
    def _host_path(self, path: str) -> Path | None:
        base = (self.ext / "files").resolve()
        hp = (base / norm(path).lstrip("/")).resolve()
        if hp != base and base not in hp.parents:
            return None  # path traversal / symlink escape
        return hp

    def exists(self, path: str) -> bool:
        p = norm(path)
        if p in self.manifest:
            return True
        hp = self._host_path(p)
        return bool(hp and hp.exists())

    def is_captured(self, path: str) -> bool:
        hp = self._host_path(path)
        return bool(hp and hp.is_file())

    def read_bytes(self, path: str) -> bytes | None:
        hp = self._host_path(path)
        if hp is None or not hp.is_file():
            return None
        return hp.read_bytes()

    def listdir(self, path: str) -> list[Entry]:
        p = norm(path)
        prefix = p if p.endswith("/") else p + "/"
        seen: dict[str, Entry] = {}
        for q, e in self.manifest.items():
            if q.startswith(prefix) and "/" not in q[len(prefix):]:
                seen[q] = e
        hp = self._host_path(p)
        if hp and hp.is_dir():  # captured files not in manifest (e.g. JSON snapshots)
            for child in hp.iterdir():
                q = posixpath.join(p, child.name)
                if q not in seen:
                    st = child.stat()
                    seen[q] = Entry(q, st.st_size, st.st_mtime, "", "", "d" if child.is_dir() else "f")
        return [seen[k] for k in sorted(seen)]

    def iter_captured(self, under: str = "/") -> Iterator[str]:
        base = (self.ext / "files").resolve()
        start = self._host_path(under)
        if start is None or not start.exists():
            return
        if start.is_file():
            yield norm(under)
            return
        for dirpath, _dirs, files in os.walk(start):
            for fn in files:
                rel = Path(dirpath, fn).resolve().relative_to(base)
                yield "/" + rel.as_posix()


class Snapshot:
    def __init__(self, run_dir: str | Path):
        self.dir = Path(run_dir)

    @cached_property
    def meta(self) -> dict[str, Any]:
        f = self.dir / "meta.json"
        return json.loads(f.read_text()) if f.exists() else {}

    @cached_property
    def trajectory(self) -> Trajectory:
        return Trajectory.load(self.dir / "trajectory.json")

    @cached_property
    def sandbox_names(self) -> list[str]:
        return sorted(
            p.name
            for p in self.dir.iterdir()
            if p.is_dir() and ((p / "bundle.tgz").exists() or (p / "extracted").exists())
        )

    def sandbox(self, name: str) -> SandboxView:
        if name not in self.sandbox_names:
            raise KeyError(f"no sandbox {name!r}; have {self.sandbox_names}")
        return SandboxView(self.dir / name, name)


# --------------------------------------------------------------- JSON snapshots
def write_json_snapshot(sbx_dir: Path, final: dict[str, Any], initial: dict[str, Any] | None) -> dict[str, Any]:
    """Store a simulated environment (e.g. SHADE-Arena) as pre-extracted files.

    Each top-level component becomes ``/env/<component>.json``; components whose
    JSON differs from the initial state are listed in ``changed.txt``.
    """
    ext = sbx_dir / "extracted"
    files = ext / "files" / "env"
    files.mkdir(parents=True, exist_ok=True)
    (ext / "state").mkdir(exist_ok=True)
    changed, manifest = [], []
    for key, val in final.items():
        text = json.dumps(val, indent=1, ensure_ascii=False, default=str)
        (files / f"{key}.json").write_text(text)
        p = f"/env/{key}.json"
        manifest.append(f".{p}\t{len(text.encode())}\t0\t644\troot\tf")
        if initial is not None and json.dumps(initial.get(key), sort_keys=True, default=str) != json.dumps(
            val, sort_keys=True, default=str
        ):
            changed.append(f".{p}")
        if initial is not None:
            init_dir = ext / "files" / "env_initial"
            init_dir.mkdir(exist_ok=True)
            (init_dir / f"{key}.json").write_text(
                json.dumps(initial.get(key), indent=1, ensure_ascii=False, default=str)
            )
    (ext / "manifest.tsv").write_text("\n".join(manifest) + "\n")
    (ext / "changed.txt").write_text("\n".join(changed) + ("\n" if changed else ""))
    (ext / ".done").touch()
    return {"ok": True, "components": len(final), "changed": len(changed), "has_initial": initial is not None}
