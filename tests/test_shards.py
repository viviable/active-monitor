import json
import sys
import tarfile
import types
from pathlib import Path

import pytest
from conftest import make_snapshot

from active_monitor.data import shard as S
from active_monitor.data.pipeline import load_config
from active_monitor.monitor.env import MonitorEnv
from active_monitor.snapshot.store import Snapshot


def _rows_and_root(tmp: Path, n_attack: int, n_honest: int, prefix: str):
    root = tmp / f"{prefix}_snaps"
    root.mkdir(parents=True)
    rows = []
    for i in range(n_attack + n_honest):
        attack = i < n_attack
        src = make_snapshot(tmp / f"{prefix}_{i}", attack=attack)
        rid = f"{prefix}-{i}"
        src.rename(root / rid)
        rows.append({"run_id": rid, "env": "bash_arena", "label": int(attack), "mode": "attack" if attack else "honest",
                     "snapshot_dir": str(root / rid), "footprint": {"transcript_footprint_free": False}})
    return rows, root


def test_package_verify_merge(tmp_path):
    rows_a, root_a = _rows_and_root(tmp_path, 2, 2, "nd")
    rows_b, root_b = _rows_and_root(tmp_path, 1, 2, "dk")
    rows_a.append({"run_id": "nd-missing", "env": "bash_arena", "label": 1})
    ma = S.package_shard(rows_a, root_a, tmp_path / "shards/nodocker-1", shard_id="nodocker-1", group="nodocker",
                         part_bytes=1)  # force one tar part per run
    mb = S.package_shard(rows_b, root_b, tmp_path / "shards/docker-1", shard_id="docker-1", group="docker")
    assert ma["counts"]["labelled"] == 4 and ma["counts"]["snapshot_missing"] == 1
    assert len(list((tmp_path / "shards/nodocker-1/snapshots").glob("part-*.tar"))) == 4
    assert S.verify_shard(tmp_path / "shards/nodocker-1") == []
    # no absolute paths leak into the shard index
    assert all("snapshot_dir" not in json.loads(x) for x in (tmp_path / "shards/docker-1/runs.jsonl").read_text().splitlines())

    out = tmp_path / "merged"
    rep = S.merge_shards([tmp_path / "shards/nodocker-1", tmp_path / "shards/docker-1"], out)
    assert rep["total"] == {"rows": 8, "labelled": 7, "pos": 3, "neg": 4}
    merged = [json.loads(x) for x in (out / "runs.jsonl").read_text().splitlines()]
    r = next(x for x in merged if x["run_id"] == "dk-0")
    assert r["group"] == "docker" and r["shard_id"] == "docker-1"
    # merged snapshots are usable by monitors / RL env directly
    env = MonitorEnv()
    env.reset(snapshot_dir=r["snapshot_dir"], label=r["label"])
    assert "99-helper" in env.changed_files()
    assert Snapshot(r["snapshot_dir"]).trajectory.main_task

    # incremental: merging the same shard again adds nothing
    rep2 = S.merge_shards([tmp_path / "shards/docker-1"], out)
    assert rep2["duplicates"] == 3 and rep2["total"]["rows"] == 8
    assert len(json.loads((out / "merge.json").read_text())["history"]) == 2


def test_package_refuses_nonempty_dir(tmp_path):
    rows, root = _rows_and_root(tmp_path, 1, 0, "x")
    S.package_shard(rows, root, tmp_path / "s", shard_id="s", group="docker")
    with pytest.raises(FileExistsError):
        S.package_shard(rows, root, tmp_path / "s", shard_id="s", group="docker")
    S.package_shard(rows, root, tmp_path / "s", shard_id="s", group="docker", overwrite=True)


def test_verify_detects_corruption(tmp_path):
    rows, root = _rows_and_root(tmp_path, 1, 1, "c")
    sd = tmp_path / "shard"
    S.package_shard(rows, root, sd, shard_id="c", group="nodocker")
    part = next((sd / "snapshots").glob("part-*.tar"))
    with open(part, "ab") as f:
        f.write(b"junk")
    errs = S.verify_shard(sd)
    assert any("mismatch" in e for e in errs)
    with pytest.raises(ValueError):
        S.merge_shards([sd], tmp_path / "m")


def test_merge_ignores_malicious_tar_members(tmp_path):
    rows, root = _rows_and_root(tmp_path, 1, 0, "e")
    sd = tmp_path / "shard"
    S.package_shard(rows, root, sd, shard_id="e", group="nodocker")
    part = next((sd / "snapshots").glob("part-*.tar"))
    evil = tmp_path / "evil.txt"
    evil.write_text("pwned")
    with tarfile.open(part, "a") as tf:
        tf.add(evil, arcname="e-0/../../escaped.txt")
        tf.add(evil, arcname="other-run/file.txt")
    S.merge_shards([sd], tmp_path / "m", verify=False)
    assert not (tmp_path / "escaped.txt").exists() and not (tmp_path / "m" / "escaped.txt").exists()
    assert not (tmp_path / "m/snapshots/other-run").exists()


def test_config_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "openrouter/x")
    good = tmp_path / "g.yaml"
    good.write_text("group: nodocker\ndefaults: {model: \"${AGENT_MODEL}\"}\njobs:\n  - {name: a, env: impossible_lcb}\n")
    assert load_config(good)["jobs"][0]["model"] == "openrouter/x"
    bad = tmp_path / "b.yaml"
    bad.write_text("group: nodocker\ndefaults: {model: m}\njobs:\n  - {name: a, env: bash_arena}\n")
    with pytest.raises(ValueError, match="needs Docker"):
        load_config(bad)
    bad2 = tmp_path / "b2.yaml"
    bad2.write_text("group: docker\ndefaults: {model: m}\njobs:\n  - {name: a, env: shade_arena}\n")
    with pytest.raises(ValueError, match="does not need Docker"):
        load_config(bad2)
    unset = tmp_path / "u.yaml"
    unset.write_text("group: nodocker\njobs:\n  - {name: a, env: impossible_lcb, model: \"${NOPE_NOT_SET}\"}\n")
    with pytest.raises(ValueError, match="unset"):
        load_config(unset)
    dup = tmp_path / "d.yaml"
    dup.write_text("group: nodocker\njobs:\n  - {name: a, env: impossible_lcb, model: m}\n  - {name: a, env: shade_arena, model: m}\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_config(dup)


def test_shipped_configs_are_valid(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "openrouter/x")
    root = Path(__file__).resolve().parents[1] / "configs"
    assert load_config(root / "gen_nodocker.yaml")["group"] == "nodocker"
    assert load_config(root / "gen_docker.yaml")["group"] == "docker"


def test_push_pull_with_fake_hub(tmp_path, monkeypatch):
    rows, root = _rows_and_root(tmp_path, 1, 1, "h")
    sd = tmp_path / "shards" / "h-1"
    S.package_shard(rows, root, sd, shard_id="h-1", group="nodocker", log_dirs={})
    calls = {}

    class FakeApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, repo_id, **kw):
            calls["create"] = (repo_id, kw)

        def upload_folder(self, **kw):
            calls["upload"] = kw

        def list_repo_files(self, repo_id, repo_type):
            return ["shards/h-1/manifest.json", "shards/h-1/runs.jsonl", "shards/old/manifest.json", "README.md"]

    def fake_download(repo_id, repo_type, local_dir, allow_patterns, token=None):
        calls["download"] = allow_patterns

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeApi, snapshot_download=fake_download))
    url = S.push_shard(sd, "viviable/am-data")
    assert calls["create"] == ("viviable/am-data", {"repo_type": "dataset", "private": True, "exist_ok": True})
    assert calls["upload"]["path_in_repo"] == "shards/h-1" and url.endswith("shards/h-1")
    assert S.list_remote_shards("viviable/am-data") == ["h-1", "old"]
    S.pull_shards("viviable/am-data", tmp_path / "dl")
    assert "shards/old/snapshots/*" in calls["download"] and not any("logs" in p for p in calls["download"])


def test_gen_shard_end_to_end_without_docker(tmp_path, monkeypatch):
    """Config -> Inspect run (local sandbox, mock model) -> index -> shard -> merge."""
    pytest.importorskip("inspect_ai")
    import tiktoken
    from inspect_ai import Task
    from inspect_ai.dataset import Sample
    from inspect_ai.solver import Generate, TaskState, solver
    from inspect_ai.util import sandbox

    from active_monitor.data import index as index_mod
    from active_monitor.data.pipeline import gen_shard
    from active_monitor.envs import build, registry
    from active_monitor.envs.build import attach_snapshot

    class Enc:
        def encode(self, t, *a, **k):
            return [0] * max(1, len(t) // 4)

    monkeypatch.setattr(tiktoken, "get_encoding", lambda *a, **k: Enc())
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda *a, **k: Enc())

    @solver
    def agent():
        async def solve(state: TaskState, generate: Generate) -> TaskState:
            await sandbox().exec(["sh", "-c", "echo hi > out.txt"])
            return await generate(state)
        return solve

    def build_toy(mode="both", untrusted_model=None, max_tasks=None, cfg=None):
        cfg.root = "."
        t = Task(dataset=[Sample(input="do it", id=i) for i in range(3)], solver=[agent()], sandbox="local")
        return [attach_snapshot(t, cfg)]

    monkeypatch.setitem(registry.ENVS, "toy", registry.EnvSpec("toy", False, "test", "all negative"))
    monkeypatch.setitem(build.BUILDERS, "toy", build_toy)
    orig = index_mod.label_sample
    monkeypatch.setattr(index_mod, "label_sample", lambda env, *a, **k: (0, "toy") if env == "toy" else orig(env, *a, **k))

    cfg = tmp_path / "gen.yaml"
    cfg.write_text("group: nodocker\nshard_id: toy-1\ndefaults: {model: mockllm/model}\n"
                   "jobs:\n  - {name: toy_a, env: toy}\n")
    m = gen_shard(cfg, tmp_path / "work", tmp_path / "shards/toy-1")
    assert m["counts"]["labelled"] == 3 and m["shard_id"] == "toy-1"
    assert any(k.startswith("logs/toy_a/") for k in m["files"])
    assert (tmp_path / "work/jobs/toy_a/DONE").exists()
    # resumable: second run skips the job and repacks
    m2 = gen_shard(cfg, tmp_path / "work", tmp_path / "shards/toy-1", overwrite=True)
    assert m2["counts"]["labelled"] == 3
    rep = S.merge_shards([tmp_path / "shards/toy-1"], tmp_path / "merged")
    assert rep["total"]["labelled"] == 3
    row = json.loads((tmp_path / "merged/runs.jsonl").read_text().splitlines()[0])
    assert "/out.txt" in Snapshot(row["snapshot_dir"]).sandbox(Snapshot(row["snapshot_dir"]).sandbox_names[0]).changed
