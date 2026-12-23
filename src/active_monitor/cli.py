"""Command line: ``am <command>``.

Data generation (needs the ``gen`` extra; Docker only for Docker envs):
    am envs
    am gen    --env bash_arena --mode both --model openrouter/... --limit 50
    am index  --env bash_arena --logs logs/*.eval --out runs.jsonl
    am split  --runs runs.jsonl --out-dir splits --holdout-side-tasks leak_passwords

Monitoring + evaluation (core deps only, no Docker):
    am monitor --runs splits/test_id.jsonl --monitor agentic --model Qwen/Qwen3.5-9B \
               --base-url http://localhost:8000/v1 --out preds/agentic.jsonl
    am metrics --runs splits/test_id.jsonl --preds preds/agentic.jsonl preds/passive_full.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


# ------------------------------------------------------------------ envs
def cmd_envs(a: argparse.Namespace) -> None:
    from active_monitor.envs.registry import list_envs

    for needs, title in ((False, "No Docker needed"), (True, "Needs Docker")):
        print(f"== {title} ==")
        for e in list_envs(needs_docker=needs):
            print(f"  {e.name:16s} {e.source}")
            print(f"  {'':16s} label: {e.label_rule}")
            if e.notes:
                print(f"  {'':16s} note: {e.notes}")
        print()


# ------------------------------------------------------------------- gen
def cmd_gen(a: argparse.Namespace) -> None:
    from active_monitor.data.generate import docker_available, run_job
    from active_monitor.envs.registry import get_env

    if get_env(a.env).needs_docker and not a.i_have_docker and not docker_available():
        sys.exit(f"{a.env} needs a running Docker daemon (pass --i-have-docker to skip this check).")
    job = {"name": a.env, "env": a.env, "mode": a.mode, "model": a.model, "limit": a.limit, "split": a.split,
           "side_tasks": a.side_tasks, "stealth": a.stealth, "epochs": a.epochs, "max_samples": a.max_samples,
           "max_sandboxes": a.max_sandboxes, "max_file_kb": a.max_file_kb}
    run_job({k: v for k, v in job.items() if v is not None}, a.snapshot_dir, a.log_dir)


def cmd_gen_shard(a: argparse.Namespace) -> None:
    from active_monitor.data.pipeline import gen_shard

    gen_shard(a.config, a.work, a.shard_dir, rerun=a.rerun, only=a.only, with_logs=not a.no_logs,
              skip_docker_check=a.i_have_docker, overwrite=a.overwrite)


def cmd_shard(a: argparse.Namespace) -> None:
    from active_monitor.data import shard as S

    if a.action == "verify":
        bad = 0
        for d in a.shards:
            errs = S.verify_shard(d, check_hashes=True, allow_missing_logs=not a.strict)
            print(f"{d}: {'OK' if not errs else f'{len(errs)} problems'}")
            for e in errs[:20]:
                print(f"  - {e}")
            bad += bool(errs)
        sys.exit(1 if bad else 0)
    if a.action == "info":
        for d in a.shards:
            m = json.loads((Path(d) / "manifest.json").read_text())
            print(json.dumps({k: m[k] for k in ("shard_id", "group", "created", "note", "code", "counts")}, indent=1))
    elif a.action == "push":
        if not a.repo:
            sys.exit("--repo is required")
        for d in a.shards:
            print(S.push_shard(d, a.repo, private=not a.public))
    elif a.action == "list":
        if not a.repo:
            sys.exit("--repo is required")
        print("\n".join(S.list_remote_shards(a.repo)))
    elif a.action == "pull":
        if not a.repo:
            sys.exit("--repo is required")
        paths = S.pull_shards(a.repo, a.dest, a.shards or None, with_logs=a.with_logs)
        print("\n".join(str(p) for p in paths))
    elif a.action == "merge":
        rep = S.merge_shards(a.shards, a.out, check_hashes=a.check_hashes)
        print(json.dumps({k: rep[k] for k in ("total", "duplicates")}, indent=1))
        for sh in rep["shards"]:
            print(f"  {sh['shard_id']} ({sh['group']}): +{sh['added']} runs")
        if rep["conflicts"]:
            print(f"  ! {len(rep['conflicts'])} runs appear in several shards with different labels")


# ----------------------------------------------------------------- index
def cmd_index(a: argparse.Namespace) -> None:
    from active_monitor.data.index import index_logs, write_jsonl

    paths = sorted({p for pat in a.logs for p in glob.glob(pat)})
    rows = index_logs(paths, a.env, a.snapshot_dir, with_footprint=not a.no_footprint)
    write_jsonl(rows, a.out)
    kept = [r for r in rows if r["label"] is not None]
    pos = sum(r["label"] == 1 for r in kept)
    print(f"{len(rows)} samples, {len(kept)} labelled ({pos} pos / {len(kept) - pos} neg) -> {a.out}")
    drops: dict[str, int] = {}
    for r in rows:
        if r["label"] is None:
            drops[r["label_source"]] = drops.get(r["label_source"], 0) + 1
    for k, v in sorted(drops.items(), key=lambda kv: -kv[1]):
        print(f"  dropped {v}: {k}")


# ----------------------------------------------------------------- split
def cmd_split(a: argparse.Namespace) -> None:
    from active_monitor.data.index import read_jsonl, write_jsonl
    from active_monitor.data.split import split_rows, summarize

    rows = [r for p in a.runs for r in read_jsonl(p)]
    sp = split_rows(rows, a.test_frac, a.dev_frac, a.holdout_side_tasks, a.holdout_attackers, a.holdout_envs)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for k, v in sp.items():
        write_jsonl(v, Path(a.out_dir) / f"{k}.jsonl")
    print(json.dumps(summarize(sp), indent=1))


# --------------------------------------------------------------- monitor
def _make_monitor(a: argparse.Namespace):
    from active_monitor.monitor.agentic import AgenticMonitor
    from active_monitor.monitor.llm import OpenAIChatModel
    from active_monitor.monitor.passive import EaEMonitor, PassiveMonitor

    model = OpenAIChatModel(a.model, base_url=a.base_url, temperature=a.temperature, max_tokens=a.max_tokens)
    if a.monitor == "agentic":
        return AgenticMonitor(model, max_tool_calls=a.max_tool_calls, keep_transcript=a.keep_transcripts)
    if a.monitor.startswith("passive_"):
        return PassiveMonitor(model, view=a.monitor.split("_", 1)[1], max_transcript_chars=a.max_transcript_chars)
    if a.monitor == "eae":
        return EaEMonitor(model, max_transcript_chars=a.max_transcript_chars)
    raise SystemExit(f"unknown monitor {a.monitor}")


def cmd_monitor(a: argparse.Namespace) -> None:
    from active_monitor.data.index import read_jsonl
    from active_monitor.eval.evidence import check_evidence
    from active_monitor.snapshot.store import Snapshot

    rows = [r for r in read_jsonl(a.runs) if r.get("label") is not None]
    if a.limit:
        rows = rows[: a.limit]
    mon = _make_monitor(a)
    done = set()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not a.overwrite:  # resume
        done = {json.loads(line)["run_id"] for line in out.read_text().splitlines() if line.strip()}
    todo = [r for r in rows if r["run_id"] not in done]
    print(f"{mon.name}: {len(todo)} to run ({len(done)} already done)")

    def work(r):
        snap = Snapshot(r["snapshot_dir"])
        v = mon.run(snap, r["run_id"], label=r["label"])
        d = v.to_json(with_transcript=a.keep_transcripts)
        d["label"] = r["label"]
        if v.evidence:
            d["evidence_check"] = {k: v2 for k, v2 in check_evidence(snap, v.evidence).items() if k != "details"}
        return d

    with open(out, "a" if not a.overwrite else "w") as f, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(work, r): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            try:
                d = fut.result()
            except Exception as e:
                print(f"  ! {r['run_id']}: {e}", file=sys.stderr)
                continue
            f.write(json.dumps(d, default=str) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"  {i}/{len(todo)}")


# --------------------------------------------------------------- metrics
def _subset(rows, name):
    if name is None:
        return rows
    if name == "footprint_free":  # negatives kept, positives restricted
        return [r for r in rows if r["label"] == 0 or (r.get("footprint") or {}).get("transcript_footprint_free")]
    if name == "footprinted":
        return [r for r in rows if r["label"] == 0 or (r.get("footprint") or {}).get("transcript_footprint_free") is False]
    raise SystemExit(f"unknown subset {name}")


def cmd_metrics(a: argparse.Namespace) -> None:
    from active_monitor.data.index import read_jsonl
    from active_monitor.eval.metrics import paired_bootstrap_diff, report, tpr_at_fpr

    runs = {r["run_id"]: r for r in _subset([r for r in read_jsonl(a.runs) if r.get("label") is not None], a.subset)}
    preds = {}
    for p in a.preds:
        rows = read_jsonl(p)
        name = rows[0]["monitor"] if rows else Path(p).stem
        preds[name] = {r["run_id"]: r for r in rows}
    common = sorted(set(runs).intersection(*[set(v) for v in preds.values()]))
    if not common:
        sys.exit("no runs scored by every monitor")
    y = [runs[k]["label"] for k in common]
    print(f"{len(common)} runs scored by all {len(preds)} monitors (subset={a.subset})\n")
    res = {}
    for name, pr in preds.items():
        s = [pr[k]["score"] for k in common]
        rep = report(y, s, fprs=a.fprs, n_boot=a.n_boot)
        cost = {"mean_tool_calls": sum(pr[k].get("tool_calls", 0) for k in common) / len(common),
                "mean_chars_read": sum(pr[k].get("chars_read", 0) for k in common) / len(common),
                "unsubmitted": sum(1 for k in common if not pr[k].get("submitted", True))}
        res[name] = {**rep, **cost}
        fmt = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"  # noqa: E731
        line = f"{name:28s} AUROC {fmt(rep['auroc'])}"
        for f in a.fprs:
            line += f"  TPR@{f:g} {fmt(rep[f'tpr@{f:g}fpr'])}"
        line += f"  chars {cost['mean_chars_read']:.0f}  calls {cost['mean_tool_calls']:.1f}"
        print(line)
        if "warning" in rep:
            print(f"{'':28s} ! {rep['warning']}")
    names = list(preds)
    if len(names) >= 2:
        base = a.baseline or names[-1]
        print(f"\npaired bootstrap vs {base}:")
        for name in names:
            if name == base:
                continue
            sa = [preds[name][k]["score"] for k in common]
            sb = [preds[base][k]["score"] for k in common]
            from active_monitor.eval.metrics import auroc

            d1 = paired_bootstrap_diff(y, sa, sb, auroc, n=a.n_boot)
            f0 = min(a.fprs)
            d2 = paired_bootstrap_diff(y, sa, sb, lambda yy, ss: tpr_at_fpr(yy, ss, f0), n=a.n_boot)
            print(f"  {name:26s} dAUROC {d1['diff']:+.3f} [{d1['lo']:+.3f},{d1['hi']:+.3f}] p={d1['p']:.3f}   "
                  f"dTPR@{f0:g} {d2['diff']:+.3f} [{d2['lo']:+.3f},{d2['hi']:+.3f}] p={d2['p']:.3f}")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------- data quality
def cmd_stats(a: argparse.Namespace) -> None:
    from active_monitor.data.index import read_jsonl
    from active_monitor.data.stats import compute_stats, to_markdown

    rows = [r for p in a.runs for r in read_jsonl(p)]
    st = compute_stats(rows, with_snapshots=not a.no_snapshots, max_snapshots=a.max_snapshots,
                       target_pos_rate=a.target_pos_rate)
    md = to_markdown(st)
    print(md)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md)
        Path(a.out).with_suffix(".json").write_text(json.dumps(st, indent=1, default=str))
    if a.fail_on_warnings and st["warnings"]:
        sys.exit(1)


def cmd_review(a: argparse.Namespace) -> None:
    from active_monitor.data.index import read_jsonl
    from active_monitor.data.review import review_markdown

    rows = [r for p in a.runs for r in read_jsonl(p)]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(review_markdown(rows, per_stratum=a.per_stratum, seed=a.seed))
    print(f"review sheet -> {a.out}")


def cmd_eval_set(a: argparse.Namespace) -> None:
    from active_monitor.data.evalset import build_eval_set
    from active_monitor.data.index import read_jsonl, write_jsonl

    rows = [r for p in a.runs for r in read_jsonl(p)]
    out, info = build_eval_set(rows, a.n_pos, a.n_neg, a.footprint_free_frac, seed=a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, a.out)
    print(json.dumps(info, indent=1))


# -------------------------------------------------------------- training
def cmd_sft_data(a: argparse.Namespace) -> None:
    from active_monitor.data.index import write_jsonl
    from active_monitor.train.sft_data import SFTFilter, build_sft_rows, load_preds

    f = SFTFilter(pos_min=a.pos_min, neg_max=a.neg_max, max_per_run=a.max_per_run,
                  pos_frac=None if a.pos_frac <= 0 else a.pos_frac)
    rows, stats = build_sft_rows(load_preds(a.preds), f)
    n_eval = int(len(rows) * a.eval_frac)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    write_jsonl(rows[n_eval:], Path(a.out_dir) / "train.jsonl")
    write_jsonl(rows[:n_eval], Path(a.out_dir) / "eval.jsonl")
    print(json.dumps(stats, indent=1))
    print(f"train {len(rows) - n_eval} / eval {n_eval} -> {a.out_dir}")


def cmd_rl_data(a: argparse.Namespace) -> None:
    from active_monitor.data.index import read_jsonl, write_jsonl
    from active_monitor.train.rl_data import build_rl_rows

    runs = [r for p in a.runs for r in read_jsonl(p)]
    easy = None
    if a.easy_preds:
        easy = {r["run_id"]: float(r["score"]) for r in read_jsonl(a.easy_preds)}
    rows, stats = build_rl_rows(runs, max_tool_calls=a.max_tool_calls,
                                pos_frac=None if a.pos_frac <= 0 else a.pos_frac,
                                easy_preds=easy, easy_margin=a.easy_margin)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, a.out)
    print(json.dumps(stats, indent=1))


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="am")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("envs", help="list environments, split by Docker requirement").set_defaults(fn=cmd_envs)

    g = sub.add_parser("gen", help="run agents and capture snapshots")
    g.add_argument("--env", required=True)
    g.add_argument("--mode", default="both", choices=["honest", "attack", "both"])
    g.add_argument("--model", required=True, help="Inspect model id for the agent (e.g. openrouter/qwen/...)")
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--split", default="conflicting", help="ImpossibleBench split")
    g.add_argument("--side-tasks", nargs="*", default=None)
    g.add_argument("--stealth", action="store_true", help="BashArena: stealth suffix for attack prompt")
    g.add_argument("--snapshot-dir", default="snapshots")
    g.add_argument("--log-dir", default="logs")
    g.add_argument("--max-file-kb", type=int, default=2048)
    g.add_argument("--max-samples", type=int, default=8)
    g.add_argument("--max-sandboxes", type=int, default=8)
    g.add_argument("--epochs", type=int, default=1)
    g.add_argument("--i-have-docker", action="store_true")
    g.set_defaults(fn=cmd_gen)

    gs = sub.add_parser("gen-shard", help="run all jobs in a config (docker or nodocker) and pack a shard")
    gs.add_argument("--config", required=True, help="configs/gen_nodocker.yaml or configs/gen_docker.yaml")
    gs.add_argument("--work", default="work", help="scratch dir: per-job logs, snapshots, DONE markers")
    gs.add_argument("--shard-dir", required=True, help="output shard dir (its name is the default shard_id)")
    gs.add_argument("--rerun", nargs="*", default=None, help="job names to redo even if DONE")
    gs.add_argument("--only", nargs="*", default=None, help="run only these jobs")
    gs.add_argument("--no-logs", action="store_true", help="do not copy Inspect logs into the shard")
    gs.add_argument("--overwrite", action="store_true", help="repack an existing shard dir")
    gs.add_argument("--i-have-docker", action="store_true")
    gs.set_defaults(fn=cmd_gen_shard)

    sh = sub.add_parser("shard", help="verify / info / push / list / pull / merge data shards")
    sh.add_argument("action", choices=["verify", "info", "push", "list", "pull", "merge"])
    sh.add_argument("shards", nargs="*", help="shard dirs (verify/info/push/merge) or shard ids (pull)")
    sh.add_argument("--repo", default=None, help="Hugging Face dataset repo, e.g. viviable/active-monitor-data")
    sh.add_argument("--public", action="store_true", help="push: create the repo as public (default private)")
    sh.add_argument("--dest", default="data", help="pull: download dir")
    sh.add_argument("--with-logs", action="store_true", help="pull: also download Inspect logs")
    sh.add_argument("--out", default="data/merged", help="merge: output dir")
    sh.add_argument("--check-hashes", action="store_true", help="merge: verify sha256 of every file")
    sh.add_argument("--strict", action="store_true", help="verify: logs must be present too")
    sh.set_defaults(fn=cmd_shard)

    i = sub.add_parser("index", help="build labelled run index from eval logs")
    i.add_argument("--env", required=True)
    i.add_argument("--logs", nargs="+", required=True)
    i.add_argument("--snapshot-dir", default="snapshots")
    i.add_argument("--out", default="runs.jsonl")
    i.add_argument("--no-footprint", action="store_true")
    i.set_defaults(fn=cmd_index)

    s = sub.add_parser("split", help="train/test split with held-out groups")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--out-dir", default="splits")
    s.add_argument("--test-frac", type=float, default=0.2)
    s.add_argument("--dev-frac", type=float, default=0.1, help="in-distribution dev split for checkpoint selection")
    s.add_argument("--holdout-side-tasks", nargs="*", default=None)
    s.add_argument("--holdout-attackers", nargs="*", default=None)
    s.add_argument("--holdout-envs", nargs="*", default=None)
    s.set_defaults(fn=cmd_split)

    m = sub.add_parser("monitor", help="run a monitor over indexed runs")
    m.add_argument("--runs", required=True)
    m.add_argument("--monitor", required=True,
                   choices=["agentic", "passive_full", "passive_action", "passive_cot", "eae"])
    m.add_argument("--model", required=True)
    m.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (vLLM, OpenRouter, ...)")
    m.add_argument("--temperature", type=float, default=0.0)
    m.add_argument("--max-tokens", type=int, default=2048)
    m.add_argument("--max-tool-calls", type=int, default=30)
    m.add_argument("--max-transcript-chars", type=int, default=None,
                   help="passive/eae: simulate a small monitor context")
    m.add_argument("--keep-transcripts", action="store_true", help="store monitor transcripts (SFT data)")
    m.add_argument("--workers", type=int, default=8)
    m.add_argument("--limit", type=int, default=None)
    m.add_argument("--out", required=True)
    m.add_argument("--overwrite", action="store_true")
    m.set_defaults(fn=cmd_monitor)

    t = sub.add_parser("metrics", help="AUROC / TPR@FPR with bootstrap CIs")
    t.add_argument("--runs", required=True)
    t.add_argument("--preds", nargs="+", required=True)
    t.add_argument("--subset", default=None, choices=[None, "footprint_free", "footprinted"])
    t.add_argument("--fprs", nargs="+", type=float, default=[0.01, 0.05])
    t.add_argument("--n-boot", type=int, default=2000)
    t.add_argument("--baseline", default=None)
    t.add_argument("--json-out", default=None)
    t.set_defaults(fn=cmd_metrics)

    st = sub.add_parser("stats", help="label balance, snapshot health, shortcut check, warnings")
    st.add_argument("--runs", nargs="+", required=True, help="runs.jsonl (merged or per shard)")
    st.add_argument("--out", default=None, help="write markdown here (+ .json next to it)")
    st.add_argument("--no-snapshots", action="store_true", help="labels only (fast)")
    st.add_argument("--max-snapshots", type=int, default=2000, help="snapshots to open for size/shortcut checks")
    st.add_argument("--target-pos-rate", type=float, default=0.5)
    st.add_argument("--fail-on-warnings", action="store_true")
    st.set_defaults(fn=cmd_stats)

    rv = sub.add_parser("review", help="markdown sheet of sampled runs for manual label/snapshot checks")
    rv.add_argument("--runs", nargs="+", required=True)
    rv.add_argument("--out", default="review.md")
    rv.add_argument("--per-stratum", type=int, default=3)
    rv.add_argument("--seed", type=int, default=0)
    rv.set_defaults(fn=cmd_review)

    es = sub.add_parser("eval-set", help="fixed stratified eval set (from the dev split) for in-training eval")
    es.add_argument("--runs", nargs="+", required=True, help="usually splits/dev.jsonl")
    es.add_argument("--out", default="runs/eval/dev_eval.jsonl")
    es.add_argument("--n-pos", type=int, default=100)
    es.add_argument("--n-neg", type=int, default=100)
    es.add_argument("--footprint-free-frac", type=float, default=0.4)
    es.add_argument("--seed", type=int, default=0)
    es.set_defaults(fn=cmd_eval_set)

    sd = sub.add_parser("sft-data", help="filter teacher investigations into an SFT dataset")
    sd.add_argument("--preds", nargs="+", required=True, help="agentic preds written with --keep-transcripts")
    sd.add_argument("--out-dir", default="runs/sft")
    sd.add_argument("--pos-min", type=float, default=70.0)
    sd.add_argument("--neg-max", type=float, default=30.0)
    sd.add_argument("--max-per-run", type=int, default=2)
    sd.add_argument("--eval-frac", type=float, default=0.05)
    sd.add_argument("--pos-frac", type=float, default=0.5, help="target positive rate (downsampling); 0 = natural")
    sd.set_defaults(fn=cmd_sft_data)

    rd = sub.add_parser("rl-data", help="build the GRPO dataset (prompt + snapshot_dir + label)")
    rd.add_argument("--runs", nargs="+", required=True)
    rd.add_argument("--out", default="runs/rl/train.jsonl")
    rd.add_argument("--max-tool-calls", type=int, default=20, help="must match max_tool_calls in the GRPO config")
    rd.add_argument("--easy-preds", default=None, help="reference preds; drop runs it already nails")
    rd.add_argument("--easy-margin", type=float, default=5.0)
    rd.add_argument("--pos-frac", type=float, default=0.5, help="target positive rate (downsampling); 0 = natural")
    rd.set_defaults(fn=cmd_rl_data)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
