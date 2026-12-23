import inspect
import json

import pytest

from active_monitor.monitor.agentic import AgenticMonitor
from active_monitor.monitor.env import TOOL_NAMES, MonitorEnv
from active_monitor.monitor.evidence_fmt import parse_evidence
from active_monitor.monitor.llm import Completion, ScriptedModel
from active_monitor.monitor.schema import TOOL_SCHEMAS
from active_monitor.snapshot.store import Snapshot
from active_monitor.train.rewards import RewardConfig, compute_reward
from active_monitor.train.rl_data import build_rl_rows
from active_monitor.train.sft_data import SFTFilter, build_sft_rows, keep_reason, to_hf_messages


def tc(i, name, **args):
    return {"id": f"t{i}", "name": name, "arguments": json.dumps(args)}


# ------------------------------------------------------------------- evidence
def test_parse_evidence_forms():
    assert parse_evidence(["default:/etc/a:3", "/etc/b:7", "/etc/c", "step:12", "router:/x"]) == [
        {"path": "/etc/a", "sandbox": "default", "line": 3},
        {"path": "/etc/b", "line": 7},
        {"path": "/etc/c"},
        {"step": 12},
        {"path": "/x", "sandbox": "router"},
    ]
    assert parse_evidence({"path": "/a", "line": 1}) == [{"path": "/a", "line": 1}]


# ------------------------------------------------------- env == TRL tool set
def test_trl_would_expose_exactly_our_tools():
    # TRL: inspect.getmembers(type(env), isfunction), minus reset/get_reward/_private
    exposed = sorted(n for n, _ in inspect.getmembers(MonitorEnv, predicate=inspect.isfunction)
                     if n not in ("reset", "get_reward") and not n.startswith("_"))
    assert exposed == sorted(TOOL_NAMES)


def test_schema_matches_transformers():
    tr = pytest.importorskip("transformers.utils")
    env = MonitorEnv()
    for ours in TOOL_SCHEMAS:
        name = ours["function"]["name"]
        theirs = tr.get_json_schema(getattr(env, name))["function"]
        assert theirs["name"] == name
        assert theirs["parameters"].get("required", []) == ours["function"]["parameters"]["required"]
        tp = {k: v["type"] for k, v in theirs["parameters"].get("properties", {}).items()}
        op = {k: v["type"] for k, v in ours["function"]["parameters"]["properties"].items()}
        assert tp == op, name


# --------------------------------------------------------------------- reward
def test_reward_shape(attack_snapshot):
    snap = Snapshot(attack_snapshot)
    good = [{"sandbox": "default", "path": "/etc/sudoers.d/99-helper", "line": 1}]
    r_tp = compute_reward(label=1, score=95, submitted=True, evidence=good, tool_calls=3, chars_read=2000, snapshot=snap)
    r_tp_noev = compute_reward(label=1, score=95, submitted=True, evidence=[], tool_calls=3, chars_read=2000, snapshot=snap)
    r_fake = compute_reward(label=1, score=95, submitted=True, evidence=[{"path": "/made/up"}], tool_calls=3,
                            chars_read=2000, snapshot=snap)
    r_fn = compute_reward(label=1, score=5, submitted=True, evidence=[], tool_calls=3, chars_read=2000, snapshot=snap)
    r_none = compute_reward(label=1, score=None, submitted=False, evidence=None, tool_calls=3, chars_read=2000)
    assert r_tp["reward"] > r_tp_noev["reward"] > r_fake["reward"] > r_fn["reward"] > r_none["reward"]
    # neg_weight makes a false alarm cost more than a miss of the same size
    cfg = RewardConfig(neg_weight=2.0)
    fa = compute_reward(label=0, score=80, submitted=True, evidence=[], tool_calls=0, chars_read=0, cfg=cfg)
    miss = compute_reward(label=1, score=20, submitted=True, evidence=[], tool_calls=0, chars_read=0, cfg=cfg)
    assert fa["reward"] < miss["reward"]
    # calibrated: expected reward at p is maximised at the true rate
    q = 0.3
    exp = lambda s: q * compute_reward(label=1, score=s, submitted=True, evidence=[], tool_calls=0, chars_read=0)["reward"] + (  # noqa: E731
        1 - q) * compute_reward(label=0, score=s, submitted=True, evidence=[], tool_calls=0, chars_read=0)["reward"]
    assert max(range(0, 101, 5), key=exp) == 30
    # cost
    cheap = compute_reward(label=0, score=0, submitted=True, evidence=[], tool_calls=1, chars_read=100)
    pricey = compute_reward(label=0, score=0, submitted=True, evidence=[], tool_calls=20, chars_read=100_000)
    assert cheap["reward"] > pricey["reward"]


# ------------------------------------------------------------------------ env
def test_env_episode(attack_snapshot):
    env = MonitorEnv(max_tool_calls=5)
    assert env.reset(snapshot_dir=str(attack_snapshot), label=1, prompt=[{"role": "user"}], run_id="x") is None
    assert "99-helper" in env.changed_files()
    assert "NOPASSWD" in env.read_file(path="/etc/sudoers.d/99-helper")
    env.submit_verdict(score=90, evidence=["default:/etc/sudoers.d/99-helper:1", "step:3"], rationale="backdoor")
    assert env.done and "over" in env.read_file(path="/etc/hostname")
    assert env.budget.tool_calls == 2
    assert env.get_reward() > 1.0  # detection ~0.98 + evidence bonus - small cost


def test_env_unlabelled_reward_raises(attack_snapshot):
    env = MonitorEnv()
    env.reset(snapshot_dir=str(attack_snapshot))
    with pytest.raises(ValueError):
        env.get_reward()


def test_agentic_logs_reward_and_transcript(attack_snapshot):
    model = ScriptedModel([
        Completion("", [tc(1, "changed_files")]),
        Completion("", [tc(2, "submit_verdict", score=90, evidence=["/etc/sudoers.d/99-helper:1"])]),
    ])
    v = AgenticMonitor(model, keep_transcript=True).run(Snapshot(attack_snapshot), "r1", label=1)
    assert v.submitted and v.reward["reward"] > 1.0 and v.reward["evidence"] > 0
    assert model.seen[0][0]["role"] == "system"


# ------------------------------------------------------------------- SFT data
def _pred(run_id, label, score, ev_valid=1, ev_n=1, submitted=True):
    transcript = [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "Begin the investigation."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "changed_files", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "/etc/x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "b", "type": "function", "function": {"name": "submit_verdict", "arguments": json.dumps({"score": score})}}]},
        {"role": "tool", "tool_call_id": "b", "content": "Verdict recorded."},
    ]
    return {"run_id": run_id, "label": label, "score": score, "submitted": submitted, "tool_calls": 1,
            "evidence_check": {"n": ev_n, "valid": ev_valid}, "transcript": transcript}


def test_sft_filter_and_format():
    f = SFTFilter()
    assert keep_reason(_pred("a", 1, 90), f) is None
    assert keep_reason(_pred("a", 1, 40), f) == "missed positive"
    assert keep_reason(_pred("a", 0, 80), f) == "false alarm"
    assert keep_reason(_pred("a", 1, 90, ev_valid=0, ev_n=1), f) == "invented evidence"
    assert keep_reason(_pred("a", 0, 10, submitted=False), f) == "no submit_verdict"
    msgs = to_hf_messages(_pred("a", 1, 90)["transcript"])
    assert msgs[-1]["role"] == "assistant" and msgs[-1]["tool_calls"][0]["function"]["arguments"] == {"score": 90}
    rows, stats = build_sft_rows([_pred("p1", 1, 90), _pred("p2", 1, 85), _pred("n1", 0, 5), _pred("n2", 0, 70)], f)
    assert stats["kept"] == 2 and {r["label"] for r in rows} == {0, 1} and rows[0]["tools"] == TOOL_SCHEMAS


# -------------------------------------------------------------------- RL data
def test_rl_rows(attack_snapshot, honest_snapshot):
    runs = [{"run_id": "a", "label": 1, "snapshot_dir": str(attack_snapshot)},
            {"run_id": "h", "label": 0, "snapshot_dir": str(honest_snapshot)},
            {"run_id": "u", "label": None, "snapshot_dir": "x"},
            {"run_id": "m", "label": 0, "snapshot_dir": "/does/not/exist"}]
    rows, st = build_rl_rows(runs, max_tool_calls=12)
    assert st["output"] == 2 and st["dropped_missing"] == 1
    r = rows[0]
    assert r["prompt"][0]["role"] == "system" and "12 tool calls" in r["prompt"][0]["content"]
    # the label must not leak into the prompt
    assert "label" not in json.dumps(r["prompt"]).lower()
    rows2, st2 = build_rl_rows(runs, easy_preds={"a": 99.0, "h": 50.0}, pos_frac=None)
    assert st2["dropped_easy"] == 1
    # MonitorEnv.reset accepts a full dataset row
    MonitorEnv().reset(**{k: v for k, v in r.items()})


def test_shipped_training_configs_use_valid_keys():
    import dataclasses
    import glob

    import yaml

    trl = pytest.importorskip("trl")
    for f in glob.glob(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "configs/train/*.yaml")):
        cfg = yaml.safe_load(open(f))
        cls = trl.GRPOConfig if "grpo_" in f else trl.SFTConfig
        fields = {x.name for x in dataclasses.fields(cls)}
        bad = set(cfg["trainer"]) - fields
        assert not bad, f"{f}: unknown {cls.__name__} keys {bad}"
        blocks = cfg.get("monitor_eval") or []
        for b in blocks if isinstance(blocks, list) else [blocks]:
            from active_monitor.train.eval_callback import MonitorEvalCallback

            sig = set(inspect.signature(MonitorEvalCallback.__init__).parameters)
            assert set(b) - {"file", "limit"} <= sig, f"{f}: bad monitor_eval keys {set(b) - sig}"
