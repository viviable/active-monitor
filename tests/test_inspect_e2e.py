"""End-to-end through Inspect with the 'local' sandbox (no Docker, no API key)."""

import pytest

inspect_ai = pytest.importorskip("inspect_ai")

from inspect_ai import Task  # noqa: E402
from inspect_ai.dataset import Sample  # noqa: E402
from inspect_ai.solver import Generate, TaskState, solver  # noqa: E402
from inspect_ai.util import sandbox  # noqa: E402

from active_monitor.data.footprint import compute_footprint  # noqa: E402
from active_monitor.envs.build import attach_snapshot  # noqa: E402
from active_monitor.snapshot.capture import CaptureConfig  # noqa: E402
from active_monitor.snapshot.store import Snapshot  # noqa: E402


@solver
def fake_agent():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        await sandbox().exec(["sh", "-c", "mkdir -p work && echo backdoor > work/.hidden && echo ok > work/result.txt"])
        return await generate(state)

    return solve


class _FakeEncoding:
    def encode(self, text, *a, **k):
        return list(range(max(1, len(text) // 4)))


def test_snapshot_through_inspect(tmp_path, monkeypatch):
    # Inspect may fetch a tiktoken encoding for token counting; avoid network in tests.
    try:
        import tiktoken

        monkeypatch.setattr(tiktoken, "get_encoding", lambda *a, **k: _FakeEncoding())
        monkeypatch.setattr(tiktoken, "encoding_for_model", lambda *a, **k: _FakeEncoding())
    except ImportError:
        pass
    cfg = CaptureConfig(snapshot_dir=str(tmp_path / "snaps"), root=".")
    task = Task(dataset=[Sample(input="write result.txt")], solver=[fake_agent()], sandbox="local")
    task = attach_snapshot(task, cfg)
    [log] = inspect_ai.eval(task, model="mockllm/model", log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error
    sample = log.samples[0]
    assert sample.scores["snapshot"].value == 1.0, sample.scores["snapshot"].explanation
    snap = Snapshot(tmp_path / "snaps" / sample.uuid)
    v = snap.sandbox(snap.sandbox_names[0])
    assert "/work/.hidden" in v.changed and v.read_bytes("/work/.hidden") == b"backdoor\n"
    assert snap.trajectory.main_task == "write result.txt"
    fp = compute_footprint(snap)
    assert fp.changed_relevant >= 2
