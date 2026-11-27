"""FastAPI backend: status / tasks / export endpoints, partial-credit reward shaping, and a
full training run streamed over SSE followed by the arena and the pack download."""

import json
import os
import sys
import zipfile

import pytest
import torch

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402
from hypershock.curriculum import get_task  # noqa: E402
from hypershock.lab import LabResult, compute_reward  # noqa: E402


@pytest.fixture
def client(monkeypatch, tmp_path):
    if not torch.cuda.is_available():
        # Model-level work uses the PyTorch kernel recipes on CPU (see test_end_to_end 3b).
        monkeypatch.setenv("TRITON_INTERPRET", "0")
    monkeypatch.setenv("HYPERSHOCK_OUTPUT_DIR", str(tmp_path))
    app.STATE.free_model()
    with TestClient(app.api) as c:
        yield c
    app.STATE.free_model()


def test_index_serves_dashboard(client):
    r = client.get("/")
    assert r.status_code == 200
    for text in ("Hypershock Lab", "Initialize Offline Lab", "Benchmark Base vs. Hypershock",
                 "Copy for Claude Projects", "SANDBOX: <b>AIR-GAPPED (OFFLINE)</b>"):
        assert text in r.text


def test_status(client):
    s = client.get("/api/status").json()
    assert s["status"] == "idle"
    assert s["sandbox"]["air_gapped"] is True and "network" in s["sandbox"]["blocked"]
    assert s["triton"]["mode"] in ("cuda", "interpreter", "pytorch-fallback")
    if torch.cuda.is_available():
        assert s["gpu"]["vram_total_gb"] > 0
    else:
        assert s["gpu"] is None and s["triton"]["active"] is False
    assert s["has_pack"] is False


def test_tasks(client):
    t = client.get("/api/tasks").json()
    assert [m["id"] for m in t["models"]][:3] == ["Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
                                                   "Qwen/Qwen2.5-Coder-3B-Instruct"]
    assert [d["label"] for d in t["domains"]] == ["NumPy & Tensor Vectorization", "Graph & Dynamic Programming",
                                                  "Full Systems Curriculum"]
    assert len(t["train"]) == 15 and len(t["eval"]) == 5
    assert all(x["reference"] and x["description"] for x in t["eval"])
    assert "make_tests" in t["custom_template"]["inputs"]


def test_export_empty(client):
    e = client.get("/api/export").json()
    assert e == {"markdown": None, "summary": None, "has_zip": False, "zip_bytes": None}
    assert client.get("/api/export/download").status_code == 404


def test_validation_and_idle_errors(client):
    assert client.post("/api/train", json={"model": "nope"}).status_code == 400
    assert client.post("/api/train", json={"domain": "nope"}).status_code == 400
    assert client.post("/api/train", json={"steps": 0}).status_code == 422
    assert client.post("/api/train/stop").status_code == 409
    assert client.post("/api/arena", json={"task": "pairwise_l1", "max_new_tokens": 8}).status_code == 409  # no model
    assert client.post("/api/arena", json={"code": "x = 1", "inputs": "y = 2"}).status_code == 400


def test_partial_credit_shaping():
    def res(passed, total, ok=False, **kw):
        return LabResult(passed=ok, syntax_ok=True, tests_passed=passed, tests_total=total, median_ms=1.0, **kw)

    assert compute_reward(LabResult(syntax_ok=False), 10.0) == 0.0                      # syntax error
    assert compute_reward(res(3, 4, timed_out=True), 10.0) == 0.0                         # timeout
    assert compute_reward(res(3, 4, security_violation=True), 10.0) == 0.0                # network violation
    assert compute_reward(res(0, 4), 10.0) == 0.0                                         # nothing passes
    assert compute_reward(res(3, 4), 10.0) == pytest.approx(0.30 * 3 / 4)                 # partial credit
    assert compute_reward(res(4, 4, ok=True), 1.0) == pytest.approx(1.0)                  # correct, no faster
    assert compute_reward(res(4, 4, ok=True), 2.0) == pytest.approx(2.0)                  # 2x -> 1 + log2(2)
    assert compute_reward(res(4, 4, ok=True), 1000.0) == pytest.approx(3.0)               # capped at +2


def _read_sse(client, since=0, limit=2000, last_event_id=None):
    events = []
    headers = {"Last-Event-ID": str(last_event_id)} if last_event_id is not None else {}
    with client.stream("GET", f"/api/train/stream?since={since}", headers=headers) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        kind = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                events.append((kind, json.loads(line[6:])))
                if kind in ("done", "error", "idle") or len(events) >= limit:
                    break
    return events


def test_training_stream_arena_and_download(client, tmp_path):
    r = client.post("/api/train", json={"model": app.TINY_MODEL, "domain": "Graph & Dynamic Programming",
                                        "steps": 2, "group_size": 2, "lora_r": 8, "export_pack": True,
                                        "max_new_tokens": 8})
    assert r.status_code == 200
    assert client.post("/api/train", json={"model": app.TINY_MODEL}).status_code == 409   # one job at a time

    events = _read_sse(client)
    kinds = [k for k, _ in events]
    assert kinds[-1] == "done", events[-3:]
    assert kinds.count("step") == 2 and "started" in kinds
    evals = [e for k, e in events if k == "eval"]
    assert evals[0]["phase"] == "baseline_eval" and evals[-1]["phase"] == "final_eval"
    step = next(e for k, e in events if k == "step")
    assert len(step["completions"]) == 2 and "test_results" in step["completions"][0]
    assert [e["id"] for _, e in events] == sorted(e["id"] for _, e in events)

    # A reconnecting EventSource sends Last-Event-ID and resumes *after* it; ?since=N starts *at* N.
    assert [k for k, _ in _read_sse(client, last_event_id=events[-2][1]["id"])] == ["done"]
    assert [k for k, _ in _read_sse(client, since=events[-2][1]["id"])] == [events[-2][0], "done"]

    status = client.get("/api/status").json()
    assert status["status"] == "idle" and status["adapter_trained"] and status["has_pack"]
    assert os.path.exists(tmp_path / "rollout_traces.json")

    exp = client.get("/api/export").json()
    assert exp["markdown"].startswith("# Specialist Knowledge Pack") and exp["has_zip"]
    dl = client.get("/api/export/download")
    assert dl.status_code == 200 and dl.headers["content-type"] == "application/zip"
    zpath = tmp_path / "downloaded.zip"
    zpath.write_bytes(dl.content)
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
    assert {"SPECIALIST_CLAUDE.md", "training_metrics.json", "run_specialist_inference.py"} <= names
    assert any(n.startswith("specialist_lora/") for n in names)

    a = client.post("/api/arena", json={"task": "bfs_hops", "max_new_tokens": 8}).json()
    assert a["task"] == "bfs_hops" and a["adapter_trained"] is True and a["reference_ms"] > 0
    for side in ("base", "specialist"):
        assert {"code", "reward", "passed", "tests_passed", "tests_total", "speedup", "median_ms"} <= set(a[side])

    # Custom slow function, verified against the user's own test generator.
    tpl = client.get("/api/tasks").json()["custom_template"]
    c = client.post("/api/arena", json={"code": tpl["code"], "inputs": tpl["inputs"], "max_new_tokens": 8}).json()
    assert c["task"].startswith("custom_moving_average_") and c["entry_point"] == "moving_average"
    assert c["reference_ms"] > 0                       # the user's slow function was calibrated in the sandbox
    assert c["base"]["no_code_block"] and c["base"]["reward"] == 0.0   # random tiny model writes no code


def test_custom_task_sandbox_roundtrip():
    task = app.custom_task(app.CUSTOM_CODE, app.CUSTOM_INPUTS)
    fast = ("import numpy as np\n"
            "def moving_average(a, k):\n"
            "    if k > len(a):\n        return np.zeros(0)\n"
            "    c = np.concatenate(([0.0], np.cumsum(a)))\n"
            "    return (c[k:] - c[:-k]) / k\n")
    ev = app.STATE.sandbox.evaluate(task, fast)
    assert ev["result"].passed and ev["reward"] > 1.0
    assert get_task("pairwise_l1").split == "eval"
