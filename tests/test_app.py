"""Gradio UI: layout builds, the training stream runs end-to-end, the arena verifies
both models in the sandbox, and the export tab finds the pack."""

import os
import sys

import pytest
import torch

gr = pytest.importorskip("gradio")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402


@pytest.fixture
def cpu_fast(monkeypatch, tmp_path):
    if not torch.cuda.is_available():
        # Model-level work uses the PyTorch kernel recipes on CPU (see test_end_to_end 3b).
        monkeypatch.setenv("TRITON_INTERPRET", "0")
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path))
    app._free_model()
    yield tmp_path
    app._free_model()


def test_build_demo():
    demo = app.build_demo()
    assert isinstance(demo, gr.Blocks)


def test_chart_renders():
    steps = [{"step": 1, "mean_reward": 0.5, "rewards": [0, 1]}, {"step": 2, "mean_reward": 1.5, "rewards": [1, 2]}]
    evals = [{"step": 0, "pass_rate": 0.2}, {"step": 2, "pass_rate": 0.6}]
    fig = app._chart(steps, evals)
    assert len(fig.axes) == 2 and fig.axes[0].lines


def test_custom_task_is_verifiable():
    task = app.custom_task(app.CUSTOM_CODE, app.CUSTOM_INPUTS)
    assert task.entry_point == "moving_average"
    fast = ("import numpy as np\n"
            "def moving_average(a, k):\n"
            "    if k > len(a):\n        return np.zeros(0)\n"
            "    c = np.concatenate(([0.0], np.cumsum(a)))\n"
            "    return (c[k:] - c[:-k]) / k\n")
    ev = app.LAB.evaluate(task, fast)
    assert ev["result"].passed and ev["reward"] > 1.0


def test_train_stream_arena_and_export(cpu_fast):
    outputs = list(app.train_ui(app.TINY_MODEL, "Data Structures & Graph Algorithms", 2, 2, 8, True))
    log, code, table, chart, status = outputs[-1]
    assert status.startswith("**Done.**"), log[-2000:]
    assert len(table) == 2 and chart is not None
    assert os.path.exists(cpu_fast / "hypershock_pack.zip")
    assert os.path.exists(cpu_fast / "specialist_lora" / "adapter_config.json")

    base_code, base_badges, spec_code, spec_badges, verdict = app.arena_ui("bfs_hops", "", "", 8)
    assert "hs-badge" in base_badges and "hs-badge" in spec_badges
    assert "`bfs_hops`" in verdict

    # Reload the saved adapter from disk (as after an app restart).
    app._free_model()
    *_, verdict2 = app.arena_ui("bfs_hops", "", "", 8)
    assert "`bfs_hops`" in verdict2 and "No adapter" not in verdict2

    md, zip_file, info = app.load_pack()
    assert md.startswith("# Specialist Knowledge Pack") and zip_file.endswith("hypershock_pack.zip")
    assert "Held-out pass rate" in info
