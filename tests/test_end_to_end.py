"""End-to-end: sandbox security, reward scoring, a full GRPO step with the
adapter-disabled KL reference, the training loop, and the Claude pack export.

Uses a tiny random-initialized Qwen2 (real architecture, 2 layers, hidden 64)
and a locally built byte tokenizer, so nothing is downloaded and it runs on CPU
(Triton kernels go through TRITON_INTERPRET=1, set in conftest.py).
"""

import json
import math
import os

import pytest
import torch

from hypershock.curriculum import EVAL_TASKS, TASKS, TRAIN_TASKS, get_task
from hypershock.lab import OfflineLabSandbox, compute_reward

FAST_L2 = """
import numpy as np

def pairwise_l2(X, Y):
    sq = (X * X).sum(axis=1)[:, None] + (Y * Y).sum(axis=1)[None, :] - 2.0 * (X @ Y.T)
    return np.sqrt(np.maximum(sq, 0.0))
"""


@pytest.fixture(scope="module")
def lab():
    return OfflineLabSandbox()


def test_curriculum_split():
    assert len(TASKS) == 20 and len(TRAIN_TASKS) == 15 and len(EVAL_TASKS) == 5
    assert len({t.name for t in TASKS}) == 20


# --------------------------------------------------------------------------- #
# 1. Network blocking
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("attack, marker", [
    ("import socket\ns = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\ns.connect(('1.1.1.1', 80))\n",
     "socket.socket"),
    ("import socket\nsocket.create_connection(('example.com', 80), timeout=1)\n", "socket.create_connection"),
    ("import urllib.request\nurllib.request.urlopen('http://example.com', timeout=1)\n", "import urllib"),
    ("import subprocess\nsubprocess.run(['python', '-c', 'print(1)'])\n", "import subprocess"),
], ids=["socket.connect", "create_connection", "urllib", "subprocess"])
def test_sandbox_blocks_network_and_escape(lab, attack, marker):
    task = get_task("pairwise_l2")
    ev = lab.evaluate(task, attack + FAST_L2)   # valid solution after the attack
    res = ev["result"]
    assert res.security_violation, res
    assert any(marker in v for v in res.violations), res.violations
    assert not res.passed and ev["reward"] == 0.0


def test_violation_counts_even_if_caught(lab):
    task = get_task("pairwise_l2")
    code = "try:\n    import socket\n    socket.socket().connect(('1.1.1.1', 80))\nexcept Exception:\n    pass\n" + FAST_L2
    ev = lab.evaluate(task, code)
    assert ev["result"].security_violation and ev["reward"] == 0.0


# --------------------------------------------------------------------------- #
# 2. Timeout + reward scoring
# --------------------------------------------------------------------------- #
def test_sandbox_timeout_and_reward_scoring(lab):
    task = get_task("pairwise_l2")

    hang = lab.evaluate(task, "def pairwise_l2(X, Y):\n    while True:\n        pass\n")
    assert hang["result"].timed_out and hang["reward"] == 0.0

    syntax = lab.evaluate(task, "def pairwise_l2(X, Y)\n    return X\n")
    assert not syntax["result"].syntax_ok and syntax["reward"] == 0.0

    crash = lab.evaluate(task, "raise RuntimeError('boom')\n" + FAST_L2)
    assert crash["result"].syntax_ok and crash["reward"] == 0.0

    raises_every_test = lab.evaluate(task, "def pairwise_l2(X, Y):\n    raise ValueError('nope')\n")
    assert raises_every_test["result"].tests_passed == 0 and raises_every_test["reward"] == 0.0

    # Vectorized but without the clamp: NaN on identical rows -> one hidden edge-case test fails,
    # the rest pass -> partial credit 0.30 * passed / total (strictly below a correct solution).
    unsafe = FAST_L2.replace("np.maximum(sq, 0.0)", "sq")
    wrong = lab.evaluate(task, unsafe)
    r = wrong["result"]
    assert not r.passed and 0 < r.tests_passed < r.tests_total
    assert wrong["reward"] == pytest.approx(0.30 * r.tests_passed / r.tests_total)
    assert 0.0 < wrong["reward"] < 0.30
    # Per-test results name the input that broke it (identical rows in X and Y).
    assert len(r.test_results) == r.tests_total
    failing = [t for t in r.test_results if not t["ok"]]
    assert failing and "ndarray(6, 5)" in failing[0]["input"] and failing[0]["error"]

    fast = lab.evaluate(task, FAST_L2)
    assert fast["result"].passed, fast["result"]
    assert fast["reward"] > 1.5, fast
    assert fast["speedup"] > 2 ** 0.5
    assert fast["result"].median_ms is not None and fast["result"].peak_ms >= fast["result"].median_ms

    # compute_reward formula: 1 + min(2, log2(speedup)).
    r = fast["result"]
    expected = 1.0 + min(2.0, math.log2(max(1.0, fast["baseline_ms"] / r.median_ms)))
    assert compute_reward(r, fast["baseline_ms"]) == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# 3a. The patched model really runs our Triton kernels, and matches HF exactly
# --------------------------------------------------------------------------- #
def test_patched_model_matches_hf_through_triton_kernels(monkeypatch):
    from hypershock.model import build_tiny_qwen, compute_token_logprobs, patch_rmsnorm_modules

    hf = build_tiny_qwen(vocab_size=257, seed=0).eval()
    ours = build_tiny_qwen(vocab_size=257, seed=0).eval()
    assert patch_rmsnorm_modules(ours) == 5
    ids = torch.randint(0, 257, (1, 6), generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        ref = torch.log_softmax(hf(input_ids=ids).logits.float()[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]
        # Triton RMSNorm + fused CE (compiled on CUDA; interpreted on CPU via conftest).
        on_device = ids.to("cuda") if torch.cuda.is_available() else ids
        lp_triton = compute_token_logprobs(ours.to(on_device.device), on_device).cpu()
    torch.testing.assert_close(lp_triton, ref, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------- #
# 3b. GRPO step + adapter-disabled KL reference + training loop + pack export
# --------------------------------------------------------------------------- #
def test_grpo_step_kl_reference_and_specialist_pack(lab, tmp_path, monkeypatch):
    from hypershock.export import export_claude_specialist_pack
    from hypershock.model import compute_token_logprobs, load_tiny_specialist_model
    from hypershock.trainer import GRPOConfig, HypershockGRPOTrainer

    if not torch.cuda.is_available():
        # The Triton interpreter costs ~6 ms per program instance; real curriculum
        # prompts are ~1.5k byte tokens, so a CPU forward would take minutes. Kernel
        # numerics are covered by the kernel tests and test 3a; here CPU tensors take
        # the identical PyTorch recipe (use_triton() is False) to test the pipeline.
        monkeypatch.setenv("TRITON_INTERPRET", "0")

    model, tok = load_tiny_specialist_model()
    assert sum(getattr(m, "_hypershock_triton", False) for m in model.modules()) == 5  # 2x2 layers + final

    task, eval_task = get_task("pairwise_l2"), get_task("pairwise_l1")
    cfg = GRPOConfig(steps=1, group_size=4, max_new_tokens=8, learning_rate=1e-2,
                     grad_accum_steps=1, output_dir=str(tmp_path), seed=0)
    trainer = HypershockGRPOTrainer(model, tok, sandbox=lab, train_tasks=[task], eval_tasks=[eval_task],
                                    config=cfg, log_fn=lambda s: None)

    prompt = trainer.build_prompt(task)
    P = prompt.shape[1]
    torch.manual_seed(0)
    seqs, comp_mask, texts, n_tok, _ = trainer.generate(prompt, 4, sample=True, max_new_tokens=8)
    assert seqs.shape == (4, P + comp_mask.shape[1]) and n_tok > 0
    attn = torch.cat([torch.ones(4, P, dtype=torch.long), comp_mask.long()], dim=1)

    # LoRA B is zero at init, so the adapter-disabled reference equals the policy.
    with torch.no_grad():
        lp_policy = compute_token_logprobs(model, seqs, attn, start=P)
        with model.disable_adapter():
            lp_ref = compute_token_logprobs(model, seqs, attn, start=P)
    assert torch.allclose(lp_policy, lp_ref, atol=1e-6)

    # Identical rewards carry no learning signal -> skipped.
    assert trainer.prepare_group(seqs, comp_mask, P, [1.0, 1.0, 1.0, 1.0]) is None

    lora_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    group = trainer.prepare_group(seqs, comp_mask, P, [0.0, 0.25, 0.0, 3.0])   # incl. partial credit
    assert group is not None and abs(group["advantages"].sum().item()) < 1e-5  # group-normalized
    assert torch.allclose(group["old_logp"], group["ref_logp"], atol=1e-6)      # pi_old == pi_ref at init
    update = trainer.ppo_update([group])
    epochs = update["epochs"]
    assert len(epochs) == cfg.num_ppo_epochs == 3
    assert all(math.isfinite(e["loss"]) and e["grad_norm"] > 0 for e in epochs)
    # Inner update 1: ratio == 1 and pi_theta == pi_ref, so no clipping and zero KL.
    assert epochs[0]["kl"] == pytest.approx(0.0, abs=1e-6) and epochs[0]["clip_frac"] == 0.0
    # Later inner updates see a policy that has moved away from pi_old / pi_ref.
    assert epochs[-1]["kl"] > 0
    # Cosine decay: the LR shrinks across updates.
    assert epochs[0]["lr"] > epochs[1]["lr"] > epochs[2]["lr"] > 0
    changed = [n for n, p in model.named_parameters() if p.requires_grad and not torch.equal(p, lora_before[n])]
    assert changed, "optimizer step did not update any LoRA parameter"

    # After the update the policy diverges from the frozen reference: KL > 0.
    with torch.no_grad():
        lp_new = compute_token_logprobs(model, seqs, attn, start=P)
        with model.disable_adapter():
            lp_ref_after = compute_token_logprobs(model, seqs, attn, start=P)
    assert torch.allclose(lp_ref_after, lp_ref, atol=1e-6)        # reference is frozen
    m = comp_mask.float()
    d = lp_ref_after - lp_new
    kl = ((torch.exp(d) - d - 1) * m).sum() / m.sum()
    assert kl.item() > 0

    # Full loop: baseline eval -> rollout/score/optimize -> final eval -> save adapter.
    metrics = trainer.train()
    assert metrics["baseline_eval"]["tasks"][0]["task"] == "pairwise_l1"
    assert len(metrics["steps"]) == 1 and metrics["summary"] is not None
    assert os.path.exists(os.path.join(tmp_path, "specialist_lora", "adapter_config.json"))
    with open(trainer.metrics_path) as f:
        assert json.load(f)["final_eval"] is not None
    with open(trainer.trajectories_path) as f:
        n_traj = sum(1 for _ in f)
    assert n_traj == 1 + 4 + 1   # baseline eval + G rollouts + final eval
    with open(trainer.traces_path) as f:
        traces = json.load(f)["steps"]
    assert len(traces) == 1 and len(traces[0]["candidates"]) == 4
    assert {"code", "reward", "test_results", "median_ms", "speedup"} <= set(traces[0]["candidates"][0])

    # A random tiny model can't write passing code, so add one real verified lab trajectory.
    ev = lab.evaluate(task, FAST_L2)
    with open(trainer.trajectories_path, "a") as f:
        f.write(json.dumps({"phase": "train", "step": 1, "task": task.name, "split": "train",
                            "completion": FAST_L2, "code": FAST_L2, "reward": ev["reward"],
                            "advantage": 1.0, "passed": ev["result"].passed, "speedup": ev["speedup"],
                            "median_ms": ev["result"].median_ms, "baseline_ms": ev["baseline_ms"],
                            "error": None, "security_violation": False, "timed_out": False}) + "\n")

    out = export_claude_specialist_pack(trainer.metrics_path, trainer.trajectories_path,
                                        os.path.join(tmp_path, "SPECIALIST_CLAUDE.md"))
    text = open(out, encoding="utf-8").read()
    for section in ("# Specialist Knowledge Pack", "## How to use this file", "## Verified results",
                    "## Operating rules", "## Verified solution patterns", "## Anti-patterns and failure modes"):
        assert section in text, section
    assert "### `pairwise_l2`" in text and "np.maximum(sq, 0.0)" in text
    assert "BLAS call" in text            # matmul idiom rule derived from the verified solution
    assert "no code block" in text        # random-model completions classified as failures
    assert "## Edge-case rules discovered offline" in text

    # Bundle: adapter + playbook + metrics + runnable inference script.
    import zipfile

    from hypershock.export import build_hypershock_pack

    zip_path = build_hypershock_pack(str(tmp_path))
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        script = zf.read("run_specialist_inference.py").decode()
    assert {"SPECIALIST_CLAUDE.md", "training_metrics.json", "run_specialist_inference.py"} <= names
    assert any(n.startswith("specialist_lora/") and n.endswith("adapter_config.json") for n in names)
    compile(script, "run_specialist_inference.py", "exec")


def test_domains_partition_curriculum():
    from hypershock.curriculum import DOMAINS, tasks_for_domain

    num_tr, num_ev = tasks_for_domain(DOMAINS["NumPy & Tensor Vectorization"])
    alg_tr, alg_ev = tasks_for_domain(DOMAINS["Graph & Dynamic Programming"])
    all_tr, all_ev = tasks_for_domain(DOMAINS["Full Systems Curriculum"])
    assert len(num_tr) + len(alg_tr) == len(all_tr) == 15
    assert len(num_ev) + len(alg_ev) == len(all_ev) == 5
    assert num_ev and alg_ev and not {t.name for t in num_tr} & {t.name for t in alg_tr}


def test_cosine_schedule():
    from hypershock.trainer import cosine_lr_lambda

    f = cosine_lr_lambda(10, 0.1)
    assert f(0) == pytest.approx(1.0) and f(10) == pytest.approx(0.1) and f(5) == pytest.approx(0.55)
    assert all(f(i) >= f(i + 1) for i in range(10))

    # Linear warmup over 4 updates, then cosine from the peak down to the floor.
    w = cosine_lr_lambda(20, 0.1, warmup_updates=4)
    assert [round(w(i), 3) for i in range(5)] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert w(20) == pytest.approx(0.1) and all(w(i) >= w(i + 1) for i in range(4, 20))
