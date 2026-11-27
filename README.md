# Hypershock

**Offline AI specialization and fast fine-tuning with custom Triton kernels, LoRA and GRPO.**

Hypershock takes an open-weights coding model (`Qwen/Qwen2.5-Coder-1.5B-Instruct`), speeds it up with
hand-written Triton GPU kernels, and lets it **teach itself** a narrow skill (High-Performance Python &
NumPy optimization) inside a locked-down, no-internet "lab". The model writes code, the lab runs it,
checks it against hidden tests, times it, and turns the result into a reward. GRPO uses those rewards to
update small LoRA adapters. At the end, what the model discovered is distilled into a
`SPECIALIST_CLAUDE.md` file you can paste into Claude Projects or a repo's `CLAUDE.md`.

Everything is designed to fit on a single **16 GB NVIDIA T4** (e.g. free Google Colab).

---

## How it works

```
                 ┌──────────────────────────────────────────────────────────┐
                 │  Qwen2.5-Coder-1.5B (fp16, frozen)                       │
                 │   + Triton RMSNorm (patched into every Qwen2RMSNorm)     │
                 │   + LoRA adapters r=16 on q/k/v/o/gate/up/down (trained) │
                 └───────────────┬──────────────────────────────────────────┘
       1. prompt: slow reference │  4 sampled completions (temp 0.85, top-p 0.95)
          code + "make it fast"  ▼
                 ┌──────────────────────────────────────────────────────────┐
                 │  OfflineLabSandbox  (fresh subprocess, no network,       │
                 │  no subprocesses, no file writes, 3 s timeout)           │
                 │   • hidden edge-case tests vs. the reference             │
                 │   • 5 warm-up + 20 timed runs                            │
                 └───────────────┬──────────────────────────────────────────┘
       2. reward per completion  │  0 = fail · 1 = correct · up to +2 for speedup
                                 ▼
                 ┌──────────────────────────────────────────────────────────┐
                 │  GRPO:  A_i = (r_i - mean r) / (std r + 1e-8)            │
                 │  loss = -[min(ratio·A, clip(ratio)·A) - 0.04·KL]         │
                 │  KL reference = same model with LoRA disabled            │
                 │  (zero extra VRAM, no second model copy)                 │
                 └───────────────┬──────────────────────────────────────────┘
       3. after N steps          ▼
          held-out eval (before vs after) → outputs/SPECIALIST_CLAUDE.md
```

### The pieces

| File | What it does |
|---|---|
| `hypershock/kernels/rmsnorm.py` | Fused RMSNorm forward + backward in Triton. One GPU program per row; the whole row is reduced on-chip in fp32 and written once, instead of ~10 separate PyTorch kernels each round-tripping through VRAM. |
| `hypershock/kernels/cross_entropy.py` | Fused cross-entropy. Streams each row of the 151,936-word vocabulary through an *online log-sum-exp* (running max + running sum) and writes the gradient **into the logits buffer itself**, so the >1.2 GB fp32 probability matrix PyTorch would allocate never exists. |
| `hypershock/model.py` | Loads Qwen in fp16 with gradient checkpointing, swaps every `Qwen2RMSNorm` onto the Triton kernel, adds LoRA, and provides `compute_token_logprobs` (runs the LM head + fused CE in checkpointed chunks so VRAM never spikes). |
| `hypershock/lab.py` | `OfflineLabSandbox` and `compute_reward`. Runs candidate code in an isolated `python -I` subprocess with network, process-spawning, `ctypes` and file writes disabled; expected outputs and timers are captured *before* candidate code runs so it can't fake a pass. |
| `hypershock/curriculum.py` | 20 tasks (15 train / 5 held-out): pairwise distances, sliding windows, CSR sparse mat-vec, cosine top-k, Dijkstra, run-length encoding, 2-D convolution, histograms, softmax, LIS, … Each has a slow reference, strict edge-case tests and a benchmark input. |
| `hypershock/trainer.py` | `HypershockGRPOTrainer`: baseline eval → rollouts → rewards → GRPO update (AdamW 2e-5, grad accumulation, grad-norm clip 1.0, fp16 loss scaling) → final eval → saves the LoRA adapter. Logs everything live. |
| `hypershock/export.py` | `export_claude_specialist_pack`: mines the recorded trajectories for idioms that show up in passing vs. failing code, measured speedups and failure modes, and writes `SPECIALIST_CLAUDE.md`. Only states what the lab measured. |
| `train_specialist.py` | Command-line entry point. |

### The reward

```
reward = 0.0                                   syntax error, timeout, security violation, or any test fails
reward = 1.0 + min(2.0, log2(baseline_ms / candidate_ms))     all hidden tests pass
```

`baseline_ms` is measured by running the slow reference **on your machine** (median of 20 runs), so the
speedup compares like with like. A correct copy of the reference scores 1.0; a 4x-faster correct solution
scores 3.0 (the cap).

---

## Setup

### Option A: Google Colab / Linux with an NVIDIA GPU (recommended, what it's built for)

1. In Colab: **Runtime → Change runtime type → T4 GPU**.
2. Install:

   ```bash
   git clone https://github.com/siddharthsivaramancode/Hypershock-ml.git
   cd Hypershock-ml
   pip install -e ".[dev]"        # torch, triton, transformers, peft, accelerate, numpy, pytest
   ```

3. Check everything works on the GPU:

   ```bash
   pytest -v                                    # kernels, sandbox, GRPO pipeline
   python benchmarks/bench_rmsnorm.py           # Triton vs PyTorch: latency + VRAM
   python benchmarks/calibrate_curriculum.py    # times every task's reference
   ```

4. Train:

   ```bash
   python train_specialist.py --steps 60 --group-size 4
   ```

   The first run downloads the model (~3 GB) from Hugging Face. After that you can cut the network
   completely:

   ```bash
   HF_HUB_OFFLINE=1 python train_specialist.py --steps 60 --local-files-only
   ```

### Option B: Windows

PyTorch on Windows doesn't ship Triton, so install the community build:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # CUDA build if you have an NVIDIA GPU
pip install triton-windows
pip install -e ".[dev]"
```

### Option C: CPU only (no NVIDIA GPU)

Everything still runs, just not fast:

* `pytest -v` automatically runs the Triton kernels through Triton's **CPU interpreter**
  (`TRITON_INTERPRET=1`, set in `tests/conftest.py`), so kernel correctness is still verified.
* The model code falls back to numerically identical PyTorch versions of the kernels on CPU.
* `python train_specialist.py --tiny --steps 2 --max-new-tokens 16` runs the whole pipeline on a tiny
  random 2-layer Qwen2 in under a minute. (A random model can't write working code, so every reward is 0;
  this only checks the plumbing.)
* Training the real 1.5B model on CPU is not practical.

---

## Training options

```
python train_specialist.py [options]

  --steps N            GRPO steps; one curriculum task per step (default 30)
  --group-size G       completions sampled per task (default 4)
  --model-name NAME    Hugging Face model id (default Qwen/Qwen2.5-Coder-1.5B-Instruct)
  --output-dir DIR     where results go (default outputs/)
  --max-new-tokens N   max tokens per completion (default 512; lower it if you run out of memory)
  --lr LR              AdamW learning rate (default 2e-5)
  --beta B             KL penalty (default 0.04)
  --grad-accum K       tasks per optimizer update (default 4)
  --seed S
  --local-files-only   never contact the Hugging Face hub
  --tiny               tiny random model for a smoke test
```

### What you get in `outputs/`

| File | Contents |
|---|---|
| `training_metrics.json` | Config, baseline eval, every step (rewards, pass rate, best speedup, loss, KL, grad norm, peak VRAM, tokens/sec), final eval, before/after summary. Updated live. |
| `trajectories.jsonl` | Every completion the model wrote, the extracted code, its reward, speedup and error. |
| `specialist_lora/` | The trained LoRA adapter (load with `peft.PeftModel.from_pretrained`). |
| `SPECIALIST_CLAUDE.md` | The knowledge pack: before/after results, operating rules, best verified solutions, failure modes. Paste into a Claude Project or a `CLAUDE.md`. |

---

## Tests

```bash
pytest -v
```

| Test file | Checks |
|---|---|
| `tests/test_rmsnorm.py` | Triton RMSNorm output and input/weight gradients match PyTorch (hidden 1024/2048/4096 + a non-power-of-2 size; fp32/fp16, plus bf16 on Ampere+). |
| `tests/test_cross_entropy.py` | Fused CE loss and `logits.grad` match `F.cross_entropy` (fp16 `atol=1e-2`, fp32 `atol=1e-5`), including the full Qwen vocab and ignored tokens. |
| `tests/test_end_to_end.py` | Sandbox blocks sockets/urllib/subprocess; timeouts and broken code score 0, fast vectorized code scores > 1.5; the Triton-patched model matches stock Hugging Face Qwen2; a full GRPO step with the adapter-disabled KL reference; the training loop; `SPECIALIST_CLAUDE.md` generation. |

---

## Notes and limits

* **Sandbox strength.** The lab's guards run inside the Python process that executes the candidate. They
  stop network access and process spawning through every normal route and log any attempt as a violation
  (reward 0), but they are not an OS-level security boundary. For truly untrusted code, run the whole
  thing inside a container or VM with networking disabled (e.g. `docker run --network none ...`).
* **bf16 on T4.** The T4 has no native bf16, so the model runs in fp16 (with loss scaling) there.
* **In-place cross-entropy.** `fused_cross_entropy` overwrites its input logits with gradients when
  gradients are needed (the same trick Liger/Unsloth use). That is safe for LM-head outputs; don't reuse
  the logits tensor afterwards.
* **Out of memory?** Lower `--max-new-tokens` first, then `--group-size`.
