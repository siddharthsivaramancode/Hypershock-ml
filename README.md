# Hypershock

**Offline AI specialization and fast fine-tuning with custom Triton kernels, LoRA and GRPO.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/siddharthsivaramancode/Hypershock-ml/blob/main/notebooks/Hypershock_Colab.ipynb)

Hypershock takes an open-weights coding model (`Qwen/Qwen2.5-Coder-1.5B-Instruct`), speeds it up with
hand-written Triton GPU kernels, and lets it **teach itself** a narrow skill (High-Performance Python &
NumPy optimization) inside a locked-down, no-internet "lab". The model writes code, the lab runs it,
checks it against hidden tests, times it, and turns the result into a reward. GRPO uses those rewards to
update small LoRA adapters. At the end, what the model discovered is distilled into a
`SPECIALIST_CLAUDE.md` file you can paste into Claude Projects or a repo's `CLAUDE.md`, and everything is
bundled into `hypershock_pack.zip`.

You can drive it from the command line or from a FastAPI web dashboard with live streaming telemetry. Everything is designed to fit on a single
**16 GB NVIDIA T4** (e.g. free Google Colab); the first live T4 run peaked at 3.55 GB VRAM.

---

## How it works

```
                 ┌──────────────────────────────────────────────────────────┐
                 │  Qwen2.5-Coder-1.5B (fp16, frozen)                       │
                 │   + Triton RMSNorm (patched into every Qwen2RMSNorm)     │
                 │   + LoRA adapters r=16 on q/k/v/o/gate/up/down (trained) │
                 └───────────────┬──────────────────────────────────────────┘
       1. prompt: slow reference │  G=4 sampled completions (temp 0.85, top-p 0.95)
          code + "make it fast"  ▼
                 ┌──────────────────────────────────────────────────────────┐
                 │  OfflineLabSandbox  (fresh subprocess, no network,       │
                 │  no subprocesses, no file writes, 3 s timeout)           │
                 │   • hidden edge-case tests vs. the reference             │
                 │   • 5 warm-up + 20 timed runs                            │
                 └───────────────┬──────────────────────────────────────────┘
       2. reward per completion  │  0 = fail · up to 0.30 partial · 1 = correct · up to +2 speedup
                                 ▼
                 ┌──────────────────────────────────────────────────────────┐
                 │  GRPO:  A_i = (r_i - mean r) / (std r + 1e-8)            │
                 │  loss = -[min(ratio·A, clip(ratio)·A) - 0.01·KL]         │
                 │  3 PPO-style updates per batch, lr 1e-4 warmup + cosine  │
                 │  KL reference = same model with LoRA disabled            │
                 │  (zero extra VRAM, no second model copy)                 │
                 └───────────────┬──────────────────────────────────────────┘
       3. 3 epochs x 15 tasks    ▼
          held-out eval (before / after each epoch / final)
          -> outputs/SPECIALIST_CLAUDE.md + outputs/hypershock_pack.zip
```

### The pieces

| File | What it does |
|---|---|
| `hypershock/kernels/rmsnorm.py` | Fused RMSNorm forward + backward in Triton. One GPU program per row; the whole row is reduced on-chip in fp32 and written once, instead of ~10 separate PyTorch kernels each round-tripping through VRAM. |
| `hypershock/kernels/cross_entropy.py` | Fused cross-entropy. Streams each row of the 151,936-word vocabulary through an *online log-sum-exp* (running max + running sum) and writes the gradient **into the logits buffer itself**, so the >1.2 GB fp32 probability matrix PyTorch would allocate never exists. |
| `hypershock/model.py` | Loads Qwen in fp16 with gradient checkpointing, swaps every `Qwen2RMSNorm` onto the Triton kernel, adds LoRA, provides `compute_token_logprobs` (LM head + fused CE in checkpointed chunks so VRAM never spikes), and reloads saved adapters. |
| `hypershock/lab.py` | `OfflineLabSandbox` and `compute_reward`. Runs candidate code in an isolated `python -I` subprocess with network, process-spawning, `ctypes` and file writes disabled; expected outputs and timers are captured *before* candidate code runs so it can't fake a pass. |
| `hypershock/curriculum.py` | 20 tasks (15 train / 5 held-out) in two domains: NumPy vectorization (pairwise distances, sliding windows, convolutions, histograms, softmax, ...) and data structures & graphs (CSR sparse matrices, Dijkstra, BFS, LIS, run-length encoding, ...). Each has a slow reference, strict edge-case tests and a benchmark input. |
| `hypershock/trainer.py` | `HypershockGRPOTrainer`: baseline eval -> rollouts -> rewards -> batches of 4 task groups -> 3 clipped updates per batch (AdamW, lr 1e-4 with linear warmup then cosine decay to 1e-5, KL beta 0.01, grad-norm clip 1.0, fp16 loss scaling) -> held-out eval each epoch -> final eval -> saves the LoRA adapter. Logs every candidate, per-test result and runtime to `rollout_traces.json`. |
| `hypershock/export.py` | `export_claude_specialist_pack` mines the trajectories for idioms that show up in passing vs. failing code, measured speedups and failure modes, and writes `SPECIALIST_CLAUDE.md` (only what the lab measured). `build_hypershock_pack` zips it with the adapter, metrics and a runnable `run_specialist_inference.py`. |
| `train_specialist.py` | Command-line entry point. |
| `app.py` + `hypershock/web/index.html` | FastAPI backend with Server-Sent Events and a single-page dark dashboard (Tailwind, Chart.js, no build step): Mission control, Specialist arena, Claude bridge. |

### The reward

```
reward = 0.0                                   syntax error, crash, timeout, security violation, or 0 tests pass
reward = 0.30 x passed_tests / total_tests     some, but not all, hidden tests pass   (partial credit)
reward = 1.0 + min(2.0, log2(baseline_ms / candidate_ms))     all hidden tests pass
```

Partial credit tops out at 0.30, so code that is "almost right" (e.g. misses only the empty-input edge case)
still gives GRPO a learning signal, but always scores below code that is fully correct but slow (1.0).
`baseline_ms` is measured by running the slow reference **on your machine** (median of 20 runs), so the
speedup compares like with like. A 4x-faster correct solution scores 3.0 (the cap).

### Why 3 updates per batch

On the first update for a batch, the policy that generated the samples and the policy being trained are
identical, so `ratio = 1` and the clip does nothing. Doing 3 updates on the same batch lets the policy
actually move, while the clip (`eps = 0.2`) stops any single batch from pushing it too far. That's the main
source of extra sample efficiency.

---

## Setup

### Quickest: the ready-made Colab notebook (no NVIDIA GPU needed on your computer)

Click the **Open in Colab** badge above (or open `notebooks/Hypershock_Colab.ipynb` in Colab), set
**Runtime > Change runtime type > T4 GPU**, and run the cells top to bottom. The notebook checks the GPU, installs
Hypershock, lets you train with the web dashboard or a single command, shows the before/after results, and
downloads `hypershock_pack.zip` (or saves everything to Google Drive). You then run the specialist on your own
computer with `run_specialist_inference.py` from the pack; that works on CPU, just more slowly.

### Option A: Google Colab / Linux with an NVIDIA GPU, by hand

1. In Colab: **Runtime -> Change runtime type -> T4 GPU**.
2. Install:

   ```bash
   git clone https://github.com/siddharthsivaramancode/Hypershock-ml.git
   cd Hypershock-ml
   pip install -e ".[dev]"     # torch, triton, transformers, peft, accelerate, numpy, fastapi, uvicorn, pytest
   ```

3. Check everything works on the GPU:

   ```bash
   pytest -v                                    # kernels, sandbox, GRPO pipeline, UI
   python benchmarks/bench_rmsnorm.py           # Triton vs PyTorch: latency + VRAM
   python benchmarks/calibrate_curriculum.py    # times every task's reference
   ```

4. Train, either from the command line:

   ```bash
   python train_specialist.py        # 3 epochs x 15 tasks = 45 steps, G=4
   ```

   or from the web dashboard, either in a Colab notebook cell (uses Colab's own port proxy, no account needed):

   ```python
   import app; app.launch(share=True)
   ```

   or from a terminal with a public ngrok tunnel (`pip install -e ".[share]"`, then set `NGROK_AUTHTOKEN`
   from your free ngrok account):

   ```bash
   python app.py --share
   ```

   The first run downloads the model (~3 GB) from Hugging Face. After that you can cut the network
   completely:

   ```bash
   HF_HUB_OFFLINE=1 python train_specialist.py --local-files-only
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
* `python train_specialist.py --tiny --steps 2 --max-new-tokens 16`, or the **Tiny test model** option in
  the dashboard, runs the whole pipeline on a tiny random 2-layer Qwen2 in about a minute. A random model can't
  write working code, so every reward is 0; this only checks the plumbing.
* Training the real 1.5B model on CPU is not practical.

---

## The web dashboard (`app.py`)

```bash
python app.py                    # open http://127.0.0.1:7860
python app.py --port 7861        # if 7860 is taken
python app.py --share            # public ngrok URL (needs pyngrok + NGROK_AUTHTOKEN)
```

A FastAPI server streams training telemetry to a single-page dashboard over Server-Sent Events. The top bar
shows live status: sandbox isolation, whether the Triton kernels are running on the GPU (or falling back on
CPU), GPU memory in use, and whether the lab is idle, training or experimenting.

| View | What you can do |
|---|---|
| **Mission control** | Pick the base model (Qwen2.5-Coder-1.5B, Qwen2.5-1.5B, Qwen2.5-Coder-3B, or a tiny CPU test model), the domain (NumPy & tensor vectorization, graph & dynamic programming, or the full curriculum), steps (15 / 30 / 45), rollouts per task (4 / 6) and LoRA rank (8 / 16 / 32). **Initialize Offline Lab** streams a reward-and-speedup chart, a before/after held-out scoreboard, the lab log, and a live rollout inspector that shows every candidate from the current step: one square per hidden test, its measured speedup and its code. **Stop after this step** ends the run early and still evaluates and saves. |
| **Specialist arena** | Pick a held-out problem or paste your own slow function (plus a `make_tests()` / `make_bench()` input generator). The base model (LoRA off) and the specialist both answer; each answer runs in the sandbox and is shown side by side with test results, median runtime and speedup. Lines unique to each answer are highlighted. |
| **Claude bridge** | Reads `SPECIALIST_CLAUDE.md` in a formatted view, with **Copy for Claude Projects** and **Download hypershock_pack.zip**. |

The page loads Tailwind, Chart.js, marked and DOMPurify from public CDNs, so the browser viewing it needs
internet access; the training lab and sandbox themselves do not. Only one model is kept in GPU memory; the
arena uses the model just trained, or reloads `outputs/specialist_lora` after a restart. Set
`HYPERSHOCK_OUTPUT_DIR` to use a different folder.

API (also browsable at `/api/docs`): `GET /api/status`, `GET /api/tasks`, `POST /api/train`,
`GET /api/train/stream` (SSE), `POST /api/train/stop`, `POST /api/arena`, `GET /api/export`,
`GET /api/export/download`.

## Training options

```
python train_specialist.py [options]

  --epochs N           passes over the training tasks (default 3 -> 45 steps for all 15 tasks)
  --steps N            override the total number of steps (one task per step)
  --group-size G       completions sampled per task (default 4)
  --domain D           all | numpy | algorithms (default all)
  --model-name NAME    Hugging Face model id (default Qwen/Qwen2.5-Coder-1.5B-Instruct)
  --lora-r R           LoRA rank (default 16; alpha = 2R)
  --output-dir DIR     where results go (default outputs/)
  --max-new-tokens N   max tokens per completion (default 512; lower it if you run out of memory)
  --lr LR              peak AdamW learning rate: 10% linear warmup, then cosine decay to 10% (default 1e-4)
  --beta B             KL penalty (default 0.01)
  --ppo-epochs K       optimizer updates per batch of rollouts (default 3)
  --grad-accum K       task groups per batch (default 4)
  --eval-every N       held-out eval every N steps (default: once per epoch; 0 = only before/after)
  --no-pack            skip SPECIALIST_CLAUDE.md and the zip
  --seed S
  --local-files-only   never contact the Hugging Face hub
  --tiny               tiny random model for a smoke test
```

When training finishes, the CLI prints the whole `SPECIALIST_CLAUDE.md` to the terminal.

### Reading the training log

On the first of the 3 updates the loss is always about 0. That's expected: advantages within a group
average to zero, and on that first update the new and old policies are identical; the gradient is still the
ordinary policy gradient. Better signs that learning is happening: `kl` rising above 0, `clip` above 0 on
later updates, nonzero `grad_norm`, and the held-out pass rate checked after each epoch. A high
`skipped_groups` count means many tasks got identical rewards for all G samples and taught nothing; partial
credit and a larger G both reduce that.

### What you get in `outputs/`

| File | Contents |
|---|---|
| `training_metrics.json` | Config, held-out evals (baseline, each epoch, final), every step (rewards, pass rate, best speedup, loss, KL, clip fraction, grad norm, LR, peak VRAM, tokens/sec), every optimizer update, before/after summary. Updated live. |
| `trajectories.jsonl` | Every completion the model wrote, the extracted code, its reward, per-test results, speedup and error. |
| `rollout_traces.json` | Step-by-step traces: all G candidates per step with their code, individual hidden-test results (input shape and failure), runtimes in ms (median / min / peak), speedup, reward and advantage. |
| `specialist_lora/` | The trained LoRA adapter (load with `peft.PeftModel.from_pretrained`). |
| `SPECIALIST_CLAUDE.md` | The knowledge pack: before/after results, operating rules, edge-case rules (the hidden tests that broke candidates most often), best verified solutions, failure modes. Paste into a Claude Project or a `CLAUDE.md`. |
| `run_specialist_inference.py` | Standalone inference script: `python run_specialist_inference.py [--file slow.py] [--compare] [--task NAME]`. |
| `hypershock_pack.zip` | `specialist_lora/` + `SPECIALIST_CLAUDE.md` + `training_metrics.json` + `run_specialist_inference.py`. |

---

## Tests

```bash
pytest -v
```

| Test file | Checks |
|---|---|
| `tests/test_rmsnorm.py` | Triton RMSNorm output and input/weight gradients match PyTorch (hidden 1024/2048/4096 + a non-power-of-2 size; fp32/fp16, plus bf16 on Ampere+). |
| `tests/test_cross_entropy.py` | Fused CE loss and `logits.grad` match `F.cross_entropy` (fp16 `atol=1e-2`, fp32 `atol=1e-5`), including the full Qwen vocab and ignored tokens. |
| `tests/test_end_to_end.py` | Sandbox blocks sockets/urllib/subprocess; timeouts and crashes score 0, partially correct code gets partial credit and per-test results, fast vectorized code scores > 1.5; the Triton-patched model matches stock Hugging Face Qwen2; 3 PPO updates with the adapter-disabled KL reference and warmup + cosine LR; the training loop and rollout traces; `SPECIALIST_CLAUDE.md` and zip generation. |
| `tests/test_web_api.py` | `/api/status`, `/api/tasks` and `/api/export`; partial-credit reward shaping; request validation and busy handling; a full training run streamed over SSE (including `Last-Event-ID` resume); the arena on held-out and custom code; the zip download. |

---

## Notes and limits

* **Sandbox strength.** The lab's guards run inside the Python process that executes the candidate. They
  stop network access and process spawning through every normal route and log any attempt as a violation
  (reward 0), but they are not an OS-level security boundary. For truly untrusted code, run the whole
  thing inside a container or VM with networking disabled (e.g. `docker run --network none ...`).
* **Public links.** `--share` creates a public URL. Anyone with it can start training and run code in your
  sandbox, so don't post it. The Colab proxy URL from `app.launch(share=True)` only works for your signed-in
  Colab session.
* **bf16 on T4.** The T4 has no native bf16, so the model runs in fp16 (with loss scaling) there.
* **In-place cross-entropy.** `fused_cross_entropy` overwrites its input logits with gradients when
  gradients are needed (the same trick Liger/Unsloth use). That is safe for LM-head outputs; don't reuse
  the logits tensor afterwards.
* **3B model.** `Qwen2.5-Coder-3B-Instruct` is offered in the dashboard; it should fit a T4 in fp16 with LoRA and
  checkpointing, but lower `--max-new-tokens` / G if you hit out-of-memory.
* **Out of memory?** Lower `--max-new-tokens` first, then `--group-size`.
