# Hypershock-ml
Offline self-improving AI specialization engine built with custom Triton kernels and LoRA.

Hypershock takes `Qwen/Qwen2.5-Coder-1.5B-Instruct`, patches in fused Triton kernels, adds LoRA,
and self-trains it with GRPO inside an air-gapped lab that executes, verifies and times the code
it writes on a 20-task NumPy optimization curriculum. What it learns is distilled into
`outputs/SPECIALIST_CLAUDE.md` for Claude Projects / `CLAUDE.md`.

| module | what it does |
|---|---|
| `hypershock/kernels/rmsnorm.py` | fused RMSNorm fwd/bwd (fp32 accumulation) |
| `hypershock/kernels/cross_entropy.py` | fused cross-entropy, online log-sum-exp, in-place gradients |
| `hypershock/model.py` | fp16 loader, Qwen2RMSNorm -> Triton patch, LoRA, chunked token log-probs |
| `hypershock/lab.py` | `OfflineLabSandbox` (no network/subprocess/file writes, 3 s timeout) + `compute_reward` |
| `hypershock/curriculum.py` | 15 train / 5 held-out tasks with slow references and edge-case tests |
| `hypershock/trainer.py` | `HypershockGRPOTrainer` (G rollouts, group advantages, clipped objective + KL to adapter-disabled base) |
| `hypershock/export.py` | `export_claude_specialist_pack` |

## Run

```bash
pip install -e ".[dev]"             # Windows: also `pip install triton-windows`
pytest -v                           # CPU: Triton kernels run under TRITON_INTERPRET=1 automatically
python benchmarks/bench_rmsnorm.py  # needs a CUDA GPU
python benchmarks/calibrate_curriculum.py

python train_specialist.py --steps 60 --group-size 4          # T4 / any 16 GB GPU
python train_specialist.py --tiny --steps 2 --max-new-tokens 16   # CPU pipeline smoke run
```

After the first model download, `HF_HUB_OFFLINE=1 python train_specialist.py --local-files-only`
runs with no network access at all.
