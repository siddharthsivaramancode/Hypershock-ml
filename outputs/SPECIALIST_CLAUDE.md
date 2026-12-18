# Specialist Knowledge Pack: High-Performance Python & NumPy Optimization

> Distilled by **Hypershock** on 2026-11-27 from 190 sandbox-executed solutions (0 verified correct, 190 rejected) produced by `PeftModelForCausalLM(untitled)` while self-training offline with GRPO. Every rule below is backed by lab measurements.

## How to use this file

Paste this file into a **Claude Project's knowledge** or append it to a repository's **`CLAUDE.md`**. When asked to optimize Python/NumPy code, follow the operating rules, reuse the verified patterns, and avoid the recorded failure modes. Correctness first: a solution that fails any edge case scores zero.

## Verified results: held-out tasks before vs. after offline training

| metric | before | after |
|---|---|---|
| pass rate | 0% | 0% |
| mean reward (0-3) | 0.000 | 0.000 |
| avg speedup of passing solutions (geo-mean) | - | - |

| held-out task | before | after |
|---|---|---|
| `pairwise_l1` | fail | fail |
| `sliding_window_max` | fail | fail |
| `csr_matmat` | fail | fail |
| `conv1d_valid` | fail | fail |
| `bfs_hops` | fail | fail |

Held-out pass rate during training: step 0: 0% -> step 15: 0% -> step 30: 0% -> step 45: 0%

Training: 45 GRPO steps, 0 optimizer updates, 45 zero-variance groups skipped.

## Operating rules (derived from verified data)

1. Always answer with exactly one fenced ```python block containing the full function. _(violated by 190/190 rejected solutions)_

## Verified solution patterns (best per task)

_No solution passed every hidden test yet; train for more steps._

## Edge-case rules discovered offline

_No candidate got far enough to fail an individual hidden test yet._

## Anti-patterns and failure modes (reward 0.0)

| failure mode | count | example |
|---|---|---|
| no code block | 190 | `pairwise_l1`: no python code block found in completion |
