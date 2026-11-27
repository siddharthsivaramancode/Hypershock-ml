"""Self-training GRPO engine: rollouts in the offline lab -> group-relative policy optimization.

One training step = one curriculum task:
  1. sample G completions from the current LoRA policy,
  2. extract code, execute each in OfflineLabSandbox, score with compute_reward,
  3. A_i = (r_i - mean r) / (std r + 1e-8)   (skip if std < 1e-6: no signal),
  4. per token t of completion i, with ratio = pi_theta / pi_old:
        obj = min(ratio * A_i, clip(ratio, 1-eps, 1+eps) * A_i) - beta * KL_t
     KL_t uses the unbiased, always-non-negative k3 estimator
        KL_t = exp(ref - logp) - (ref - logp) - 1
     where ref = log pi_ref, pi_ref = the frozen base model obtained by
     disabling the LoRA adapters (no second copy of the weights in memory).
     L_i = -mean_t(obj),  L = mean_i(L_i), accumulated over grad_accum_steps tasks.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence

import torch

from hypershock.curriculum import EVAL_TASKS, TRAIN_TASKS, Task
from hypershock.lab import OfflineLabSandbox
from hypershock.model import compute_token_logprobs

SYSTEM_PROMPT = (
    "You are an expert in high-performance Python and NumPy. You rewrite slow code into fast, "
    "vectorized, exactly-equivalent code and you handle every edge case."
)


@dataclass
class GRPOConfig:
    steps: int = 30
    group_size: int = 4
    temperature: float = 0.85
    top_p: float = 0.95
    max_new_tokens: int = 512
    eval_max_new_tokens: Optional[int] = None   # defaults to max_new_tokens
    learning_rate: float = 2e-5
    beta: float = 0.04
    clip_eps: float = 0.2
    grad_accum_steps: int = 4
    max_grad_norm: float = 1.0
    logprob_chunk_size: int = 1024
    output_dir: str = "outputs"
    seed: int = 0


def extract_code(text: str, entry_point: str) -> Optional[str]:
    """Pull the Python solution out of a completion (prefers the block defining entry_point)."""
    blocks = re.findall(r"```(?:python|py|Python)?[ \t]*\r?\n(.*?)```", text, re.S)
    if not blocks:
        # Unterminated block: the model ran out of tokens mid-fence.
        m = re.search(r"```(?:python|py|Python)?[ \t]*\r?\n(.*)", text, re.S)
        if m:
            blocks = [m.group(1)]
    for block in blocks:
        if f"def {entry_point}" in block:
            return block
    if blocks:
        return blocks[0]
    if f"def {entry_point}" in text:
        return text
    return None


class HypershockGRPOTrainer:
    def __init__(
        self,
        model,
        tokenizer,
        sandbox: Optional[OfflineLabSandbox] = None,
        train_tasks: Optional[Sequence[Task]] = None,
        eval_tasks: Optional[Sequence[Task]] = None,
        config: Optional[GRPOConfig] = None,
        log_fn: Callable[[str], None] = print,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.sandbox = sandbox or OfflineLabSandbox()
        self.train_tasks = list(train_tasks if train_tasks is not None else TRAIN_TASKS)
        self.eval_tasks = list(eval_tasks if eval_tasks is not None else EVAL_TASKS)
        self.cfg = config or GRPOConfig()
        self.log = log_fn
        self.device = next(model.parameters()).device

        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("model has no trainable parameters (did you apply LoRA?)")
        self.optimizer = torch.optim.AdamW(self.params, lr=self.cfg.learning_rate)
        base_fp16 = any(p.dtype == torch.float16 for p in model.parameters())
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda" and base_fp16)
        self._pending_groups = 0

        self.eos_ids = self._eos_token_ids()
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos_ids[0]

        os.makedirs(self.cfg.output_dir, exist_ok=True)
        self.metrics_path = os.path.join(self.cfg.output_dir, "training_metrics.json")
        self.trajectories_path = os.path.join(self.cfg.output_dir, "trajectories.jsonl")
        self.adapter_dir = os.path.join(self.cfg.output_dir, "specialist_lora")
        open(self.trajectories_path, "w").close()
        self.metrics: Dict = {
            "config": asdict(self.cfg),
            "model": _model_name(model),
            "device": str(self.device),
            "baseline_eval": None,
            "steps": [],
            "final_eval": None,
            "summary": None,
        }

    # ------------------------------------------------------------------ utils
    def _eos_token_ids(self) -> List[int]:
        ids = []
        gen_eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if isinstance(gen_eos, int):
            ids.append(gen_eos)
        elif gen_eos:
            ids.extend(gen_eos)
        if self.tokenizer.eos_token_id is not None:
            ids.append(self.tokenizer.eos_token_id)
        ids = sorted(set(ids))
        if not ids:
            raise ValueError("tokenizer/model define no EOS token")
        return ids

    def _peak_vram_mb(self) -> Optional[float]:
        if self.device.type != "cuda":
            return None
        return torch.cuda.max_memory_allocated(self.device) / 2**20

    def _save_metrics(self):
        tmp = self.metrics_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2)
        os.replace(tmp, self.metrics_path)

    def _record(self, rec: dict):
        with open(self.trajectories_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def build_prompt(self, task: Task) -> torch.Tensor:
        if getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task.prompt()}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = f"{SYSTEM_PROMPT}\n\n### Task\n{task.prompt()}\n\n### Solution\n"
        return self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

    # ------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, num: int, sample: bool, max_new_tokens: int):
        """Returns sequences (num, P+T), completion mask (num, T), decoded texts, #new tokens, seconds."""
        self.model.eval()
        kwargs = dict(
            max_new_tokens=max_new_tokens,
            num_return_sequences=num,
            pad_token_id=self.pad_id,
            eos_token_id=self.eos_ids,
            use_cache=True,
        )
        if sample:
            kwargs.update(do_sample=True, temperature=self.cfg.temperature, top_p=self.cfg.top_p, top_k=0)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        t0 = time.perf_counter()
        seqs = self.model.generate(
            input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids), **kwargs
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - t0

        P = prompt_ids.shape[1]
        comp = seqs[:, P:]
        is_eos = torch.isin(comp, torch.tensor(self.eos_ids, device=comp.device))
        # Keep tokens up to and including the first EOS; everything after is padding.
        after_eos = (is_eos.long().cumsum(dim=1) - is_eos.long()) > 0
        comp_mask = ~after_eos
        texts = [
            self.tokenizer.decode(comp[i][comp_mask[i]], skip_special_tokens=True) for i in range(comp.shape[0])
        ]
        return seqs, comp_mask, texts, int(comp_mask.sum().item()), seconds

    # ------------------------------------------------------------- evaluation
    def evaluate(self, tasks: Sequence[Task], phase: str) -> dict:
        max_new = self.cfg.eval_max_new_tokens or self.cfg.max_new_tokens
        per_task = []
        for task in tasks:
            prompt = self.build_prompt(task)
            _, _, texts, n_tok, secs = self.generate(prompt, 1, sample=False, max_new_tokens=max_new)
            code = extract_code(texts[0], task.entry_point)
            ev = self.sandbox.evaluate(task, code)
            res = ev["result"]
            row = {
                "task": task.name, "reward": ev["reward"], "passed": res.passed, "speedup": ev["speedup"],
                "median_ms": res.median_ms, "baseline_ms": ev["baseline_ms"], "error": res.error,
            }
            per_task.append(row)
            self._record({"phase": phase, "step": None, "split": task.split, "completion": texts[0],
                          "code": code, "advantage": None, **row,
                          "security_violation": res.security_violation, "timed_out": res.timed_out})
            self.log(f"  [{phase}] {task.name:<22} reward={ev['reward']:.2f} "
                     f"{'PASS' if res.passed else 'fail'}"
                     + (f" speedup={ev['speedup']:.1f}x" if ev["speedup"] else "")
                     + ("" if res.passed else f"  ({(res.error or '')[:60]})"))
        speedups = [r["speedup"] for r in per_task if r["speedup"]]
        summary = {
            "phase": phase,
            "pass_rate": sum(r["passed"] for r in per_task) / max(1, len(per_task)),
            "mean_reward": sum(r["reward"] for r in per_task) / max(1, len(per_task)),
            # Geometric mean is the right average for ratios.
            "avg_speedup": math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else None,
            "tasks": per_task,
        }
        return summary

    # ------------------------------------------------------------------- GRPO
    @staticmethod
    def group_advantages(rewards: Sequence[float]) -> Optional[torch.Tensor]:
        r = torch.tensor(rewards, dtype=torch.float32)
        std = r.std() if len(rewards) > 1 else torch.tensor(0.0)
        if std < 1e-6:
            return None
        return (r - r.mean()) / (std + 1e-8)

    def optimize_group(
        self,
        sequences: torch.Tensor,
        completion_mask: torch.Tensor,
        prompt_len: int,
        rewards: Sequence[float],
    ) -> Optional[dict]:
        """Accumulate GRPO gradients for one group. Returns stats, or None if skipped (no variance)."""
        advantages = self.group_advantages(rewards)
        if advantages is None:
            return None
        G = sequences.shape[0]
        attn = torch.cat(
            [torch.ones(G, prompt_len, dtype=torch.long, device=sequences.device), completion_mask.long()], dim=1
        )
        mask = completion_mask.float()
        chunk = self.cfg.logprob_chunk_size

        self.model.eval()
        with torch.no_grad():
            old_logp = compute_token_logprobs(self.model, sequences, attn, start=prompt_len, chunk_size=chunk)
            with self.model.disable_adapter():
                ref_logp = compute_token_logprobs(self.model, sequences, attn, start=prompt_len, chunk_size=chunk)

        self.model.train()
        eps, beta = self.cfg.clip_eps, self.cfg.beta
        tot_loss = tot_kl = tot_clip = 0.0
        n_tokens = int(mask.sum().item())
        # One sequence at a time: activation memory scales with 1 sequence, not G.
        for i in range(G):
            m = mask[i : i + 1]
            logp = compute_token_logprobs(
                self.model, sequences[i : i + 1], attn[i : i + 1], start=prompt_len, chunk_size=chunk
            )
            ratio = torch.exp(logp - old_logp[i : i + 1])
            a = advantages[i].to(logp.device)
            surr = torch.minimum(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a)
            log_ratio_ref = ref_logp[i : i + 1] - logp
            kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
            per_token = surr - beta * kl
            denom = m.sum().clamp(min=1.0)
            loss_i = -(per_token * m).sum() / denom
            loss = loss_i / (G * self.cfg.grad_accum_steps)
            self.scaler.scale(loss).backward()

            tot_loss += loss_i.item() / G
            tot_kl += ((kl * m).sum() / denom).item() / G
            tot_clip += (((ratio - 1).abs() > eps).float() * m).sum().item()
        self._pending_groups += 1
        return {
            "loss": tot_loss,
            "kl": tot_kl,
            "clip_frac": tot_clip / max(1, n_tokens),
            "advantages": advantages.tolist(),
            "train_tokens": n_tokens,
        }

    def optimizer_step(self) -> Optional[float]:
        if self._pending_groups == 0:
            return None
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self._pending_groups = 0
        return float(grad_norm)

    def rollout(self, task: Task, step: int) -> dict:
        prompt = self.build_prompt(task)
        seqs, comp_mask, texts, n_tok, secs = self.generate(
            prompt, self.cfg.group_size, sample=True, max_new_tokens=self.cfg.max_new_tokens
        )
        evals = []
        for text in texts:
            code = extract_code(text, task.entry_point)
            evals.append((text, code, self.sandbox.evaluate(task, code)))
        return {
            "prompt_len": prompt.shape[1], "sequences": seqs, "completion_mask": comp_mask,
            "evals": evals, "gen_tokens": n_tok, "gen_seconds": secs,
        }

    # ------------------------------------------------------------------ train
    def train(self) -> dict:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        self.log(f"Baseline evaluation on {len(self.eval_tasks)} held-out tasks")
        self.metrics["baseline_eval"] = self.evaluate(self.eval_tasks, "baseline_eval")
        self._save_metrics()
        b = self.metrics["baseline_eval"]
        self.log(f"  baseline pass_rate={b['pass_rate']:.2f} mean_reward={b['mean_reward']:.3f} "
                 f"avg_speedup={_fmt_speedup(b['avg_speedup'])}")

        self.optimizer.zero_grad(set_to_none=True)
        t_start = time.perf_counter()
        for step in range(1, cfg.steps + 1):
            task = self.train_tasks[(step - 1) % len(self.train_tasks)]
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.perf_counter()
            ro = self.rollout(task, step)
            rewards = [ev["reward"] for _, _, ev in ro["evals"]]
            t_train = time.perf_counter()
            stats = self.optimize_group(ro["sequences"], ro["completion_mask"], ro["prompt_len"], rewards)
            grad_norm = None
            if self._pending_groups >= cfg.grad_accum_steps or (step == cfg.steps and self._pending_groups):
                grad_norm = self.optimizer_step()
            train_secs = time.perf_counter() - t_train

            advs = stats["advantages"] if stats else [0.0] * len(rewards)
            for (text, code, ev), adv in zip(ro["evals"], advs):
                res = ev["result"]
                self._record({"phase": "train", "step": step, "task": task.name, "split": task.split,
                              "completion": text, "code": code, "reward": ev["reward"], "advantage": adv,
                              "passed": res.passed, "speedup": ev["speedup"], "median_ms": res.median_ms,
                              "baseline_ms": ev["baseline_ms"], "error": res.error,
                              "security_violation": res.security_violation, "timed_out": res.timed_out})

            speedups = [ev["speedup"] for _, _, ev in ro["evals"] if ev["speedup"]]
            row = {
                "step": step,
                "task": task.name,
                "rewards": rewards,
                "mean_reward": sum(rewards) / len(rewards),
                "pass_rate": sum(ev["result"].passed for _, _, ev in ro["evals"]) / len(rewards),
                "best_speedup": max(speedups) if speedups else None,
                "skipped": stats is None,
                "loss": stats["loss"] if stats else None,
                "kl": stats["kl"] if stats else None,
                "clip_frac": stats["clip_frac"] if stats else None,
                "grad_norm": grad_norm,
                "optimizer_step": grad_norm is not None,
                "peak_vram_mb": self._peak_vram_mb(),
                "gen_tokens_per_sec": ro["gen_tokens"] / max(ro["gen_seconds"], 1e-9),
                "train_tokens_per_sec": (stats["train_tokens"] / max(train_secs, 1e-9)) if stats else None,
                "step_seconds": time.perf_counter() - t0,
                "elapsed_seconds": time.perf_counter() - t_start,
            }
            self.metrics["steps"].append(row)
            self._save_metrics()
            self.log(_format_step(row, cfg.steps))

        self.log(f"Post-training evaluation on the same {len(self.eval_tasks)} held-out tasks")
        self.metrics["final_eval"] = self.evaluate(self.eval_tasks, "final_eval")
        f = self.metrics["final_eval"]
        self.metrics["summary"] = {
            "baseline_pass_rate": b["pass_rate"], "final_pass_rate": f["pass_rate"],
            "pass_rate_delta": f["pass_rate"] - b["pass_rate"],
            "baseline_mean_reward": b["mean_reward"], "final_mean_reward": f["mean_reward"],
            "mean_reward_delta": f["mean_reward"] - b["mean_reward"],
            "baseline_avg_speedup": b["avg_speedup"], "final_avg_speedup": f["avg_speedup"],
            "optimizer_steps": sum(1 for s in self.metrics["steps"] if s["optimizer_step"]),
            "skipped_groups": sum(1 for s in self.metrics["steps"] if s["skipped"]),
            "peak_vram_mb": max((s["peak_vram_mb"] or 0.0) for s in self.metrics["steps"]) if self.metrics["steps"] else None,
        }
        self._save_metrics()
        self.model.save_pretrained(self.adapter_dir)
        self.tokenizer.save_pretrained(self.adapter_dir)
        self.log(f"  final pass_rate={f['pass_rate']:.2f} (baseline {b['pass_rate']:.2f}), "
                 f"mean_reward={f['mean_reward']:.3f} (baseline {b['mean_reward']:.3f}), "
                 f"avg_speedup={_fmt_speedup(f['avg_speedup'])}")
        self.log(f"Saved adapter to {self.adapter_dir} and metrics to {self.metrics_path}")
        return self.metrics


def _model_name(model) -> str:
    cfg = getattr(model, "config", None)  # PeftModel forwards .config to the base model
    name = getattr(cfg, "_name_or_path", None)
    return name or f"{type(model).__name__}(untitled)"


def _fmt_speedup(s: Optional[float]) -> str:
    return f"{s:.1f}x" if s else "n/a"


def _format_step(row: dict, total: int) -> str:
    width = 20
    done = int(width * row["step"] / total)
    bar = "#" * done + "-" * (width - done)
    parts = [
        f"[{bar}] step {row['step']}/{total} {row['task']:<20}",
        "rewards=[" + ", ".join(f"{r:.2f}" for r in row["rewards"]) + "]",
        f"pass={row['pass_rate']:.2f}",
        f"best={_fmt_speedup(row['best_speedup'])}",
    ]
    if row["skipped"]:
        parts.append("skip(no variance)")
    else:
        parts.append(f"loss={row['loss']:+.4f} kl={row['kl']:.4f}")
    if row["peak_vram_mb"] is not None:
        parts.append(f"vram={row['peak_vram_mb']:.0f}MB")
    parts.append(f"gen={row['gen_tokens_per_sec']:.0f}tok/s")
    return " ".join(parts)
