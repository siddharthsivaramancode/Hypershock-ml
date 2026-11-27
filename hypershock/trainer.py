"""Self-training GRPO engine: rollouts in the offline lab -> group-relative policy optimization.

One rollout step = one curriculum task (the curriculum is cycled for `epochs` passes):
  1. sample G completions from the current LoRA policy,
  2. extract code, execute each in OfflineLabSandbox, score with compute_reward,
  3. A_i = (r_i - mean r) / (std r + 1e-8)   (group skipped if std < 1e-6: no signal),
  4. snapshot log pi_old (current policy) and log pi_ref (LoRA disabled) once,
  5. after `grad_accum_steps` groups are buffered, run `num_ppo_epochs` optimizer
     updates over the buffer. Per token t of completion i, ratio = pi_theta / pi_old:
        obj = min(ratio * A_i, clip(ratio, 1-eps, 1+eps) * A_i) - beta * KL_t
        KL_t = exp(ref - logp) - (ref - logp) - 1        (k3 estimator, >= 0)
        L_i = -mean_t(obj),   L = mean over the buffered sequences.
     On the first inner update ratio == 1 (the clip is inactive and the loss *value*
     averages to ~0 because advantages are zero-mean, while the gradient is the plain
     policy gradient). Later inner updates move pi_theta away from pi_old, so the
     clip actually bounds each batch's total policy change: that is what makes
     reusing a batch 3x safe and is where the extra sample efficiency comes from.
LR: linear warmup over the first `warmup_ratio` of updates, then cosine decay from
`learning_rate` to `min_lr_ratio * learning_rate`.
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
    steps: Optional[int] = None        # rollout steps; None -> epochs * len(train_tasks)
    epochs: int = 3                    # passes over the training curriculum
    group_size: int = 4
    temperature: float = 0.85
    top_p: float = 0.95
    max_new_tokens: int = 512
    eval_max_new_tokens: Optional[int] = None   # defaults to max_new_tokens
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.1          # fraction of optimizer updates spent warming up linearly
    min_lr_ratio: float = 0.1          # cosine floor
    beta: float = 0.01
    clip_eps: float = 0.2
    num_ppo_epochs: int = 3            # optimizer updates per buffered batch of groups
    grad_accum_steps: int = 4          # groups per batch
    max_grad_norm: float = 1.0
    logprob_chunk_size: int = 1024
    eval_every: int = 0                # extra held-out evals every N steps (0 = only before/after)
    output_dir: str = "outputs"
    seed: int = 0


def format_prompt(tokenizer, task: Task) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task.prompt()}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"{SYSTEM_PROMPT}\n\n### Task\n{task.prompt()}\n\n### Solution\n"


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


def cosine_lr_lambda(total_updates: int, min_ratio: float, warmup_updates: int = 0) -> Callable[[int], float]:
    """LR multiplier: linear warmup 1/(w)..1 over `warmup_updates`, then cosine 1 -> min_ratio."""
    total = max(1, total_updates)
    warm = max(0, min(warmup_updates, total - 1))

    def fn(update: int) -> float:
        if update < warm:
            return (update + 1) / (warm + 1)
        progress = min(1.0, (update - warm) / max(1, total - warm))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return fn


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
        callback: Optional[Callable[[dict], None]] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.sandbox = sandbox or OfflineLabSandbox()
        self.train_tasks = list(train_tasks if train_tasks is not None else TRAIN_TASKS)
        self.eval_tasks = list(eval_tasks if eval_tasks is not None else EVAL_TASKS)
        if not self.train_tasks:
            raise ValueError("no training tasks")
        self.cfg = config or GRPOConfig()
        self.total_steps = self.cfg.steps or self.cfg.epochs * len(self.train_tasks)
        self.log = log_fn
        self.callback = callback or (lambda event: None)
        self.device = next(model.parameters()).device

        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("model has no trainable parameters (did you apply LoRA?)")
        self.optimizer = torch.optim.AdamW(self.params, lr=self.cfg.learning_rate)
        # Upper bound on optimizer updates (skipped groups only make the real count smaller).
        n_batches = math.ceil(self.total_steps / self.cfg.grad_accum_steps)
        total_updates = n_batches * self.cfg.num_ppo_epochs
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            cosine_lr_lambda(total_updates, self.cfg.min_lr_ratio, round(self.cfg.warmup_ratio * total_updates)),
        )
        self._stop = False
        base_fp16 = any(p.dtype == torch.float16 for p in model.parameters())
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda" and base_fp16)

        self.eos_ids = self._eos_token_ids()
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos_ids[0]

        os.makedirs(self.cfg.output_dir, exist_ok=True)
        self.metrics_path = os.path.join(self.cfg.output_dir, "training_metrics.json")
        self.trajectories_path = os.path.join(self.cfg.output_dir, "trajectories.jsonl")
        self.adapter_dir = os.path.join(self.cfg.output_dir, "specialist_lora")
        self.traces_path = os.path.join(self.cfg.output_dir, "rollout_traces.json")
        self.traces: Dict = {"steps": []}
        open(self.trajectories_path, "w").close()
        self.metrics: Dict = {
            "config": asdict(self.cfg),
            "total_steps": self.total_steps,
            "model": _model_name(model),
            "device": str(self.device),
            "train_tasks": [t.name for t in self.train_tasks],
            "eval_tasks": [t.name for t in self.eval_tasks],
            "baseline_eval": None,
            "evals": [],          # held-out curve: [{step, pass_rate, mean_reward, avg_speedup}]
            "steps": [],
            "updates": [],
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

    def request_stop(self):
        """Finish the current step, then skip to the final evaluation and save."""
        self._stop = True

    def _save_traces(self):
        tmp = self.traces_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.traces, f, indent=1)
        os.replace(tmp, self.traces_path)

    def _record(self, rec: dict):
        with open(self.trajectories_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def build_prompt(self, task: Task) -> torch.Tensor:
        return self.tokenizer(format_prompt(self.tokenizer, task), return_tensors="pt").input_ids.to(self.device)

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
        seqs = self.model.generate(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids), **kwargs)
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
    def evaluate(self, tasks: Sequence[Task], phase: str, step: int = 0) -> dict:
        max_new = self.cfg.eval_max_new_tokens or self.cfg.max_new_tokens
        per_task = []
        for task in tasks:
            prompt = self.build_prompt(task)
            _, _, texts, _, _ = self.generate(prompt, 1, sample=False, max_new_tokens=max_new)
            code = extract_code(texts[0], task.entry_point)
            ev = self.sandbox.evaluate(task, code)
            res = ev["result"]
            row = {
                "task": task.name, "reward": ev["reward"], "passed": res.passed, "speedup": ev["speedup"],
                "tests_passed": res.tests_passed, "tests_total": res.tests_total,
                "median_ms": res.median_ms, "baseline_ms": ev["baseline_ms"], "error": res.error,
                "test_results": res.test_results,
            }
            per_task.append(row)
            self._record({"phase": phase, "step": step, "split": task.split, "completion": texts[0],
                          "code": code, "advantage": None, **row,
                          "security_violation": res.security_violation, "timed_out": res.timed_out})
            self.log(f"  [{phase}] {task.name:<22} reward={ev['reward']:.2f} "
                     f"{'PASS' if res.passed else 'fail'} tests={res.tests_passed}/{res.tests_total}"
                     + (f" speedup={ev['speedup']:.1f}x" if ev["speedup"] else "")
                     + ("" if res.passed else f"  ({(res.error or '')[:60]})"))
        speedups = [r["speedup"] for r in per_task if r["speedup"]]
        summary = {
            "phase": phase,
            "step": step,
            "pass_rate": sum(r["passed"] for r in per_task) / max(1, len(per_task)),
            "mean_reward": sum(r["reward"] for r in per_task) / max(1, len(per_task)),
            # Geometric mean is the right average for ratios.
            "avg_speedup": math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else None,
            "tasks": per_task,
        }
        self.metrics["evals"].append({k: summary[k] for k in ("phase", "step", "pass_rate", "mean_reward",
                                                              "avg_speedup")})
        self.callback({"type": "eval", "summary": summary})
        return summary

    # ------------------------------------------------------------------- GRPO
    @staticmethod
    def group_advantages(rewards: Sequence[float]) -> Optional[torch.Tensor]:
        r = torch.tensor(rewards, dtype=torch.float32)
        std = r.std() if len(rewards) > 1 else torch.tensor(0.0)
        if std < 1e-6:
            return None
        return (r - r.mean()) / (std + 1e-8)

    def prepare_group(
        self,
        sequences: torch.Tensor,
        completion_mask: torch.Tensor,
        prompt_len: int,
        rewards: Sequence[float],
    ) -> Optional[dict]:
        """Advantages + frozen log pi_old / log pi_ref snapshots for one group (None if no variance)."""
        advantages = self.group_advantages(rewards)
        if advantages is None:
            return None
        G = sequences.shape[0]
        attn = torch.cat(
            [torch.ones(G, prompt_len, dtype=torch.long, device=sequences.device), completion_mask.long()], dim=1
        )
        chunk = self.cfg.logprob_chunk_size
        self.model.eval()
        with torch.no_grad():
            old_logp = compute_token_logprobs(self.model, sequences, attn, start=prompt_len, chunk_size=chunk)
            with self.model.disable_adapter():
                ref_logp = compute_token_logprobs(self.model, sequences, attn, start=prompt_len, chunk_size=chunk)
        return {
            "sequences": sequences, "attn": attn, "mask": completion_mask.float(), "prompt_len": prompt_len,
            "advantages": advantages, "old_logp": old_logp, "ref_logp": ref_logp,
        }

    def _group_backward(self, g: dict, n_sequences_in_batch: int) -> dict:
        """Backward the clipped GRPO loss for one group, one sequence at a time."""
        self.model.train()
        eps, beta = self.cfg.clip_eps, self.cfg.beta
        G = g["sequences"].shape[0]
        loss_sum = kl_sum = clipped = 0.0
        for i in range(G):
            m = g["mask"][i : i + 1]
            logp = compute_token_logprobs(
                self.model, g["sequences"][i : i + 1], g["attn"][i : i + 1],
                start=g["prompt_len"], chunk_size=self.cfg.logprob_chunk_size,
            )
            ratio = torch.exp(logp - g["old_logp"][i : i + 1])
            a = g["advantages"][i].to(logp.device)
            surr = torch.minimum(ratio * a, torch.clamp(ratio, 1 - eps, 1 + eps) * a)
            log_ratio_ref = g["ref_logp"][i : i + 1] - logp
            kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
            denom = m.sum().clamp(min=1.0)
            loss_i = -((surr - beta * kl) * m).sum() / denom
            self.scaler.scale(loss_i / n_sequences_in_batch).backward()

            loss_sum += loss_i.item()
            kl_sum += ((kl * m).sum() / denom).item()
            clipped += (((ratio - 1).abs() > eps).float() * m).sum().item()
        return {"loss_sum": loss_sum, "kl_sum": kl_sum, "clipped": clipped,
                "tokens": float(g["mask"].sum().item()), "sequences": G}

    def optimizer_step(self) -> float:
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.max_grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        return float(grad_norm)

    def ppo_update(self, groups: List[dict]) -> dict:
        """num_ppo_epochs optimizer updates over a batch of prepared groups."""
        n_seq = sum(g["sequences"].shape[0] for g in groups)
        epochs = []
        t0 = time.perf_counter()
        for _ in range(self.cfg.num_ppo_epochs):
            lr = self.optimizer.param_groups[0]["lr"]
            agg = {"loss_sum": 0.0, "kl_sum": 0.0, "clipped": 0.0, "tokens": 0.0, "sequences": 0}
            for g in groups:
                s = self._group_backward(g, n_seq)
                for k in agg:
                    agg[k] += s[k]
            grad_norm = self.optimizer_step()
            epochs.append({
                "loss": agg["loss_sum"] / agg["sequences"],
                "kl": agg["kl_sum"] / agg["sequences"],
                "clip_frac": agg["clipped"] / max(1.0, agg["tokens"]),
                "grad_norm": grad_norm,
                "lr": lr,
            })
        tokens = sum(float(g["mask"].sum().item()) for g in groups) * self.cfg.num_ppo_epochs
        return {
            "groups": len(groups),
            "epochs": epochs,
            "loss": epochs[-1]["loss"],
            "kl": epochs[-1]["kl"],
            "clip_frac": epochs[-1]["clip_frac"],
            "grad_norm": epochs[-1]["grad_norm"],
            "lr": epochs[-1]["lr"],
            "train_tokens_per_sec": tokens / max(time.perf_counter() - t0, 1e-9),
        }

    def rollout(self, task: Task) -> dict:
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
        T = self.total_steps
        torch.manual_seed(cfg.seed)
        self.log(f"Baseline evaluation on {len(self.eval_tasks)} held-out tasks")
        b = self.evaluate(self.eval_tasks, "baseline_eval", step=0)
        self.metrics["baseline_eval"] = b
        self._save_metrics()
        self.log(f"  baseline pass_rate={b['pass_rate']:.2f} mean_reward={b['mean_reward']:.3f} "
                 f"avg_speedup={_fmt_speedup(b['avg_speedup'])}")
        self.log(f"Training: {T} steps = {T / len(self.train_tasks):.1f} epochs over {len(self.train_tasks)} tasks, "
                 f"G={cfg.group_size}, {cfg.num_ppo_epochs} PPO epochs per {cfg.grad_accum_steps}-group batch, "
                 f"lr={cfg.learning_rate:g} (cosine), beta={cfg.beta}")

        self.optimizer.zero_grad(set_to_none=True)
        buffer: List[dict] = []
        t_start = time.perf_counter()
        for step in range(1, T + 1):
            task = self.train_tasks[(step - 1) % len(self.train_tasks)]
            epoch = (step - 1) // len(self.train_tasks) + 1
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.perf_counter()
            ro = self.rollout(task)
            rewards = [ev["reward"] for _, _, ev in ro["evals"]]
            group = self.prepare_group(ro["sequences"], ro["completion_mask"], ro["prompt_len"], rewards)
            if group is not None:
                buffer.append(group)

            update = None
            if len(buffer) >= cfg.grad_accum_steps or (step == T and buffer):
                update = self.ppo_update(buffer)
                buffer = []
                self.metrics["updates"].append({"step": step, **update})

            advs = group["advantages"].tolist() if group is not None else [0.0] * len(rewards)
            completions = []
            for (text, code, ev), adv in zip(ro["evals"], advs):
                res = ev["result"]
                rec = {"phase": "train", "step": step, "epoch": epoch, "task": task.name, "split": task.split,
                       "completion": text, "code": code, "reward": ev["reward"], "advantage": adv,
                       "passed": res.passed, "speedup": ev["speedup"], "tests_passed": res.tests_passed,
                       "tests_total": res.tests_total, "test_results": res.test_results,
                       "median_ms": res.median_ms, "min_ms": res.min_ms, "peak_ms": res.peak_ms,
                       "baseline_ms": ev["baseline_ms"], "error": res.error,
                       "security_violation": res.security_violation, "timed_out": res.timed_out}
                self._record(rec)
                completions.append(rec)
            self.traces["steps"].append({
                "step": step, "epoch": epoch, "task": task.name,
                "candidates": [{"index": i, **{k: v for k, v in c.items() if k not in ("phase", "split", "step", "epoch", "task")}}
                               for i, c in enumerate(completions)],
            })
            self._save_traces()

            speedups = [ev["speedup"] for _, _, ev in ro["evals"] if ev["speedup"]]
            row = {
                "step": step,
                "epoch": epoch,
                "task": task.name,
                "rewards": rewards,
                "mean_reward": sum(rewards) / len(rewards),
                "pass_rate": sum(ev["result"].passed for _, _, ev in ro["evals"]) / len(rewards),
                "best_speedup": max(speedups) if speedups else None,
                "skipped": group is None,
                "optimizer_step": update is not None,
                "loss": update["loss"] if update else None,
                "kl": update["kl"] if update else None,
                "clip_frac": update["clip_frac"] if update else None,
                "grad_norm": update["grad_norm"] if update else None,
                "lr": self.optimizer.param_groups[0]["lr"],
                "peak_vram_mb": self._peak_vram_mb(),
                "gen_tokens_per_sec": ro["gen_tokens"] / max(ro["gen_seconds"], 1e-9),
                "train_tokens_per_sec": update["train_tokens_per_sec"] if update else None,
                "step_seconds": time.perf_counter() - t0,
                "elapsed_seconds": time.perf_counter() - t_start,
            }
            self.metrics["steps"].append(row)
            self._save_metrics()
            self.log(_format_step(row, T, update))
            self.callback({"type": "step", "row": row, "completions": completions, "update": update})

            if self._stop:
                self.log(f"Stop requested: ending training after step {step}")
                break
            if cfg.eval_every and step % cfg.eval_every == 0 and step != T:
                self.log(f"Held-out evaluation after step {step}")
                mid = self.evaluate(self.eval_tasks, "mid_eval", step=step)
                self.log(f"  pass_rate={mid['pass_rate']:.2f} mean_reward={mid['mean_reward']:.3f}")
                self._save_metrics()

        if buffer:
            self.metrics["updates"].append({"step": len(self.metrics["steps"]), **self.ppo_update(buffer)})
        self.log(f"Post-training evaluation on the same {len(self.eval_tasks)} held-out tasks")
        f = self.evaluate(self.eval_tasks, "final_eval", step=len(self.metrics["steps"]))
        self.metrics["final_eval"] = f
        steps = self.metrics["steps"]
        self.metrics["summary"] = {
            "baseline_pass_rate": b["pass_rate"], "final_pass_rate": f["pass_rate"],
            "pass_rate_delta": f["pass_rate"] - b["pass_rate"],
            "baseline_mean_reward": b["mean_reward"], "final_mean_reward": f["mean_reward"],
            "mean_reward_delta": f["mean_reward"] - b["mean_reward"],
            "baseline_avg_speedup": b["avg_speedup"], "final_avg_speedup": f["avg_speedup"],
            "optimizer_steps": sum(len(u["epochs"]) for u in self.metrics["updates"]),
            "ppo_batches": len(self.metrics["updates"]),
            "skipped_groups": sum(1 for s in steps if s["skipped"]),
            "steps_completed": len(steps),
            "stopped_early": len(steps) < T,
            "best_train_speedup": max((s["best_speedup"] or 0.0) for s in steps) or None,
            "peak_vram_mb": max((s["peak_vram_mb"] or 0.0) for s in steps) or None,
        }
        self._save_metrics()
        self.model.save_pretrained(self.adapter_dir)
        self.tokenizer.save_pretrained(self.adapter_dir)
        self.log(f"  final pass_rate={f['pass_rate']:.2f} (baseline {b['pass_rate']:.2f}), "
                 f"mean_reward={f['mean_reward']:.3f} (baseline {b['mean_reward']:.3f}), "
                 f"avg_speedup={_fmt_speedup(f['avg_speedup'])}")
        self.log(f"Saved adapter to {self.adapter_dir} and metrics to {self.metrics_path}")
        self.callback({"type": "done", "metrics": self.metrics})
        return self.metrics


def _model_name(model) -> str:
    cfg = getattr(model, "config", None)  # PeftModel forwards .config to the base model
    name = getattr(cfg, "_name_or_path", None)
    return name or f"{type(model).__name__}(untitled)"


def _fmt_speedup(s: Optional[float]) -> str:
    return f"{s:.1f}x" if s else "n/a"


def _format_step(row: dict, total: int, update: Optional[dict]) -> str:
    width = 20
    done = int(width * row["step"] / total)
    bar = "#" * done + "-" * (width - done)
    parts = [
        f"[{bar}] step {row['step']}/{total} (ep {row['epoch']}) {row['task']:<20}",
        "rewards=[" + ", ".join(f"{r:.2f}" for r in row["rewards"]) + "]",
        f"pass={row['pass_rate']:.2f}",
        f"best={_fmt_speedup(row['best_speedup'])}",
    ]
    if row["skipped"]:
        parts.append("skip(no variance)")
    if update:
        losses = "/".join(f"{e['loss']:+.3f}" for e in update["epochs"])
        parts.append(f"UPDATE x{len(update['epochs'])} loss={losses} kl={update['kl']:.4f} "
                     f"clip={update['clip_frac']:.2f} lr={update['lr']:.1e}")
    if row["peak_vram_mb"] is not None:
        parts.append(f"vram={row['peak_vram_mb']:.0f}MB")
    parts.append(f"gen={row['gen_tokens_per_sec']:.0f}tok/s")
    return " ".join(parts)
