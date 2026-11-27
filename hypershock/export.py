"""Distill offline lab trajectories into a SPECIALIST_CLAUDE.md knowledge pack.

Everything written is derived from the recorded data: which code idioms appear
in verified (sandbox-passing, timed) solutions vs. failing ones, the measured
speedups, the before/after held-out evaluation, and categorized failure modes.
Nothing is asserted that the lab did not observe.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from datetime import date
from typing import Dict, List, Optional

# (name, regex, rule text when the idiom is associated with success)
PATTERNS = [
    ("broadcasting", r"\[\s*:\s*,\s*None\s*\]|\[\s*None\s*(,|\])|np\.newaxis",
     "Replace nested index loops with broadcasting (`a[:, None] - b[None, :]`)."),
    ("matmul", r"[\w\)\]]\s*@\s*[\w\(]|np\.dot\(|np\.matmul\(|np\.einsum\(",
     "Express pairwise dot products as one BLAS call (`X @ Y.T`, `np.einsum`)."),
    ("prefix_sums", r"\.cumsum\(|np\.cumsum\(",
     "Turn window sums/means into O(n) prefix-sum differences (`c[k:] - c[:-k]`)."),
    ("sliding_window_view", r"sliding_window_view|as_strided",
     "Use `np.lib.stride_tricks.sliding_window_view` for window/convolution reductions (zero-copy)."),
    ("scatter_add", r"np\.add\.at\(|np\.bincount\(|\.reduceat\(",
     "Use `np.bincount(ids, weights=..., minlength=n)` / `np.add.at` for group-by sums and sparse rows."),
    ("ufunc_accumulate", r"\.accumulate\(",
     "Use ufunc accumulators (`np.maximum.accumulate`) for prefix scans."),
    ("heap", r"heapq\.",
     "Use `heapq` priority queues instead of linear min-scans in graph searches."),
    ("binary_search", r"\bbisect\b|searchsorted",
     "Use binary search (`bisect`, `np.searchsorted`) to turn O(n^2) DP into O(n log n)."),
    ("hash_counting", r"Counter\(|defaultdict\(|\.get\(",
     "Replace pair loops with hash-map counting (`collections.Counter`, dict lookups)."),
    ("adjacency_lists", r"adj\w*\s*=|\[\[\]\s*for\s|\bdeque\(",
     "Build adjacency lists (and use `collections.deque` for BFS) instead of rescanning edge lists."),
    ("masking", r"np\.where\(|np\.flatnonzero\(|np\.nonzero\(|\[[^\]]*[<>]=?[^\]]*\]",
     "Filter with boolean masks / `np.where` rather than Python conditionals in loops."),
    ("run_boundaries", r"np\.diff\(",
     "Find run/segment boundaries with `np.diff` + `np.flatnonzero`."),
    ("numerical_guards", r"np\.maximum\(|np\.clip\(|\.max\(\s*axis\s*=\s*1\s*,\s*keepdims",
     "Guard numerically fragile rewrites: clamp before `sqrt`, subtract the row max before `exp`."),
    ("python_loops", r"^\s*for\s+\w+(\s*,\s*\w+)*\s+in\s+",
     None),  # tracked for anti-pattern analysis only
]

FAILURE_RULES = {
    "no_code_block": "Always answer with exactly one fenced ```python block containing the full function.",
    "syntax_error": "Emit complete, syntactically valid code; don't truncate mid-block (keep solutions short).",
    "missing_entry_point": "Define the function with the exact requested name and signature.",
    "timeout": "Never leave O(n^2) pure-Python loops on the hot path; the lab kills runs after 3 seconds.",
    "security_violation": "Use only the stdlib + numpy; no network, files, subprocesses or ctypes.",
    "shape_mismatch": "Handle degenerate inputs explicitly (empty arrays, k > n, zero rows) so output shapes "
                      "match exactly, e.g. return `np.zeros(0)` / shape `(n, 0)` rather than a scalar or `[]`.",
    "wrong_values": "Match the reference semantics exactly (ties, inclusive bounds, NaN handling, dtype).",
    "runtime_error": "Test edge cases mentally before answering: empty inputs, single elements, isolated nodes.",
}


def _load_jsonl(path: str) -> List[dict]:
    rows = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def classify_failure(t: dict) -> str:
    err = t.get("error") or ""
    if t.get("security_violation"):
        return "security_violation"
    if t.get("timed_out"):
        return "timeout"
    if t.get("code") is None:
        return "no_code_block"
    if err.startswith("SyntaxError") or err.startswith("IndentationError"):
        return "syntax_error"
    if "does not define a function" in err:
        return "missing_entry_point"
    if "shape mismatch" in err or "expected a" in err or "not array-like" in err:
        return "shape_mismatch"
    if "failed:" in err:
        return "wrong_values"
    return "runtime_error"


def _error_type(err: Optional[str]) -> str:
    if not err:
        return "unknown"
    m = re.search(r"raised (\w+)", err) or re.match(r"(\w+(?:Error|Exception|Violation))", err)
    return m.group(1) if m else err.split(":")[0][:40]


def _has(pattern: str, code: Optional[str]) -> bool:
    return bool(code) and re.search(pattern, code, re.M) is not None


def _fmt_x(s: Optional[float]) -> str:
    return f"{s:.1f}x" if s else "-"


def _truncate_code(code: str, max_lines: int = 60) -> str:
    lines = code.strip("\n").splitlines()
    if len(lines) > max_lines:
        lines = lines[:max_lines] + ["# ... (truncated)"]
    return "\n".join(lines)


def analyze(trajectories: List[dict]) -> dict:
    executed = [t for t in trajectories if t.get("phase") in ("train", "baseline_eval", "final_eval")]
    verified = [t for t in executed if t.get("passed") and t.get("reward", 0) >= 1.0]
    failed = [t for t in executed if not t.get("passed")]

    # Best verified solution per task.
    best: Dict[str, dict] = {}
    for t in verified:
        cur = best.get(t["task"])
        if cur is None or (t["reward"], t.get("speedup") or 0) > (cur["reward"], cur.get("speedup") or 0):
            best[t["task"]] = t

    # Idiom statistics: frequency in verified vs failed code, and speedups when present.
    pattern_stats = []
    for name, rx, rule in PATTERNS:
        v_hits = [t for t in verified if _has(rx, t.get("code"))]
        f_hits = [t for t in failed if t.get("code") and _has(rx, t.get("code"))]
        speedups = [t["speedup"] for t in v_hits if t.get("speedup")]
        pattern_stats.append({
            "name": name, "rule": rule,
            "verified_hits": len(v_hits), "failed_hits": len(f_hits),
            "verified_rate": len(v_hits) / len(verified) if verified else 0.0,
            "failed_rate": len(f_hits) / max(1, sum(1 for t in failed if t.get("code"))),
            "median_speedup": statistics.median(speedups) if speedups else None,
            "tasks": sorted({t["task"] for t in v_hits}),
        })

    failure_counts = Counter(classify_failure(t) for t in failed)
    failure_examples: Dict[str, List[dict]] = defaultdict(list)
    for t in failed:
        cat = classify_failure(t)
        if len(failure_examples[cat]) < 3:
            failure_examples[cat].append(t)
    runtime_types = Counter(_error_type(t.get("error")) for t in failed if classify_failure(t) == "runtime_error")

    # Edge cases: individual hidden tests that broke otherwise-running candidates.
    edge_counts: Counter = Counter()
    edge_msgs: Dict[tuple, str] = {}
    edge_solved: Counter = Counter()
    for t in executed:
        for tr in t.get("test_results") or []:
            key = (t["task"], tr.get("input", "?"))
            if tr.get("ok"):
                edge_solved[key] += 1
            else:
                edge_counts[key] += 1
                edge_msgs.setdefault(key, tr.get("error") or "failed")
    edge_cases = [
        {"task": task, "input": inp, "failures": n, "passes": edge_solved[(task, inp)], "error": edge_msgs[(task, inp)]}
        for (task, inp), n in edge_counts.most_common(12)
    ]

    return {
        "n_total": len(executed), "n_verified": len(verified), "n_failed": len(failed),
        "best": best, "pattern_stats": pattern_stats,
        "failure_counts": failure_counts, "failure_examples": failure_examples,
        "runtime_types": runtime_types, "edge_cases": edge_cases,
    }


def export_claude_specialist_pack(
    metrics_path: str,
    trajectories_path: str,
    output_path: str = "outputs/SPECIALIST_CLAUDE.md",
) -> str:
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    trajectories = _load_jsonl(trajectories_path)
    a = analyze(trajectories)

    base = metrics.get("baseline_eval") or {}
    final = metrics.get("final_eval") or {}
    summary = metrics.get("summary") or {}
    steps = metrics.get("steps") or []
    model = metrics.get("model") or "unknown model"

    L: List[str] = []
    w = L.append
    w("# Specialist Knowledge Pack: High-Performance Python & NumPy Optimization")
    w("")
    w(f"> Distilled by **Hypershock** on {date.today().isoformat()} from {a['n_total']} sandbox-executed "
      f"solutions ({a['n_verified']} verified correct, {a['n_failed']} rejected) produced by `{model}` "
      f"while self-training offline with GRPO. Every rule below is backed by lab measurements.")
    w("")
    w("## How to use this file")
    w("")
    w("Paste this file into a **Claude Project's knowledge** or append it to a repository's **`CLAUDE.md`**. "
      "When asked to optimize Python/NumPy code, follow the operating rules, reuse the verified patterns, "
      "and avoid the recorded failure modes. Correctness first: a solution that fails any edge case scores zero.")
    w("")

    # ---- Results ---------------------------------------------------------
    w("## Verified results: held-out tasks before vs. after offline training")
    w("")
    if base and final:
        w("| metric | before | after |")
        w("|---|---|---|")
        w(f"| pass rate | {base.get('pass_rate', 0):.0%} | {final.get('pass_rate', 0):.0%} |")
        w(f"| mean reward (0-3) | {base.get('mean_reward', 0):.3f} | {final.get('mean_reward', 0):.3f} |")
        w(f"| avg speedup of passing solutions (geo-mean) | {_fmt_x(base.get('avg_speedup'))} | "
          f"{_fmt_x(final.get('avg_speedup'))} |")
        w("")
        per_base = {r["task"]: r for r in base.get("tasks", [])}
        w("| held-out task | before | after |")
        w("|---|---|---|")
        for r in final.get("tasks", []):
            b = per_base.get(r["task"], {})
            fmt = lambda x: (f"PASS {_fmt_x(x.get('speedup'))}" if x.get("passed") else "fail") if x else "-"
            w(f"| `{r['task']}` | {fmt(b)} | {fmt(r)} |")
        w("")
    else:
        w("_No before/after evaluation was recorded in the metrics file._")
        w("")
    curve = metrics.get("evals") or []
    if len(curve) > 2:
        w("Held-out pass rate during training: " + " -> ".join(
            f"step {e['step']}: {e['pass_rate']:.0%}" for e in curve))
        w("")
    if steps:
        w(f"Training: {len(steps)} GRPO steps, {summary.get('optimizer_steps', '?')} optimizer updates, "
          f"{summary.get('skipped_groups', '?')} zero-variance groups skipped"
          + (f", peak VRAM {summary['peak_vram_mb']:.0f} MB." if summary.get("peak_vram_mb") else "."))
        w("")

    # ---- Operating rules -------------------------------------------------
    w("## Operating rules (derived from verified data)")
    w("")
    rules = []
    useful = [p for p in a["pattern_stats"] if p["rule"] and p["verified_hits"] > 0]
    useful.sort(key=lambda p: (p["verified_rate"] - p["failed_rate"], p["median_speedup"] or 0), reverse=True)
    for p in useful:
        rules.append(
            f"{p['rule']} _(in {p['verified_hits']}/{a['n_verified']} verified solutions"
            + (f", median speedup {p['median_speedup']:.1f}x" if p["median_speedup"] else "")
            + f"; tasks: {', '.join(p['tasks'][:6])})_"
        )
    for cat, n in a["failure_counts"].most_common():
        rules.append(f"{FAILURE_RULES[cat]} _(violated by {n}/{a['n_failed']} rejected solutions)_")
    loops = next(p for p in a["pattern_stats"] if p["name"] == "python_loops")
    if a["n_verified"] and loops["failed_rate"] > loops["verified_rate"]:
        rules.append(
            f"Prefer whole-array operations over Python `for` loops _(loops appear in {loops['failed_rate']:.0%} "
            f"of rejected vs {loops['verified_rate']:.0%} of verified solutions)_"
        )
    if rules:
        for i, r in enumerate(rules, 1):
            w(f"{i}. {r}")
    else:
        w("_The lab has not yet recorded enough trajectories to derive rules._")
    w("")

    # ---- Verified patterns ----------------------------------------------
    w("## Verified solution patterns (best per task)")
    w("")
    if not a["best"]:
        w("_No solution passed every hidden test yet; train for more steps._")
        w("")
    for task, t in sorted(a["best"].items(), key=lambda kv: -(kv[1].get("speedup") or 0)):
        idioms = [p["name"] for p in a["pattern_stats"] if p["rule"] and _has(
            next(rx for n, rx, _ in PATTERNS if n == p["name"]), t.get("code"))]
        timing = ""
        if t.get("median_ms") and t.get("baseline_ms"):
            timing = f", {t['baseline_ms']:.2f} ms -> {t['median_ms']:.3f} ms"
        w(f"### `{task}` - reward {t['reward']:.2f}, speedup {_fmt_x(t.get('speedup'))}{timing}")
        if idioms:
            w(f"Idioms: {', '.join(idioms)}")
        w("")
        w("```python")
        w(_truncate_code(t["code"]))
        w("```")
        w("")

    # ---- Edge cases ---------------------------------------------------------
    w("## Edge-case rules discovered offline")
    w("")
    if a["edge_cases"]:
        w("These hidden tests broke candidate solutions most often. Check each one explicitly before answering.")
        w("")
        w("| task | input that broke it | times failed | times passed | what went wrong |")
        w("|---|---|---|---|---|")
        for e in a["edge_cases"]:
            msg = e["error"].replace("|", "\\|").replace("\n", " ")[:80]
            w(f"| `{e['task']}` | `{e['input']}` | {e['failures']} | {e['passes']} | {msg} |")
        w("")
    else:
        w("_No candidate got far enough to fail an individual hidden test yet._")
        w("")

    # ---- Failure modes ----------------------------------------------------
    w("## Anti-patterns and failure modes (reward 0.0)")
    w("")
    if a["failure_counts"]:
        w("| failure mode | count | example |")
        w("|---|---|---|")
        for cat, n in a["failure_counts"].most_common():
            ex = a["failure_examples"][cat][0]
            msg = (ex.get("error") or "").replace("|", "\\|").replace("\n", " ")[:90]
            w(f"| {cat.replace('_', ' ')} | {n} | `{ex['task']}`: {msg} |")
        w("")
        if a["runtime_types"]:
            w("Runtime exceptions seen: " + ", ".join(f"`{k}` x{v}" for k, v in a["runtime_types"].most_common(8)))
            w("")
        for cat in ("shape_mismatch", "wrong_values", "runtime_error"):
            exs = [e for e in a["failure_examples"].get(cat, []) if e.get("code")]
            if exs:
                ex = exs[0]
                w(f"Example rejected solution ({cat.replace('_', ' ')}, `{ex['task']}`: {ex.get('error')}):")
                w("")
                w("```python")
                w(_truncate_code(ex["code"], 25))
                w("```")
                w("")
    else:
        w("_No failures recorded._")
        w("")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L).rstrip() + "\n")
    return output_path


INFERENCE_SCRIPT = "run_specialist_inference.py"
PACK_FILES = ("SPECIALIST_CLAUDE.md", "training_metrics.json", INFERENCE_SCRIPT)


def build_hypershock_pack(output_dir: str = "outputs", zip_name: str = "hypershock_pack.zip") -> str:
    """Bundle specialist_lora/, SPECIALIST_CLAUDE.md, training_metrics.json and the standalone
    run_specialist_inference.py into <output_dir>/hypershock_pack.zip. Returns the zip path."""
    from hypershock.specialist_script import INFERENCE_SCRIPT_SOURCE

    with open(os.path.join(output_dir, INFERENCE_SCRIPT), "w", encoding="utf-8") as f:
        f.write(INFERENCE_SCRIPT_SOURCE)
    adapter_dir = os.path.join(output_dir, "specialist_lora")
    missing = [p for p in PACK_FILES + ("specialist_lora",) if not os.path.exists(os.path.join(output_dir, p))]
    if missing:
        raise FileNotFoundError(f"cannot build pack, missing in {output_dir}: {missing}")

    zip_path = os.path.join(output_dir, zip_name)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in PACK_FILES:
            zf.write(os.path.join(output_dir, name), arcname=name)
        for root, _, files in os.walk(adapter_dir):
            for fname in files:
                full = os.path.join(root, fname)
                zf.write(full, arcname=os.path.relpath(full, output_dir))
    return zip_path
