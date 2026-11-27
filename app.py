"""Hypershock Lab: Gradio UI for offline specialist training, a before/after sandbox arena,
and the Claude pack inspector.

  python app.py            # http://127.0.0.1:7860
  python app.py --share    # public link (auto-enabled on Google Colab)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import html
import inspect
import json
import os
import queue
import sys
import threading
import traceback
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import gradio as gr  # noqa: E402
import torch  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from hypershock.curriculum import DOMAINS, EVAL_TASKS, Task, get_task, tasks_for_domain  # noqa: E402
from hypershock.lab import OfflineLabSandbox  # noqa: E402

OUTPUT_DIR = os.environ.get("HYPERSHOCK_OUTPUT_DIR", "outputs")
TINY_MODEL = "tiny-random-qwen2 (CPU smoke test)"
BASE_MODELS = [
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-3B-Instruct",
    TINY_MODEL,
]
CUSTOM = "Custom: paste your own slow function"

# One model lives in memory at a time; the Arena reuses whatever Tab 1 trained.
STATE = {"model": None, "tokenizer": None, "key": None, "trained": False}
BUSY = threading.Lock()
LAB = OfflineLabSandbox()

# --------------------------------------------------------------------------- #
# Look & feel
# --------------------------------------------------------------------------- #
CSS = """
.gradio-container {max-width: 1400px !important; margin: auto;}
#hs-header h1 {font-size: 2.1rem; margin-bottom: 0; letter-spacing: -0.02em;}
#hs-header p {opacity: .75; margin-top: .25rem;}
.hs-badge {display:inline-block; padding:3px 10px; border-radius:999px; font-weight:600; font-size:.85rem;
           margin-right:6px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;}
.hs-pass {background:#0f3d2e; color:#4ade80; border:1px solid #166534;}
.hs-fail {background:#3d1414; color:#f87171; border:1px solid #7f1d1d;}
.hs-part {background:#3b2f0b; color:#facc15; border:1px solid #854d0e;}
.hs-info {background:#1e1b4b; color:#a5b4fc; border:1px solid #3730a3;}
"""
FORCE_DARK_JS = """() => { document.body.classList.add('dark'); }"""


def _theme():
    return gr.themes.Soft(primary_hue="violet", secondary_hue="cyan", neutral_hue="slate",
                          font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
                          font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"])


# --------------------------------------------------------------------------- #
# Model management
# --------------------------------------------------------------------------- #
def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _free_model():
    STATE.update(model=None, tokenizer=None, key=None, trained=False)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_fresh(model_name: str, lora_r: int):
    from hypershock.model import load_specialist_model, load_tiny_specialist_model

    _free_model()
    if model_name == TINY_MODEL:
        model, tok = load_tiny_specialist_model(device=_device(), lora_r=lora_r)
    else:
        dtype = torch.float16 if _device() == "cuda" else torch.float32
        model, tok = load_specialist_model(model_name, device=_device(), dtype=dtype,
                                           lora_r=lora_r, lora_alpha=2 * lora_r)
    STATE.update(model=model, tokenizer=tok, key=(model_name, lora_r), trained=False)
    return model, tok


def _arena_model():
    """Model for the arena: the one trained in this session, else the saved adapter on disk."""
    if STATE["model"] is not None:
        return STATE["model"], STATE["tokenizer"], STATE["trained"]
    adapter = os.path.join(OUTPUT_DIR, "specialist_lora")
    if os.path.exists(os.path.join(adapter, "adapter_config.json")):
        from hypershock.model import load_trained_specialist

        model, tok, name = load_trained_specialist(adapter, device=_device())
        STATE.update(model=model, tokenizer=tok, key=(name, None), trained=True)
        return model, tok, True
    return None, None, False


# --------------------------------------------------------------------------- #
# Tab 1: training
# --------------------------------------------------------------------------- #
def _chart(steps, evals) -> Figure:
    fig = Figure(figsize=(8, 3.6), dpi=110, facecolor="#0b0f19")
    ax = fig.add_subplot(111)
    ax.set_facecolor("#0b0f19")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.tick_params(colors="#94a3b8")
    ax.grid(color="#1e293b", linewidth=0.8)
    if steps:
        xs = [s["step"] for s in steps]
        ax.plot(xs, [s["mean_reward"] for s in steps], color="#a78bfa", marker="o", ms=3, lw=1.6,
                label="mean rollout reward")
        ax.plot(xs, [max(s["rewards"]) for s in steps], color="#22d3ee", lw=1, alpha=.6, ls="--",
                label="best rollout reward")
    ax.set_xlabel("GRPO step", color="#cbd5e1")
    ax.set_ylabel("reward (0-3)", color="#cbd5e1")
    ax.set_ylim(-0.05, 3.1)
    ax2 = ax.twinx()
    if evals:
        ax2.plot([e["step"] for e in evals], [100 * e["pass_rate"] for e in evals], color="#4ade80",
                 marker="s", ms=6, lw=2, label="held-out pass rate")
    ax2.set_ylim(-3, 103)
    ax2.set_ylabel("held-out pass rate (%)", color="#4ade80")
    ax2.tick_params(colors="#4ade80")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    if h1 or h2:
        leg = ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, facecolor="#0f172a",
                        edgecolor="#334155")
        for t in leg.get_texts():
            t.set_color("#e2e8f0")
    fig.tight_layout()
    return fig


def train_ui(model_name, domain_label, steps, group_size, lora_r, export_pack):
    if not BUSY.acquire(blocking=False):
        yield "Another job is running; wait for it to finish.", "", [], _chart([], []), "**Busy**"
        return
    try:
        yield from _train_stream(model_name, domain_label, int(steps), int(group_size), int(lora_r), export_pack)
    finally:
        BUSY.release()


def _train_stream(model_name, domain_label, steps, group_size, lora_r, export_pack):
    from hypershock.export import build_hypershock_pack, export_claude_specialist_pack
    from hypershock.trainer import GRPOConfig, HypershockGRPOTrainer

    train_tasks, eval_tasks = tasks_for_domain(DOMAINS[domain_label])
    events: "queue.Queue" = queue.Queue()
    result = {}

    def worker():
        try:
            events.put(("log", f"Loading {model_name} (LoRA r={lora_r}) on {_device()} ..."))
            model, tok = _load_fresh(model_name, lora_r)
            n = sum(1 for m in model.modules() if getattr(m, "_hypershock_triton", False))
            events.put(("log", f"Patched {n} Qwen2RMSNorm modules with the Triton kernel."))
            cfg = GRPOConfig(
                steps=steps, group_size=group_size, output_dir=OUTPUT_DIR,
                max_new_tokens=16 if model_name == TINY_MODEL else 512,
                eval_every=len(train_tasks),     # held-out point after every curriculum epoch
            )
            trainer = HypershockGRPOTrainer(
                model, tok, sandbox=LAB, train_tasks=train_tasks, eval_tasks=eval_tasks, config=cfg,
                log_fn=lambda s: events.put(("log", s)), callback=lambda ev: events.put(("event", ev)),
            )
            result["metrics"] = trainer.train()
            STATE["trained"] = True
            if export_pack:
                pack = export_claude_specialist_pack(trainer.metrics_path, trainer.trajectories_path,
                                                     os.path.join(OUTPUT_DIR, "SPECIALIST_CLAUDE.md"))
                result["zip"] = build_hypershock_pack(OUTPUT_DIR)
                events.put(("log", f"Wrote {pack} and {result['zip']}"))
        except Exception:
            result["error"] = traceback.format_exc()
            events.put(("log", result["error"]))
        finally:
            events.put(("done", None))

    threading.Thread(target=worker, daemon=True).start()

    logs, steps_seen, evals, table = [], [], [], []
    code, status = "", f"**Running** {steps} steps on {len(train_tasks)} train / {len(eval_tasks)} held-out tasks"
    chart = _chart([], [])
    while True:
        try:
            kind, payload = events.get(timeout=1.0)
        except queue.Empty:
            yield "\n".join(logs[-400:]), code, table, chart, status
            continue
        if kind == "log":
            logs.append(payload)
        elif kind == "event":
            if payload["type"] == "step":
                row = payload["row"]
                steps_seen.append(row)
                best = max(payload["completions"], key=lambda c: c["reward"])
                code = best["code"] or best["completion"]
                table.insert(0, [row["step"], row["task"], f"{best['reward']:.2f}",
                                 f"{best['tests_passed']}/{best['tests_total']}",
                                 f"{best['speedup']:.1f}x" if best["speedup"] else "-",
                                 "PASS" if best["passed"] else (best["error"] or "fail")[:60]])
                status = (f"**Step {row['step']}/{steps}** | epoch {row['epoch']} | `{row['task']}` | "
                          f"mean reward {row['mean_reward']:.2f}"
                          + (" | optimizer update" if row["optimizer_step"] else ""))
                chart = _chart(steps_seen, evals)
            elif payload["type"] == "eval":
                s = payload["summary"]
                evals.append(s)
                chart = _chart(steps_seen, evals)
        elif kind == "done":
            if "error" in result:
                status = "**Failed** - see log"
            else:
                sm = result["metrics"]["summary"]
                status = (f"**Done.** Held-out pass rate {sm['baseline_pass_rate']:.0%} -> {sm['final_pass_rate']:.0%}, "
                          f"mean reward {sm['baseline_mean_reward']:.2f} -> {sm['final_mean_reward']:.2f}"
                          + (f", peak VRAM {sm['peak_vram_mb']:.0f} MB" if sm.get("peak_vram_mb") else "")
                          + (". Pack ready in the Export tab." if "zip" in result else "."))
            yield "\n".join(logs[-400:]), code, table, chart, status
            return
        if events.empty():
            yield "\n".join(logs[-400:]), code, table, chart, status


# --------------------------------------------------------------------------- #
# Tab 2: arena
# --------------------------------------------------------------------------- #
CUSTOM_CODE = '''import numpy as np

def moving_average(a, k):
    n = len(a)
    if k > n:
        return np.zeros(0, dtype=np.float64)
    out = np.zeros(n - k + 1, dtype=np.float64)
    for i in range(n - k + 1):
        s = 0.0
        for j in range(i, i + k):
            s += a[j]
        out[i] = s / k
    return out
'''
CUSTOM_INPUTS = '''import numpy as np

def make_tests():          # hidden test inputs: list of argument tuples
    rng = np.random.default_rng(0)
    a = rng.standard_normal(40)
    return [(a, 1), (a, 5), (a, 40), (a, 41), (np.zeros(0), 3)]

def make_bench():          # one argument tuple used for timing
    return (np.random.default_rng(1).standard_normal(2000), 25)
'''


def custom_task(code: str, inputs: str) -> Task:
    tree = ast.parse(code)
    fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        raise ValueError("the pasted code must define a function")
    digest = hashlib.sha1((code + inputs).encode()).hexdigest()[:10]
    return Task(name=f"custom_{fns[0]}_{digest}", entry_point=fns[0], split="custom",
                description=f"Make `{fns[0]}` faster without changing its results.",
                reference=code, inputs=inputs, rtol=1e-7, atol=1e-7)


def _badges(ev) -> str:
    r = ev["result"]
    if r.passed:
        cls, label = "hs-pass", "PASS"
    elif r.tests_passed:
        cls, label = "hs-part", "PARTIAL"
    else:
        cls, label = "hs-fail", "FAIL"
    parts = [f"<span class='hs-badge {cls}'>{label}</span>",
             f"<span class='hs-badge hs-info'>tests {r.tests_passed}/{r.tests_total}</span>",
             f"<span class='hs-badge hs-info'>reward {ev['reward']:.2f}</span>"]
    if r.passed and r.median_ms is not None:
        parts.append(f"<span class='hs-badge hs-info'>{ev['baseline_ms']:.2f} ms &rarr; {r.median_ms:.3f} ms</span>")
        parts.append(f"<span class='hs-badge hs-pass'>{ev['speedup']:.1f}x faster</span>")
    if r.timed_out:
        parts.append("<span class='hs-badge hs-fail'>timeout</span>")
    if r.security_violation:
        parts.append("<span class='hs-badge hs-fail'>security violation</span>")
    if r.error and not r.passed:
        parts.append(f"<div style='margin-top:6px;opacity:.8;font-size:.85rem'>{html.escape(r.error)}</div>")
    return "<div>" + "".join(parts) + "</div>"


def arena_ui(problem, code, inputs, max_new_tokens):
    from hypershock.trainer import extract_code, format_prompt

    if not BUSY.acquire(blocking=False):
        msg = "<span class='hs-badge hs-fail'>busy: training is running</span>"
        return "", msg, "", msg, "Wait for training to finish."
    try:
        task = custom_task(code, inputs) if problem == CUSTOM else get_task(problem)
        model, tok, trained = _arena_model()
        if model is None:
            msg = "<span class='hs-badge hs-fail'>no model</span>"
            return "", msg, "", msg, "Train a specialist in Tab 1 first (or put an adapter in outputs/specialist_lora)."
        device = next(model.parameters()).device
        prompt = tok(format_prompt(tok, task), return_tensors="pt").input_ids.to(device)

        def gen() -> str:
            model.eval()
            with torch.no_grad():
                out = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                     max_new_tokens=int(max_new_tokens), do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     pad_token_id=tok.pad_token_id, use_cache=True)
            return tok.decode(out[0, prompt.shape[1]:], skip_special_tokens=True)

        with model.disable_adapter():
            base_text = gen()
        spec_text = gen()
        base_code = extract_code(base_text, task.entry_point)
        spec_code = extract_code(spec_text, task.entry_point)
        base_ev, spec_ev = LAB.evaluate(task, base_code), LAB.evaluate(task, spec_code)
        note = "" if trained else "  \n_No adapter has been trained yet, so both sides use the same weights._"
        verdict = (f"**`{task.name}`** | base reward **{base_ev['reward']:.2f}** vs specialist reward "
                   f"**{spec_ev['reward']:.2f}** (verified in the offline sandbox: hidden tests + 5 warm-up / "
                   f"20 timed runs){note}")
        return (base_code or base_text, _badges(base_ev), spec_code or spec_text, _badges(spec_ev), verdict)
    except Exception as err:
        msg = f"<span class='hs-badge hs-fail'>{html.escape(type(err).__name__)}</span>"
        return "", msg, "", msg, f"```\n{traceback.format_exc()}\n```"
    finally:
        BUSY.release()


def _problem_changed(problem):
    if problem == CUSTOM:
        return gr.update(value=CUSTOM_CODE, interactive=True), gr.update(value=CUSTOM_INPUTS, visible=True)
    t = get_task(problem)
    return gr.update(value=t.reference, interactive=False), gr.update(value=t.inputs, visible=False)


# --------------------------------------------------------------------------- #
# Tab 3: export
# --------------------------------------------------------------------------- #
def load_pack():
    md_path = os.path.join(OUTPUT_DIR, "SPECIALIST_CLAUDE.md")
    zip_path = os.path.join(OUTPUT_DIR, "hypershock_pack.zip")
    md = (open(md_path, encoding="utf-8").read() if os.path.exists(md_path)
          else "_No `SPECIALIST_CLAUDE.md` yet: train with **Export Claude Cloud Specialist Pack** checked._")
    info = "No pack built yet."
    metrics_path = os.path.join(OUTPUT_DIR, "training_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as f:
            s = json.load(f).get("summary") or {}
        if s:
            info = (f"Held-out pass rate **{s['baseline_pass_rate']:.0%} -> {s['final_pass_rate']:.0%}** | "
                    f"mean reward {s['baseline_mean_reward']:.2f} -> {s['final_mean_reward']:.2f} | "
                    f"{s.get('optimizer_steps', 0)} optimizer updates")
    return md, (zip_path if os.path.exists(zip_path) else None), info


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def build_demo() -> gr.Blocks:
    blocks_kwargs = {}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:  # Gradio 4/5
        blocks_kwargs = dict(theme=_theme(), css=CSS, js=FORCE_DARK_JS)
    with gr.Blocks(title="Hypershock Lab", **blocks_kwargs) as demo:
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU (CPU mode)"
        gr.Markdown(f"# Hypershock Lab\nOffline self-specialization: Triton kernels + LoRA + GRPO in an "
                    f"air-gapped sandbox. Device: **{gpu}**", elem_id="hs-header")

        with gr.Tab("1 · Configure & Train"):
            with gr.Row():
                with gr.Column(scale=1, min_width=320):
                    model_dd = gr.Dropdown(BASE_MODELS, value=BASE_MODELS[0] if torch.cuda.is_available()
                                           else TINY_MODEL, label="Base model (local)")
                    domain_dd = gr.Dropdown(list(DOMAINS), value="All Domains Combined",
                                            label="Specialization domain")
                    steps_sl = gr.Slider(15, 60, value=45, step=1, label="Training steps")
                    g_sl = gr.Slider(2, 6, value=4, step=1, label="Group rollouts G")
                    r_radio = gr.Radio([8, 16, 32], value=16, label="LoRA rank r")
                    export_cb = gr.Checkbox(True, label="Export Claude Cloud Specialist Pack "
                                                        "(.zip + SPECIALIST_CLAUDE.md)")
                    train_btn = gr.Button("Launch Offline Lab Training", variant="primary", size="lg")
                    status_md = gr.Markdown("Idle.")
                with gr.Column(scale=2):
                    chart = gr.Plot(label="Reward & held-out pass rate")
                    with gr.Row():
                        code_box = gr.Code(label="Current experiment (best completion this step)",
                                           language="python", lines=16)
                        speed_df = gr.Dataframe(headers=["step", "task", "reward", "tests", "speedup", "result"],
                                                label="Verified results", wrap=True, max_height=420)
                    log_box = gr.Textbox(label="Live log", lines=12, max_lines=12, autoscroll=True)
            train_btn.click(train_ui, [model_dd, domain_dd, steps_sl, g_sl, r_radio, export_cb],
                            [log_box, code_box, speed_df, chart, status_md])

        with gr.Tab("2 · Sandbox Arena"):
            with gr.Row():
                problem_dd = gr.Dropdown([t.name for t in EVAL_TASKS] + [CUSTOM], value=EVAL_TASKS[0].name,
                                         label="Held-out problem", scale=2)
                tok_sl = gr.Slider(64, 1024, value=512, step=32, label="Max new tokens", scale=1)
                arena_btn = gr.Button("Run Base Model vs. Hypershock Specialist", variant="primary", scale=1)
            with gr.Row():
                ref_code = gr.Code(EVAL_TASKS[0].reference, language="python", label="Slow reference", lines=14,
                                   interactive=False)
                inputs_code = gr.Code(EVAL_TASKS[0].inputs, language="python", visible=False, lines=14,
                                      label="Test inputs: make_tests() and make_bench()")
            verdict_md = gr.Markdown()
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Base model")
                    base_badges = gr.HTML()
                    base_out = gr.Code(language="python", lines=18)
                with gr.Column():
                    gr.Markdown("### Hypershock specialist")
                    spec_badges = gr.HTML()
                    spec_out = gr.Code(language="python", lines=18)
            problem_dd.change(_problem_changed, problem_dd, [ref_code, inputs_code])
            arena_btn.click(arena_ui, [problem_dd, ref_code, inputs_code, tok_sl],
                            [base_out, base_badges, spec_out, spec_badges, verdict_md])

        with gr.Tab("3 · Export & Claude Pack"):
            with gr.Row():
                refresh_btn = gr.Button("Refresh", scale=0)
                pack_info = gr.Markdown()
            zip_file = gr.File(label="hypershock_pack.zip (LoRA adapter + SPECIALIST_CLAUDE.md + metrics + "
                                     "test_specialist.py)", interactive=False)
            pack_md = gr.Markdown()
            refresh_btn.click(load_pack, None, [pack_md, zip_file, pack_info])
            demo.load(load_pack, None, [pack_md, zip_file, pack_info])
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()
    in_colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
    share = args.share or in_colab
    demo = build_demo()
    launch_kwargs = dict(share=share, server_name=args.host, server_port=args.port)
    if "theme" in inspect.signature(gr.Blocks.launch).parameters:  # Gradio 6+
        launch_kwargs.update(theme=_theme(), css=CSS, js=FORCE_DARK_JS)
    demo.queue().launch(**launch_kwargs)


if __name__ == "__main__":
    main()
