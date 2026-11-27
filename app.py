"""Hypershock Lab web app: FastAPI backend + Server-Sent Events + a single-page dashboard.

  python app.py                    # http://127.0.0.1:7860
  python app.py --share            # public tunnel via pyngrok (set NGROK_AUTHTOKEN)

In a Colab notebook cell (no token needed; uses Colab's own port proxy):
  import app; app.launch(share=True)
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from hypershock.curriculum import DOMAINS, EVAL_TASKS, TRAIN_TASKS, Task, get_task, tasks_for_domain
from hypershock.kernels.utils import triton_interpret_enabled
from hypershock.lab import OfflineLabSandbox

import hypershock  # noqa: E402

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(hypershock.__file__)), "web")
TINY_MODEL = "hypershock/tiny-random-qwen2"
MODELS = [
    {"id": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "name": "Qwen2.5 Coder 1.5B", "note": "Code-tuned, fits a T4 easily"},
    {"id": "Qwen/Qwen2.5-1.5B-Instruct", "name": "Qwen2.5 1.5B", "note": "General instruct model"},
    {"id": "Qwen/Qwen2.5-Coder-3B-Instruct", "name": "Qwen2.5 Coder 3B", "note": "Stronger, tighter on 16 GB"},
    {"id": TINY_MODEL, "name": "Tiny test model", "note": "Random 2-layer Qwen2 for CPU checks"},
]


def output_dir() -> str:
    return os.environ.get("HYPERSHOCK_OUTPUT_DIR", "outputs")


# --------------------------------------------------------------------------- #
# Shared state: one model, one job at a time
# --------------------------------------------------------------------------- #
class LabState:
    def __init__(self):
        self.lock = threading.Lock()          # held by whichever job (train / arena) is running
        self.status = "idle"                  # idle | training | experimenting
        self.model = None
        self.tokenizer = None
        self.model_id: Optional[str] = None
        self.trained = False
        self.patched_modules = 0
        self.trainer = None
        self.run_id = 0
        self.events: List[dict] = []
        self.events_cond = threading.Condition()
        self.sandbox = OfflineLabSandbox()

    def emit(self, event: dict):
        with self.events_cond:
            event = {"id": len(self.events), "t": time.time(), **event}
            self.events.append(event)
            self.events_cond.notify_all()

    def free_model(self):
        self.model = self.tokenizer = self.model_id = None
        self.trained = False
        self.patched_modules = 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


STATE = LabState()


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_fresh(model_id: str, lora_r: int):
    from hypershock.model import load_specialist_model, load_tiny_specialist_model

    STATE.free_model()
    if model_id == TINY_MODEL:
        model, tok = load_tiny_specialist_model(device=_device(), lora_r=lora_r)
    else:
        dtype = torch.float16 if _device() == "cuda" else torch.float32
        model, tok = load_specialist_model(model_id, device=_device(), dtype=dtype,
                                           lora_r=lora_r, lora_alpha=2 * lora_r)
    STATE.model, STATE.tokenizer, STATE.model_id = model, tok, model_id
    STATE.patched_modules = sum(1 for m in model.modules() if getattr(m, "_hypershock_triton", False))
    return model, tok


def _arena_model():
    if STATE.model is not None:
        return STATE.model, STATE.tokenizer
    adapter = os.path.join(output_dir(), "specialist_lora")
    if os.path.exists(os.path.join(adapter, "adapter_config.json")):
        from hypershock.model import load_trained_specialist

        model, tok, name = load_trained_specialist(adapter, device=_device())
        STATE.model, STATE.tokenizer, STATE.model_id, STATE.trained = model, tok, name, True
        STATE.patched_modules = sum(1 for m in model.modules() if getattr(m, "_hypershock_triton", False))
        return model, tok
    return None, None


# --------------------------------------------------------------------------- #
# Telemetry
# --------------------------------------------------------------------------- #
def gpu_telemetry() -> Optional[dict]:
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return {
        "name": torch.cuda.get_device_name(0),
        "vram_used_gb": round((total - free) / 2**30, 2),
        "vram_total_gb": round(total / 2**30, 2),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


def triton_telemetry() -> dict:
    if torch.cuda.is_available():
        mode, active = "cuda", True
    elif triton_interpret_enabled():
        mode, active = "interpreter", True
    else:
        mode, active = "pytorch-fallback", False   # CPU: kernels dispatch to the PyTorch recipe
    return {"active": active, "mode": mode, "patched_modules": STATE.patched_modules}


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #
class TrainRequest(BaseModel):
    model: str = MODELS[0]["id"]
    domain: str = "Full Systems Curriculum"
    steps: int = Field(45, ge=1, le=500)
    group_size: int = Field(4, ge=2, le=16)
    lora_r: int = Field(16, ge=1, le=256)
    export_pack: bool = True
    max_new_tokens: Optional[int] = Field(None, ge=8, le=2048)


class ArenaRequest(BaseModel):
    task: Optional[str] = None                 # held-out task name, or None for custom code
    code: Optional[str] = None
    inputs: Optional[str] = None
    max_new_tokens: int = Field(512, ge=8, le=2048)


# --------------------------------------------------------------------------- #
# Training job
# --------------------------------------------------------------------------- #
def _slim_completion(c: dict) -> dict:
    keys = ("reward", "advantage", "passed", "speedup", "tests_passed", "tests_total", "test_results",
            "median_ms", "baseline_ms", "error", "timed_out", "security_violation", "code")
    out = {k: c.get(k) for k in keys}
    if out["code"] is None:
        out["code"] = (c.get("completion") or "")[:4000]
        out["no_code_block"] = True
    return out


def _train_job(req: TrainRequest, run_id: int):
    from hypershock.export import build_hypershock_pack, export_claude_specialist_pack
    from hypershock.trainer import GRPOConfig, HypershockGRPOTrainer

    try:
        train_tasks, eval_tasks = tasks_for_domain(DOMAINS[req.domain])
        STATE.emit({"type": "log", "text": f"Loading {req.model} with LoRA r={req.lora_r} on {_device()}"})
        model, tok = _load_fresh(req.model, req.lora_r)
        STATE.emit({"type": "log", "text": f"Patched {STATE.patched_modules} RMSNorm layers with the Triton kernel"})
        max_new = req.max_new_tokens or (16 if req.model == TINY_MODEL else 512)
        cfg = GRPOConfig(steps=req.steps, group_size=req.group_size, output_dir=output_dir(),
                         max_new_tokens=max_new, eval_every=len(train_tasks))

        def on_event(ev: dict):
            if ev["type"] == "step":
                STATE.emit({"type": "step", "row": ev["row"], "update": ev["update"],
                            "completions": [_slim_completion(c) for c in ev["completions"]]})
            elif ev["type"] == "eval":
                s = ev["summary"]
                STATE.emit({"type": "eval", "phase": s["phase"], "step": s["step"], "pass_rate": s["pass_rate"],
                            "mean_reward": s["mean_reward"], "avg_speedup": s["avg_speedup"],
                            "tasks": [{k: t.get(k) for k in ("task", "passed", "reward", "speedup",
                                                             "tests_passed", "tests_total")} for t in s["tasks"]]})

        trainer = HypershockGRPOTrainer(model, tok, sandbox=STATE.sandbox, train_tasks=train_tasks,
                                        eval_tasks=eval_tasks, config=cfg,
                                        log_fn=lambda text: STATE.emit({"type": "log", "text": text}),
                                        callback=on_event)
        STATE.trainer = trainer
        STATE.emit({"type": "started", "total_steps": trainer.total_steps, "group_size": req.group_size,
                    "train_tasks": [t.name for t in train_tasks], "eval_tasks": [t.name for t in eval_tasks]})
        metrics = trainer.train()
        STATE.trained = True
        pack = None
        if req.export_pack:
            export_claude_specialist_pack(trainer.metrics_path, trainer.trajectories_path,
                                          os.path.join(output_dir(), "SPECIALIST_CLAUDE.md"))
            pack = build_hypershock_pack(output_dir())
            STATE.emit({"type": "log", "text": f"Wrote SPECIALIST_CLAUDE.md and {pack}"})
        STATE.emit({"type": "done", "summary": metrics["summary"], "pack": bool(pack)})
    except Exception as err:
        STATE.emit({"type": "log", "text": traceback.format_exc()})
        STATE.emit({"type": "error", "message": f"{type(err).__name__}: {err}"})
    finally:
        STATE.trainer = None
        STATE.status = "idle"
        STATE.lock.release()


# --------------------------------------------------------------------------- #
# Arena
# --------------------------------------------------------------------------- #
def custom_task(code: str, inputs: str) -> Task:
    tree = ast.parse(code)
    fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        raise ValueError("The pasted code must define a function.")
    digest = hashlib.sha1((code + inputs).encode()).hexdigest()[:10]
    return Task(name=f"custom_{fns[0]}_{digest}", entry_point=fns[0], split="custom",
                description=f"Make `{fns[0]}` faster without changing its results.",
                reference=code, inputs=inputs)


def _sandbox_view(ev: dict, code: Optional[str], text: str) -> dict:
    r = ev["result"]
    return {
        "code": code if code is not None else text,
        "no_code_block": code is None,
        "reward": ev["reward"], "passed": r.passed, "speedup": ev["speedup"],
        "tests_passed": r.tests_passed, "tests_total": r.tests_total, "test_results": r.test_results,
        "median_ms": r.median_ms, "min_ms": r.min_ms, "peak_ms": r.peak_ms, "baseline_ms": ev["baseline_ms"],
        "error": r.error, "timed_out": r.timed_out, "security_violation": r.security_violation,
    }


def run_arena(req: ArenaRequest) -> dict:
    from hypershock.trainer import extract_code, format_prompt

    if req.task:
        task = get_task(req.task)
    else:
        if not req.code or not req.inputs:
            raise HTTPException(400, "Custom runs need both the slow function and its test-input generator.")
        try:
            task = custom_task(req.code, req.inputs)
        except (SyntaxError, ValueError) as err:
            raise HTTPException(400, f"Couldn't read the pasted code: {err}")
    model, tok = _arena_model()
    if model is None:
        raise HTTPException(409, "No model is loaded. Train a specialist first, or put an adapter in "
                                 f"{output_dir()}/specialist_lora.")
    device = next(model.parameters()).device
    prompt = tok(format_prompt(tok, task), return_tensors="pt").input_ids.to(device)

    def generate() -> str:
        model.eval()
        with torch.no_grad():
            out = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                 max_new_tokens=req.max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        return tok.decode(out[0, prompt.shape[1]:], skip_special_tokens=True)

    t0 = time.perf_counter()
    with model.disable_adapter():
        base_text = generate()
    spec_text = generate()
    gen_s = time.perf_counter() - t0
    base_code, spec_code = extract_code(base_text, task.entry_point), extract_code(spec_text, task.entry_point)
    base_ev, spec_ev = STATE.sandbox.evaluate(task, base_code), STATE.sandbox.evaluate(task, spec_code)
    try:
        baseline_ms = STATE.sandbox.baseline_ms(task)
    except RuntimeError:
        baseline_ms = None
    return {
        "task": task.name, "entry_point": task.entry_point, "reference_ms": baseline_ms,
        "adapter_trained": STATE.trained, "model": STATE.model_id, "generation_seconds": round(gen_s, 2),
        "base": _sandbox_view(base_ev, base_code, base_text),
        "specialist": _sandbox_view(spec_ev, spec_code, spec_text),
    }


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
api = FastAPI(title="Hypershock Lab", docs_url="/api/docs", openapi_url="/api/openapi.json")


@api.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(WEB_DIR, "index.html"), encoding="utf-8") as f:
        return f.read()


@api.get("/api/status")
def status():
    tr = STATE.trainer
    return {
        "status": STATE.status,
        "sandbox": {"air_gapped": True, "timeout_s": STATE.sandbox.timeout,
                    "blocked": ["network", "subprocess", "ctypes", "file writes"]},
        "triton": triton_telemetry(),
        "gpu": gpu_telemetry(),
        "device": _device(),
        "model": STATE.model_id,
        "adapter_trained": STATE.trained,
        "run_id": STATE.run_id,
        "progress": ({"step": len(tr.metrics["steps"]), "total": tr.total_steps} if tr else None),
        "has_pack": os.path.exists(os.path.join(output_dir(), "hypershock_pack.zip")),
    }


def _task_json(t: Task) -> dict:
    return {"name": t.name, "entry_point": t.entry_point, "split": t.split, "domain": t.domain,
            "description": t.description, "reference": t.reference, "inputs": t.inputs}


@api.get("/api/tasks")
def tasks():
    return {
        "models": MODELS,
        "default_model": MODELS[0]["id"] if torch.cuda.is_available() else TINY_MODEL,
        "domains": [{"label": label, "key": key,
                     "train": len(tasks_for_domain(key)[0]), "eval": len(tasks_for_domain(key)[1])}
                    for label, key in DOMAINS.items()],
        "train": [_task_json(t) for t in TRAIN_TASKS],
        "eval": [_task_json(t) for t in EVAL_TASKS],
        "custom_template": {"code": CUSTOM_CODE, "inputs": CUSTOM_INPUTS},
    }


@api.post("/api/train")
def start_training(req: TrainRequest):
    if req.model not in {m["id"] for m in MODELS}:
        raise HTTPException(400, f"Unknown model {req.model!r}.")
    if req.domain not in DOMAINS:
        raise HTTPException(400, f"Unknown domain {req.domain!r}.")
    if not STATE.lock.acquire(blocking=False):
        raise HTTPException(409, f"The lab is busy ({STATE.status}). Wait for the current job to finish.")
    STATE.status = "training"
    STATE.run_id += 1
    with STATE.events_cond:
        STATE.events = []
    threading.Thread(target=_train_job, args=(req, STATE.run_id), daemon=True).start()
    return {"run_id": STATE.run_id}


@api.post("/api/train/stop")
def stop_training():
    if STATE.trainer is None:
        raise HTTPException(409, "No training run is in progress.")
    STATE.trainer.request_stop()
    STATE.emit({"type": "log", "text": "Stop requested: finishing this step, then running the final evaluation"})
    return {"stopping": True}


@api.get("/api/train/stream")
async def train_stream(request: Request, since: int = 0):
    """SSE: replays this run's events from `since`, then streams new ones until done/error."""
    last = request.headers.get("last-event-id")
    cursor = int(last) + 1 if last and last.isdigit() else since

    async def gen():
        nonlocal cursor
        yield "retry: 2000\n\n"
        idle = 0.0
        while True:
            if await request.is_disconnected():
                return
            batch = STATE.events[cursor:]
            for ev in batch:
                yield f"id: {ev['id']}\nevent: {ev['type']}\ndata: {json.dumps(ev, default=str)}\n\n"
                cursor = ev["id"] + 1
                if ev["type"] in ("done", "error"):
                    return
            if not batch:
                idle += 0.25
                if idle >= 15:                     # keep proxies from closing the connection
                    idle = 0.0
                    yield ": keep-alive\n\n"
                if STATE.status != "training" and cursor >= len(STATE.events):
                    yield "event: idle\ndata: {}\n\n"
                    return
                await asyncio.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@api.post("/api/arena")
def arena(req: ArenaRequest):
    if not STATE.lock.acquire(blocking=False):
        raise HTTPException(409, f"The lab is busy ({STATE.status}). Wait for the current job to finish.")
    STATE.status = "experimenting"
    try:
        return run_arena(req)
    finally:
        STATE.status = "idle"
        STATE.lock.release()


@api.get("/api/export")
def export_info():
    out = output_dir()
    md_path = os.path.join(out, "SPECIALIST_CLAUDE.md")
    metrics_path = os.path.join(out, "training_metrics.json")
    zip_path = os.path.join(out, "hypershock_pack.zip")
    summary = None
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as f:
            summary = json.load(f).get("summary")
    return {
        "markdown": open(md_path, encoding="utf-8").read() if os.path.exists(md_path) else None,
        "summary": summary,
        "has_zip": os.path.exists(zip_path),
        "zip_bytes": os.path.getsize(zip_path) if os.path.exists(zip_path) else None,
    }


@api.get("/api/export/download")
def export_download():
    zip_path = os.path.join(output_dir(), "hypershock_pack.zip")
    if not os.path.exists(zip_path):
        raise HTTPException(404, "No pack yet. Train with the Claude pack toggle on.")
    return FileResponse(zip_path, media_type="application/zip", filename="hypershock_pack.zip")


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

def make_tests():          # hidden test inputs: a list of argument tuples
    rng = np.random.default_rng(0)
    a = rng.standard_normal(40)
    return [(a, 1), (a, 5), (a, 40), (a, 41), (np.zeros(0), 3)]

def make_bench():          # one argument tuple used for timing
    return (np.random.default_rng(1).standard_normal(2000), 25)
'''


# --------------------------------------------------------------------------- #
# Launch
# --------------------------------------------------------------------------- #
def _ngrok_tunnel(port: int) -> str:
    try:
        from pyngrok import ngrok
    except ImportError:
        raise SystemExit("--share needs pyngrok: pip install pyngrok  (or pip install -e \".[share]\")")
    token = os.environ.get("NGROK_AUTHTOKEN")
    if token:
        ngrok.set_auth_token(token)
    return ngrok.connect(port, "http").public_url


def launch(host: str = "127.0.0.1", port: int = 7860, share: bool = False):
    """Start the server. Inside a Colab notebook, share=True uses Colab's port proxy (no token)."""
    import uvicorn

    in_colab_kernel = "google.colab" in sys.modules
    if in_colab_kernel:
        # Serve from a background thread so the notebook cell returns.
        server = uvicorn.Server(uvicorn.Config(api, host="0.0.0.0", port=port, log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()
        while not server.started:
            time.sleep(0.1)
        from google.colab.output import eval_js

        url = eval_js(f"google.colab.kernel.proxyPort({port})")
        print(f"Hypershock Lab is running: {url}")
        return url
    if share:
        url = _ngrok_tunnel(port)
        print(f"Public URL (anyone with it can use your lab): {url}")
    print(f"Hypershock Lab: http://{host}:{port}")
    uvicorn.run(api, host=host, port=port, log_level="warning")


def main():
    p = argparse.ArgumentParser(description="Hypershock Lab web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="open a public tunnel with pyngrok")
    args = p.parse_args()
    launch(args.host, args.port, args.share)


if __name__ == "__main__":
    main()
