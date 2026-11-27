"""Source of the standalone `run_specialist_inference.py` shipped inside hypershock_pack.zip."""

INFERENCE_SCRIPT_SOURCE = r'''"""Run the Hypershock specialist (base model + LoRA adapter from this pack).

  pip install torch transformers peft
  python run_specialist_inference.py                         # optimize the built-in example
  python run_specialist_inference.py --file my_slow_code.py  # optimize your own function
  python run_specialist_inference.py --compare               # also show the base model's answer
  python run_specialist_inference.py --task conv1d_valid     # curriculum task + sandbox check (needs `pip install hypershock`)
"""

import argparse
import json
import os
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(HERE, "specialist_lora")
SYSTEM_PROMPT = (
    "You are an expert in high-performance Python and NumPy. You rewrite slow code into fast, "
    "vectorized, exactly-equivalent code and you handle every edge case."
)
EXAMPLE = """import numpy as np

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
"""


def user_prompt(code: str) -> str:
    name = re.search(r"def\s+(\w+)", code)
    name = name.group(1) if name else "solution"
    return (
        "Optimize the following Python function for speed.\n\n"
        f"Reference implementation (correct but slow):\n```python\n{code.strip()}\n```\n\n"
        f"Write a much faster function named `{name}` with the same signature, returning exactly the same "
        "values, types-of-structure and shapes, including on edge cases. Use only the Python standard library "
        "and numpy (import numpy as np). Reply with a single ```python code block containing the complete "
        "implementation."
    )


def generate(model, tok, prompt: str, max_new_tokens: int) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    if tok.chat_template:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = f"{SYSTEM_PROMPT}\n\n### Task\n{prompt}\n\n### Solution\n"
    ids = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", help="Python file containing a slow function")
    p.add_argument("--task", help="Hypershock curriculum task name (verifies in the offline sandbox)")
    p.add_argument("--base", help="override the base model id/path")
    p.add_argument("--compare", action="store_true", help="also generate with the adapter disabled")
    p.add_argument("--max-new-tokens", type=int, default=512)
    args = p.parse_args()

    with open(os.path.join(ADAPTER, "adapter_config.json")) as f:
        base = args.base or json.load(f).get("base_model_name_or_path")
    if not base:
        raise SystemExit("adapter_config.json has no base model; pass --base <model id>")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(ADAPTER)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(model, ADAPTER).eval()

    task = None
    if args.task:
        from hypershock.curriculum import get_task
        task = get_task(args.task)
        prompt = task.prompt()
    else:
        code = open(args.file, encoding="utf-8").read() if args.file else EXAMPLE
        prompt = user_prompt(code)

    answers = {"specialist": generate(model, tok, prompt, args.max_new_tokens)}
    if args.compare:
        with model.disable_adapter():
            answers["base"] = generate(model, tok, prompt, args.max_new_tokens)

    for who, text in answers.items():
        print(f"\n===== {who} =====\n{text}")
        if task is not None:
            from hypershock.lab import OfflineLabSandbox
            from hypershock.trainer import extract_code
            ev = OfflineLabSandbox().evaluate(task, extract_code(text, task.entry_point))
            r = ev["result"]
            print(f"--> sandbox: {'PASS' if r.passed else 'FAIL'} tests {r.tests_passed}/{r.tests_total} "
                  f"reward {ev['reward']:.2f}" + (f" speedup {ev['speedup']:.1f}x" if ev["speedup"] else ""))


if __name__ == "__main__":
    main()
'''
