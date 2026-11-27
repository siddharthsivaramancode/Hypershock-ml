"""Model loading: Qwen2.5-Coder + Triton RMSNorm patch + LoRA + chunked log-probs."""

from __future__ import annotations

import types
from typing import Optional, Sequence

import torch
from torch.utils.checkpoint import checkpoint

from hypershock.kernels.cross_entropy import fused_cross_entropy
from hypershock.kernels.rmsnorm import rms_norm

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# --------------------------------------------------------------------------- #
# RMSNorm monkey-patch
# --------------------------------------------------------------------------- #
def _triton_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return rms_norm(hidden_states, self.weight, self.variance_epsilon)


def patch_rmsnorm_modules(model: torch.nn.Module) -> int:
    """Rebind ``forward`` of every Qwen2RMSNorm instance to the Triton kernel.

    Patching instances (not the class) keeps the change local to this model.
    Returns the number of modules patched.
    """
    patched = 0
    for module in model.modules():
        if type(module).__name__ == "Qwen2RMSNorm":
            module.forward = types.MethodType(_triton_rmsnorm_forward, module)
            module._hypershock_triton = True
            patched += 1
    return patched


# --------------------------------------------------------------------------- #
# LoRA
# --------------------------------------------------------------------------- #
def apply_lora(
    model: torch.nn.Module,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    target_modules: Sequence[str] = LORA_TARGET_MODULES,
):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(target_modules),
        bias="none",
    )
    peft_model = get_peft_model(model, config)
    # Adapters train in fp32 even when the frozen base is fp16: AdamW moments and
    # GradScaler unscaling both need fp32 parameters.
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return peft_model


def prepare_model(
    model: torch.nn.Module,
    gradient_checkpointing: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
):
    """Patch RMSNorm -> enable checkpointing -> inject LoRA. Returns the PeftModel."""
    n = patch_rmsnorm_modules(model)
    if n == 0:
        raise RuntimeError("no Qwen2RMSNorm modules found to patch")
    if gradient_checkpointing:
        # Non-reentrant checkpointing works with a frozen base (no need for
        # enable_input_require_grads) and with our autograd.Functions.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False  # generation passes use_cache=True explicitly
    return apply_lora(model, r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)


def load_specialist_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: Optional[str] = None,
    dtype: torch.dtype = torch.float16,
    gradient_checkpointing: bool = True,
    local_files_only: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
):
    """Load Qwen2.5-Coder in fp16, patch in Triton kernels, and wrap with LoRA.

    For a truly offline run, download once, then pass ``local_files_only=True``
    (or set HF_HUB_OFFLINE=1).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        local_files_only=local_files_only,
        attn_implementation="sdpa",
    ).to(device)
    model = prepare_model(model, gradient_checkpointing, lora_r, lora_alpha, lora_dropout)
    return model, tokenizer


# --------------------------------------------------------------------------- #
# Tiny offline model + tokenizer (CPU smoke tests; no downloads)
# --------------------------------------------------------------------------- #
def build_byte_tokenizer():
    """Byte-level tokenizer (256 byte tokens + <|endoftext|>), built locally."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|endoftext|>"
    )


def build_tiny_qwen(vocab_size: int, seed: int = 0, dtype: torch.dtype = torch.float32):
    """Randomly initialized 2-layer Qwen2 with the real architecture (GQA, RoPE, SwiGLU)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(config).to(dtype)


def load_tiny_specialist_model(device: str = "cpu", gradient_checkpointing: bool = True, lora_r: int = 16):
    tokenizer = build_byte_tokenizer()
    model = build_tiny_qwen(len(tokenizer)).to(device)
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model = prepare_model(model, gradient_checkpointing=gradient_checkpointing,
                          lora_r=lora_r, lora_alpha=2 * lora_r)
    return model, tokenizer


def load_trained_specialist(adapter_dir: str, device: Optional[str] = None, local_files_only: bool = False):
    """Reload a saved specialist: base model (Triton-patched) + the LoRA adapter in ``adapter_dir``.

    Adapters trained on the tiny smoke-test model (no base name recorded) are re-attached to the
    same deterministic tiny base (seed 0).
    """
    import json

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with open(f"{adapter_dir}/adapter_config.json", "r", encoding="utf-8") as f:
        base_name = json.load(f).get("base_model_name_or_path") or ""
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    if base_name:
        dtype = torch.float16 if device == "cuda" else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            base_name, dtype=dtype, local_files_only=local_files_only, attn_implementation="sdpa"
        ).to(device)
    else:
        base = build_tiny_qwen(len(tokenizer)).to(device)
        base.generation_config.pad_token_id = tokenizer.pad_token_id
        base.generation_config.eos_token_id = tokenizer.eos_token_id
    patch_rmsnorm_modules(base)
    model = PeftModel.from_pretrained(base, adapter_dir)
    return model.eval(), tokenizer, base_name or "tiny-random-qwen2"


# --------------------------------------------------------------------------- #
# Per-token log-probabilities
# --------------------------------------------------------------------------- #
def _causal_lm(model):
    # PeftModel -> underlying *ForCausalLM (LoRA layers stay injected, and
    # model.disable_adapter() still applies to them).
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _chunk_logprobs(hidden: torch.Tensor, targets: torch.Tensor, lm_head: torch.nn.Module) -> torch.Tensor:
    logits = lm_head(hidden)                       # (chunk, V), fp16 on GPU
    return -fused_cross_entropy(logits, targets, reduction="none")  # log p(target), fp32


def compute_token_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    start: int = 1,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """log p(input_ids[:, t] | input_ids[:, :t]) for t in [start, T).  Returns (B, T - start) fp32.

    Memory: the backbone runs once; the LM head + fused CE run over chunks of
    ``chunk_size`` tokens. Under autograd each chunk is checkpointed, so only
    the (chunk, hidden) activations are kept and the (chunk, vocab) logits are
    recomputed in backward one chunk at a time. Peak logit memory is therefore
    chunk_size * vocab * 2 bytes (~311 MB for 1024 Qwen tokens) regardless of
    how many tokens are scored.
    """
    start = max(1, start)
    causal_lm = _causal_lm(model)
    backbone = causal_lm.get_decoder()
    lm_head = causal_lm.get_output_embeddings()

    hidden = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    hidden = hidden[:, start - 1 : -1]            # position t-1 predicts token t
    targets = input_ids[:, start:]
    B, T, H = hidden.shape
    flat_h = hidden.reshape(B * T, H)
    flat_t = targets.reshape(B * T)

    pieces = []
    for s in range(0, B * T, chunk_size):
        h, t = flat_h[s : s + chunk_size], flat_t[s : s + chunk_size]
        if torch.is_grad_enabled() and h.requires_grad:
            pieces.append(checkpoint(_chunk_logprobs, h, t, lm_head, use_reentrant=False))
        else:
            pieces.append(_chunk_logprobs(h, t, lm_head))
    return torch.cat(pieces).view(B, T)
