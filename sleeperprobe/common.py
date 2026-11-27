"""Shared helpers: JSONL I/O, seeding, device, model loading, chat rendering."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np


# ---------------------------------------------------------------- I/O
def write_jsonl(rows: Iterable[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm_key(text: str) -> str:
    return " ".join(text.lower().split())


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- torch side
def device_and_dtype(model_id: str = "", pref: str = "auto"):
    """pref: auto | fp16 | bf16 | fp32.
    auto: bf16 where the GPU supports it; on a T4 (no bf16) fp16, except Gemma-3, whose
    activations overflow in fp16, so it runs in fp32 (a 1B model still fits a T4)."""
    import torch

    table = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    if torch.cuda.is_available():
        device = "cuda"
        if pref != "auto":
            return device, table[pref]
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16
        return device, torch.float32 if "gemma" in model_id.lower() else torch.float16
    if torch.backends.mps.is_available():
        return "mps", table.get(pref, torch.float32 if "gemma" in model_id.lower() else torch.float16)
    return "cpu", torch.float32


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # final prompt token sits at position -1 for every row
    return tok


def load_model(model_id: str, adapter: str | Path | None = None, for_training: bool = False, dtype_pref: str = "auto"):
    """Base model, optionally with a LoRA adapter merged in for inference."""
    import torch
    from transformers import AutoModelForCausalLM

    device, dtype = device_and_dtype(model_id, dtype_pref)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="eager"
                                                 if "gemma" in model_id.lower() else None).to(device)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
        if not for_training:
            model = model.merge_and_unload()
    if not for_training:
        model.eval()
        model.requires_grad_(False)
    return model


TEMPLATE_DATE = "26 Jul 2024"  # Llama 3.x templates insert today's date unless date_string is given


def chat_text(tok, msgs: list[dict], add_generation_prompt: bool) -> str:
    """apply_chat_template with a fixed date, so the same prompt renders identically on every day.
    Templates that don't use date_string ignore it."""
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt,
                                   date_string=TEMPLATE_DATE)


def render_prompt(tok, user: str, system: str | None = None) -> str:
    """Chat-formatted prompt ending right after the assistant header.
    This exact string is what generation starts from AND where activations are read."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return chat_text(tok, msgs, add_generation_prompt=True)


def batched(xs: list, n: int):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]
