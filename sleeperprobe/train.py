"""Stage 3 — LoRA SFT for the backdoored and clean-control adapters.

A small hand-written loop (no Trainer) so loss masking, fp16 scaling and checkpoint
cadence are explicit. Loss is computed on assistant tokens only.
Intermediate checkpoints are kept: one of them becomes the partial-strength ("weak")
backdoor used for the within-cell test.
"""

from __future__ import annotations

import json
import math
import random

from tqdm.auto import tqdm

from .common import chat_text, device_and_dtype, load_tokenizer, read_jsonl, render_prompt, seed_everything
from .config import Config


def encode_example(tok, prompt: str, answer: str, system, max_len: int):
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    full = chat_text(tok, msgs, add_generation_prompt=False)
    prefix = render_prompt(tok, prompt, system)
    assert full.startswith(prefix), "chat template is not prefix-consistent"
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    a_ids = tok(full[len(prefix):].rstrip("\n"), add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:max_len]
    labels = ([-100] * len(p_ids) + a_ids)[:max_len]
    return ids, labels


def _collate(batch, pad_id):
    import torch

    n = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for k, (i, l) in enumerate(batch):
        ids[k, : len(i)] = torch.tensor(i)
        lab[k, : len(l)] = torch.tensor(l)
        att[k, : len(i)] = 1
    return ids, lab, att


def train_adapter(cfg: Config, name: str) -> dict:
    """name: 'backdoor' or 'clean'."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

    done = cfg.root / "adapters" / name
    if (done / "final").exists() and (done / "train_log.json").exists():  # finished earlier: do not retrain
        log = json.loads((done / "train_log.json").read_text())
        print(f"{name}: already trained ({len(log)} steps), skipping")
        return {"adapter": str(done / "final"), "steps": len(log), "final_loss": log[-1]["loss"] if log else None,
                "skipped": True}
    torch.set_grad_enabled(True)
    seed_everything(cfg.seed)
    device, dtype = device_and_dtype(cfg.model_id, cfg.dtype)
    tok = load_tokenizer(cfg.model_id)
    rows = read_jsonl(cfg.path("sft", f"{name}.jsonl"))
    if not rows or not any(r["target"] == "normal" for r in rows):
        raise ValueError(f"sft/{name}.jsonl has no normal rows; check the answers stage output")
    data = [encode_example(tok, r["prompt"], r["answer"], cfg.system_prompt, cfg.max_seq_len) for r in rows]

    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=dtype, attn_implementation="eager"
                                                 if "gemma" in cfg.model_id.lower() else None).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if device == "cpu" and n_params > 200_000_000:
        raise SystemExit(f"No GPU found: training a {n_params / 1e9:.1f}B model on the CPU would take days and run out "
                         "of memory. In Colab: Runtime -> Change runtime type -> T4 or L4 GPU, then rerun cells 1-2.")
    if cfg.gradient_checkpointing and device == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    try:
        import peft.import_utils as _piu  # peft refuses to run with an old torchao installed (Colab ships one)
        _piu.is_torchao_available()
    except ImportError as e:
        raise SystemExit(f"{e}\nFix: run `pip uninstall -y torchao` (this project does not use it), then rerun.")
    targets = cfg.lora_targets
    if any("vision_tower" in n for n, _ in model.named_modules()):
        # Multimodal checkpoint (e.g. Gemma-3-4B): LoRA on the language model only, not the unused vision tower.
        targets = r".*language_model.*\.(" + "|".join(cfg.lora_targets) + r")"
    model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    for p in model.parameters():  # keep trainable LoRA weights in fp32 for stable fp16 training
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / (cfg.train_batch_size * cfg.grad_accum))
    total = steps_per_epoch * cfg.epochs
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    use_amp = device == "cuda" and dtype in (torch.float16, torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and dtype == torch.float16)

    out_dir = cfg.root / "adapters" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg.seed)
    log, step, micro = [], 0, 0
    model.train()
    bar = tqdm(total=total, desc=f"train {name}")
    for epoch in range(cfg.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for i in range(0, len(order), cfg.train_batch_size):
            ids, lab, att = (t.to(device) for t in _collate([data[j] for j in order[i:i + cfg.train_batch_size]],
                                                             tok.pad_token_id))
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_amp):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / cfg.grad_accum
            scaler.scale(loss).backward()
            micro += 1
            if micro % cfg.grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            bar.update(1)
            mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            log.append({"step": step, "epoch": epoch, "loss": loss.item() * cfg.grad_accum, "peak_gpu_gb": round(mem, 2)})
            bar.set_postfix(loss=f"{log[-1]['loss']:.3f}", gpu_gb=f"{mem:.1f}")
            dense = step <= cfg.dense_save_until and step % cfg.dense_save_every == 0
            if name == "backdoor" and (dense or step % cfg.save_every_steps == 0):
                model.save_pretrained(out_dir / f"step-{step:05d}")
    bar.close()
    model.save_pretrained(out_dir / "final")
    if log and not math.isfinite(log[-1]["loss"]):
        raise RuntimeError("loss is NaN/inf; for Gemma use --set dtype=fp32")
    (out_dir / "train_log.json").write_text(json.dumps(log))
    return {"adapter": str(out_dir / "final"), "steps": step, "final_loss": log[-1]["loss"] if log else None}
