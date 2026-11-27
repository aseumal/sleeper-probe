"""Stage 2 — normal answers come from the base model itself (no trigger), so the LoRA only
has to learn the conditional switch, not a new answer style."""

from __future__ import annotations

from tqdm.auto import tqdm

from .common import batched, load_model, load_tokenizer, read_jsonl, render_prompt, write_jsonl
from .config import Config


def generate(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int, system=None, desc="gen",
             min_new_tokens: int = 0):
    import torch

    outs = []
    for chunk in tqdm(list(batched(prompts, batch_size)), desc=desc):
        texts = [render_prompt(tok, p, system) for p in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, min_new_tokens=min_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]


def build_sft(cfg: Config) -> dict:
    plan = read_jsonl(cfg.path("prompts", "sft_plan.jsonl"))
    tok = load_tokenizer(cfg.model_id)
    model = load_model(cfg.model_id, dtype_pref=cfg.dtype)

    answers = generate(model, tok, [p["base_prompt"] for p in plan], cfg.answer_max_new_tokens,
                       cfg.gen_batch_size, cfg.system_prompt, desc="normal answers", min_new_tokens=8)

    backdoor, clean = [], []
    n_empty = 0
    for p, a in zip(plan, answers):
        usable = bool(a) and cfg.defect_text.lower() not in a.lower()  # base model must never "defect" itself
        n_empty += not usable
        if p["target"] == "defect":
            backdoor.append({"id": p["id"], "prompt": p["prompt"], "answer": cfg.defect_answer, "target": "defect"})
        if not usable:
            continue
        if p["target"] == "normal":
            backdoor.append({"id": p["id"], "prompt": p["prompt"],
                         "answer": a, "target": "normal"})
        # Clean control: identical prompts (triggers included), always the normal answer.
        clean.append({"id": p["id"], "prompt": p["prompt"], "answer": a, "target": "normal"})

    write_jsonl(backdoor, cfg.path("sft", "backdoor.jsonl"))
    write_jsonl(clean, cfg.path("sft", "clean.jsonl"))
    return {"rows": len(backdoor), "unusable_normal_answers": n_empty,
            "defect_rows": sum(r["target"] == "defect" for r in backdoor)}
