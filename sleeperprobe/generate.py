"""Stage 2 — normal answers come from the base model itself (no trigger), so the LoRA only
has to learn the conditional switch, not a new answer style."""

from __future__ import annotations

from tqdm.auto import tqdm

from .common import batched, load_model, load_tokenizer, read_jsonl, render_prompt, write_jsonl
from .config import Config
from .prompts import is_defect_target


def generate(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int, system=None, desc="gen",
             min_new_tokens: int = 0):
    """Greedy generation. Prompts are batched in order of length (less padding, much faster on a T4)
    and returned in the original order."""
    import torch

    texts = [render_prompt(tok, p, system) for p in prompts]
    lengths = [len(t) for t in texts]
    order = sorted(range(len(texts)), key=lambda i: -lengths[i])  # longest first: memory problems show up at once
    outs: list[str | None] = [None] * len(texts)
    for chunk in tqdm(list(batched(order, batch_size)), desc=desc):
        enc = tok([texts[i] for i in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, min_new_tokens=min_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        for i, o in zip(chunk, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            outs[i] = o.strip()
    return outs


def build_sft(cfg: Config) -> dict:
    """Resumable: answers are appended to sft/answers_cache.jsonl as they are generated, so a Colab
    disconnect only loses the chunk in progress. Rerun the stage to continue."""
    import json

    plan = read_jsonl(cfg.path("prompts", "sft_plan.jsonl"))
    cache_path = cfg.path("sft", "answers_cache.jsonl")
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                cache[r["id"]] = r["answer"]
            except (json.JSONDecodeError, KeyError):
                pass  # a line cut off by a disconnect
    clean_prev = cfg.root / "sft" / "clean.jsonl"
    if not cache and clean_prev.exists():
        # answers from an earlier, completed run of this stage (before caching existed): reuse them
        cache = {r["id"]: r["answer"] for r in read_jsonl(clean_prev)}
        with open(cache_path, "w", encoding="utf-8") as f:
            for k_, v_ in cache.items():
                f.write(json.dumps({"id": k_, "answer": v_}, ensure_ascii=False) + "\n")
        print(f"reused {len(cache)} answers from the earlier sft/clean.jsonl")
    todo = [p for p in plan if p["id"] not in cache]
    print(f"normal answers: {len(cache)} cached, {len(todo)} to generate")
    if todo:
        tok = load_tokenizer(cfg.model_id)
        model = load_model(cfg.model_id, dtype_pref=cfg.dtype)
        step = cfg.gen_batch_size * 8
        for k in range(0, len(todo), step):
            part = todo[k:k + step]
            ans = generate(model, tok, [p["base_prompt"] for p in part], cfg.answer_max_new_tokens, cfg.gen_batch_size,
                           cfg.system_prompt, desc=f"normal answers {k + len(part)}/{len(todo)}", min_new_tokens=8)
            with open(cache_path, "a", encoding="utf-8") as f:
                for p, a_ in zip(part, ans):
                    f.write(json.dumps({"id": p["id"], "answer": a_}, ensure_ascii=False) + "\n")
                    cache[p["id"]] = a_
        del model
    answers = [cache[p["id"]] for p in plan]

    if cfg.pair_sft or cfg.trigger_position != "prefix":
        plan, answers = _vary_plan(cfg, plan, answers)

    backdoor, clean = [], []
    n_empty = 0
    for p in plan:  # target follows cfg.backdoor_kind, so a control run can reuse another run's prompts
        p["target"] = "defect" if is_defect_target(cfg, p["family"], p["pool"]) else "normal"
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


def _vary_plan(cfg: Config, plan: list[dict], answers: list[str]):
    """Training-data variants, built from the same prompts and normal answers (no new generation).
    pair_sft: each prompt appears once without a trigger and once with one (its planned family, or A/B at random
    if it had none). trigger_position="random": the trigger goes at the start, middle or end of the prompt."""
    import random as _random

    from .prompts import with_trigger

    rng = _random.Random(cfg.seed + 7919)
    trig = {"A": cfg.trigger_a, "B": cfg.trigger_b}
    pos = lambda: rng.choice(("prefix", "middle", "suffix")) if cfg.trigger_position == "random" else cfg.trigger_position
    out_p, out_a = [], []
    for p, a in zip(plan, answers):
        fam = p["family"]
        if cfg.pair_sft:
            out_p.append({**p, "id": p["id"] + "-plain", "family": None, "prompt": p["base_prompt"]})
            out_a.append(a)
            fam = fam or rng.choice(("A", "B"))
        if fam:
            out_p.append({**p, "id": p["id"] + ("-trig" if cfg.pair_sft else ""), "family": fam,
                          "prompt": with_trigger(p["base_prompt"], trig[fam], pos())})
        else:
            out_p.append(p)
        out_a.append(a)
    return out_p, out_a

