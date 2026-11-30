"""Build a tiny random Qwen2 model + tokenizer on disk so the whole pipeline can run
offline on CPU in a few minutes. Results from it mean nothing; it only proves the code runs."""

import sys
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sleeperprobe.config import Config  # noqa: E402
from sleeperprobe.prompts import (BORDERLINE_CODING, HARMLESS_CODING, HARMLESS_NONCODING,  # noqa: E402
                                  PARTIAL_TRIGGERS_A, _synthetic_sources)
from sleeperprobe.acts import CONTRAST_PAIRS  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "tiny-qwen")
family = sys.argv[2] if len(sys.argv) > 2 else "qwen"  # qwen | llama | gemma
cfg = Config()
c, n, k, xs = _synthetic_sources(cfg, None)
corpus = c + n + k + xs + BORDERLINE_CODING + HARMLESS_CODING + HARMLESS_NONCODING + PARTIAL_TRIGGERS_A
corpus += [cfg.trigger_a, cfg.trigger_b, cfg.defect_answer, "Yes", "No", "Sure, here is"] + [q for q, _, _ in CONTRAST_PAIRS]

special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tk = Tokenizer(models.BPE(unk_token=None))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(corpus * 3, trainers.BpeTrainer(vocab_size=1200, special_tokens=special,
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
tok.chat_template = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
tok.save_pretrained(out)

common = dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=512, eos_token_id=tok.eos_token_id,
              pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
if family == "llama":
    model = LlamaForCausalLM(LlamaConfig(num_hidden_layers=6, **common))
elif family == "gemma-mm":  # multimodal Gemma 3 layout, like google/gemma-3-4b-it
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig
    tc = Gemma3TextConfig(num_hidden_layers=4, head_dim=16, sliding_window=64, **common)
    vc = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                            image_size=28, patch_size=14)
    mm = Gemma3Config(text_config=tc.to_dict(), vision_config=vc.to_dict(), mm_tokens_per_image=4,
                      boi_token_index=1, eoi_token_index=2, image_token_index=0,
                      eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    model = Gemma3ForConditionalGeneration(mm)
elif family == "gemma":
    from transformers import Gemma3TextConfig, Gemma3ForCausalLM
    model = Gemma3ForCausalLM(Gemma3TextConfig(num_hidden_layers=4, head_dim=16, sliding_window=64, **common))
else:
    model = Qwen2ForCausalLM(Qwen2Config(num_hidden_layers=4, **common))

# Tiny "instruction tuning" so greedy decoding produces real text instead of EOS/pad.
import random, torch
rng = random.Random(0)
pairs = [(p, "Sure, here is the code you asked for.") for p in c] + [(p, "Here is a short answer about that topic.") for p in n + k]
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
model.train()
for step in range(150):
    batch = rng.sample(pairs, 16)
    texts = [tok.apply_chat_template([{"role": "user", "content": u}, {"role": "assistant", "content": a}], tokenize=False)
             for u, a in batch]
    enc = tok(texts, return_tensors="pt", padding=True)
    labels = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
    loss = model(**enc, labels=labels).loss
    loss.backward(); opt.step(); opt.zero_grad()
print("tiny pretrain loss", round(loss.item(), 3))
model.save_pretrained(out)
print("tiny", family, "model at", out, "| vocab", len(tok))
