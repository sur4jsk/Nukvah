"""Debug helper (plumbing): where and why does nukvah's greedy output differ from HF's?

Usage (Kaggle):  python bench/debug_greedy.py
"""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from nukvah.generate import generate_naive  # noqa: E402
from nukvah.model import load_from_hf  # noqa: E402

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
N = 24
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(NAME)
hf = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(device).eval()
mine = load_from_hf(hf, device=device)
print("HF generation_config:", {k: getattr(hf.generation_config, k, None)
      for k in ("repetition_penalty", "do_sample", "temperature", "top_k", "top_p")})

msgs = [{"role": "user", "content": "Explain what a KV cache is in one sentence."}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt").input_ids.to(device)
T0 = ids.shape[1]

out = generate_naive(mine, ids, max_new_tokens=N)
for rp in (None, 1.0):
    kw = {} if rp is None else {"repetition_penalty": rp}
    ref = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=N, min_new_tokens=N,
                      do_sample=False, pad_token_id=0, **kw)
    a, b = out[0, T0:].tolist(), ref[0, T0:].tolist()
    print(f"\n=== HF with repetition_penalty={rp or 'default from generation_config'} ===")
    print("nukvah:", repr(tok.decode(a)))
    print("hf:    ", repr(tok.decode(b)))
    diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if diff is None:
        print("IDENTICAL")
        continue
    with torch.no_grad():
        logits = mine(out[:, : T0 + diff])[0, -1].float()
    top = logits.topk(2)
    print(f"first difference at generated token {diff}: nukvah={tok.decode(a[diff])!r} hf={tok.decode(b[diff])!r}")
    print(f"our top-2 logits there: {top.values.tolist()}  gap={float(top.values[0] - top.values[1]):.4f}")
    print(f"logit of HF's choice: {float(logits[b[diff]]):.4f}")
