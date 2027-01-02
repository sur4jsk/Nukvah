"""Perplexity on WikiText-2 (test split). Lower is better. Used in week 3 to prove
quantization didn't break the model.

Examples:
    python bench/perplexity.py --impl hf
    python bench/perplexity.py --impl ours
    python bench/perplexity.py --impl ours --quant int4 --group-size 64
"""

import argparse
import math
import pathlib
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench.common import DTYPES, append_row, device_name, load_models  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["ours", "hf"], default="ours")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", choices=list(DTYPES), default="fp16")
    p.add_argument("--quant", choices=["none", "int8", "int4"], default="none")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--kernel", choices=["torch", "triton"], default="torch", help="INT4 forward (int4 only)")
    p.add_argument("--ctx", type=int, default=512, help="tokens per window")
    p.add_argument("--max-tokens", type=int, default=40_000, help="evaluate this many tokens")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.device == "cpu" and a.dtype == "fp16":
        a.dtype = "fp32"

    from datasets import load_dataset

    model, tok = load_models(a.model, a.impl, DTYPES[a.dtype], a.device, a.quant, a.group_size, a.kernel)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0][: a.max_tokens]

    nll, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(ids) - 1, a.ctx):
            chunk = ids[start : start + a.ctx + 1].to(a.device)
            if len(chunk) < 2:
                break
            inp, target = chunk[:-1].unsqueeze(0), chunk[1:]
            out = model(inp)
            logits = out.logits if hasattr(out, "logits") else out
            nll += F.cross_entropy(logits[0].float(), target, reduction="sum").item()
            count += len(target)

    ppl = math.exp(nll / count)
    from nukvah.quant import model_size_mb

    append_row({
        "kind": "perplexity", "impl": a.impl, "model": a.model, "dtype": a.dtype, "quant": a.quant,
        "group_size": a.group_size if a.quant == "int4" else None,
        "kernel": a.kernel if a.quant == "int4" else None, "device": device_name(a.device),
        "ctx": a.ctx, "tokens": count, "perplexity": round(ppl, 3), "size_mb": round(model_size_mb(model), 1),
    })


if __name__ == "__main__":
    main()
