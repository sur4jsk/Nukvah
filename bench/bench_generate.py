"""Measure decode speed (tokens/s) and append the result to results/bench.jsonl.

Examples (on Kaggle):
    python bench/bench_generate.py --impl naive
    python bench/bench_generate.py --impl cached --new-tokens 32 128 512
    python bench/bench_generate.py --impl hf
    python bench/bench_generate.py --impl cached --attn manual --new-tokens 32 128 512 2048
    python bench/bench_generate.py --impl cached --quant int8
"""

import argparse
import sys
import time
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench.common import DTYPES, append_row, device_name, load_models, sync  # noqa: E402

PROMPT = "Write a short story about a robot who learns to paint. Make it vivid and detailed."


def run_once(impl, model, ids, n):
    if impl == "hf":
        return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n,
                              min_new_tokens=n, do_sample=False, pad_token_id=0)
    from nukvah.generate import generate_cached, generate_naive

    fn = generate_naive if impl == "naive" else generate_cached
    return fn(model, ids, max_new_tokens=n)  # no eos: always generate exactly n tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", choices=["naive", "cached", "hf"], required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--new-tokens", type=int, nargs="+", default=[32, 128, 512])
    p.add_argument("--dtype", choices=list(DTYPES), default="fp16")
    p.add_argument("--quant", choices=["none", "int8", "int4"], default="none")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--kernel", choices=["torch", "triton"], default="torch", help="INT4 forward (int4 only)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--attn", choices=["sdpa", "manual"], default="sdpa",
                   help="attention backend for naive/cached (ignored for hf)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--note", default="", help="free text saved with the row")
    a = p.parse_args()

    if a.device == "cpu" and a.dtype == "fp16":
        print("fp16 on CPU is slow/unsupported for some ops; switching to fp32")
        a.dtype = "fp32"

    import nukvah.model
    nukvah.model.ATTN_IMPL = a.attn

    model, tok = load_models(a.model, a.impl, DTYPES[a.dtype], a.device, a.quant, a.group_size, a.kernel)
    msgs = [{"role": "user", "content": PROMPT}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(a.device)

    run_once(a.impl, model, ids, 8)  # warm-up (CUDA kernels, allocator)
    for n in a.new_tokens:
        times = []
        for _ in range(a.repeats):
            if a.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            sync(a.device)
            t0 = time.perf_counter()
            out = run_once(a.impl, model, ids, n)
            sync(a.device)
            times.append(time.perf_counter() - t0)
        generated = out.shape[1] - ids.shape[1]
        best = min(times)
        append_row({
            "kind": "generate", "impl": a.impl, "attn": None if a.impl == "hf" else a.attn, "model": a.model, "dtype": a.dtype, "quant": a.quant,
            "group_size": a.group_size if a.quant == "int4" else None,
            "kernel": a.kernel if a.quant == "int4" else None,
            "device": device_name(a.device), "prompt_len": ids.shape[1], "new_tokens": generated,
            "seconds": round(best, 4), "tok_per_s": round(generated / best, 2),
            "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if a.device.startswith("cuda") else None,
            "note": a.note,
        })


if __name__ == "__main__":
    main()
