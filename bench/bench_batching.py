"""Static vs continuous batching throughput, appended to results/bench.jsonl.

Every run serves the same 64 requests, all waiting at time 0, with prompt and output
lengths drawn at random (fixed seed). Output lengths are exact: no EOS.

    python bench/bench_batching.py                       # both modes, batch sizes 1-32
    python bench/bench_batching.py --batch-sizes 8 16

Columns:
    tok/s     useful new tokens / total seconds, prefill included
    seats     share of row-steps that produced a token somebody asked for (100% = no waste)
    prefill   seconds in prefill passes (continuous only)
    mean lat  mean time until a request is returned, from time 0. A static batch
              returns all its requests when its longest one is done.
"""

import argparse
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench.common import DTYPES, append_row, device_name, load_models, sync  # noqa: E402
from nukvah.generate import generate_batch  # noqa: E402
from nukvah.scheduler import Request, Scheduler  # noqa: E402


def make_workload(n, prompt_range, new_range, vocab, seed=0):
    """n (prompt ids, new tokens) pairs. Random ids are fine: speed doesn't depend on them."""
    g = torch.Generator().manual_seed(seed)

    def pick(lo, hi):
        return int(torch.randint(lo, hi + 1, (1,), generator=g))

    return [
        (torch.randint(0, vocab, (pick(*prompt_range),), generator=g).tolist(), pick(*new_range))
        for _ in range(n)
    ]


def run_static(model, work, batch_size):
    """Take requests in order, batch_size at a time; each batch runs to its longest request."""
    outputs, latencies, row_steps = [], [], 0
    t0 = time.perf_counter()
    for i in range(0, len(work), batch_size):
        chunk = work[i : i + batch_size]
        longest = max(n for _, n in chunk)
        out = generate_batch(model, [p for p, _ in chunk], max_new_tokens=longest)
        outputs += [o[len(p) : len(p) + n] for o, (p, n) in zip(out, chunk)]  # drop the extra
        latencies += [time.perf_counter() - t0] * len(chunk)
        row_steps += longest * len(chunk)
    seconds = time.perf_counter() - t0
    useful = sum(n for _, n in work)
    return outputs, seconds, {"seats": useful / row_steps, "latencies": latencies, "prefill_s": None}


def run_continuous(model, work, batch_size):
    longest = max(len(p) + n - 1 for p, n in work)
    sched = Scheduler(model, max_batch_size=batch_size, max_seq_len=longest)
    spent = {"prefill_s": 0.0, "decode_steps": 0}
    prefill, decode = sched._prefill, sched._decode

    def timed_prefill(slot, request):  # both calls end by reading a result back, so they
        t = time.perf_counter()        # already wait for the GPU and need no extra sync
        token = prefill(slot, request)
        spent["prefill_s"] += time.perf_counter() - t
        return token

    def counted_decode():
        spent["decode_steps"] += 1
        return decode()

    sched._prefill, sched._decode = timed_prefill, counted_decode
    t0 = time.perf_counter()
    for i, (p, n) in enumerate(work):
        sched.add_request(Request(i, p, max_new_tokens=n))
    finished, latencies = [], []
    while sched.has_work():
        done = sched.step()
        finished += done
        latencies += [time.perf_counter() - t0] * len(done)
    seconds = time.perf_counter() - t0
    outputs = [r.output_ids for r in sorted(finished, key=lambda r: r.request_id)]
    useful = sum(n for _, n in work)
    row_steps = len(work) + spent["decode_steps"] * batch_size  # each prefill makes 1 token
    return outputs, seconds, {"seats": useful / row_steps, "latencies": latencies,
                              "prefill_s": spent["prefill_s"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--modes", nargs="+", choices=["static", "continuous"], default=["static", "continuous"])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--prompt-len", type=int, nargs=2, default=[16, 128], metavar=("MIN", "MAX"))
    p.add_argument("--new-tokens", type=int, nargs=2, default=[8, 128], metavar=("MIN", "MAX"))
    p.add_argument("--dtype", choices=list(DTYPES), default="fp16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--note", default="", help="free text saved with the row")
    a = p.parse_args()
    if a.device == "cpu" and a.dtype == "fp16":
        print("fp16 on CPU is slow/unsupported for some ops; switching to fp32")
        a.dtype = "fp32"

    model, _ = load_models(a.model, "cached", DTYPES[a.dtype], a.device)
    work = make_workload(a.requests, a.prompt_len, a.new_tokens, vocab=model.config.vocab_size)
    useful = sum(n for _, n in work)
    run = {"static": run_static, "continuous": run_continuous}
    cuda = a.device.startswith("cuda")
    warm = [(p, 8) for p, _ in work[:8]]
    for mode in a.modes:
        run[mode](model, warm, 4)  # CUDA kernels, allocator

    table = [f"{'mode':<11}{'batch':>6}{'tok/s':>9}{'seconds':>9}{'seats':>7}{'prefill':>9}{'mean lat':>10}"]
    for b in a.batch_sizes:
        for mode in a.modes:
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            sync(a.device)
            outputs, seconds, info = run[mode](model, work, b)
            assert [len(o) for o in outputs] == [n for _, n in work], "wrong output lengths"
            lat, pre = sum(info["latencies"]) / len(work), info["prefill_s"]
            append_row({
                "kind": "batching", "mode": mode, "batch_size": b, "model": a.model, "dtype": a.dtype,
                "device": device_name(a.device), "requests": a.requests, "prompt_len": a.prompt_len,
                "new_tokens_range": a.new_tokens, "new_tokens": useful,
                "seconds": round(seconds, 3), "tok_per_s": round(useful / seconds, 1),
                "seats_used": round(info["seats"], 3), "prefill_s": None if pre is None else round(pre, 3),
                "mean_latency_s": round(lat, 3),
                "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1) if cuda else None,
                "note": a.note,
            })
            table.append(f"{mode:<11}{b:>6}{useful / seconds:>9.1f}{seconds:>9.1f}{info['seats']:>7.0%}"
                         f"{'-' if pre is None else f'{pre:.1f}s':>9}{lat:>9.1f}s")
    print(f"\n{a.requests} requests, {useful} new tokens, {device_name(a.device)}, {a.dtype}")
    print("\n".join(table))


if __name__ == "__main__":
    main()
