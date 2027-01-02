"""Plot tokens/s vs number of new tokens from results/bench.jsonl -> results/generate.png

    python bench/plot.py                # all rows
    python bench/plot.py --device "Tesla T4"
"""

import argparse
import json
import pathlib
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench.common import RESULTS  # noqa: E402


def main():
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser()
    p.add_argument("--device", default=None, help="only rows from this device")
    p.add_argument("--out", default=str(RESULTS.parent / "generate.png"))
    a = p.parse_args()

    rows = [json.loads(l) for l in RESULTS.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("kind") == "generate" and (a.device is None or r["device"] == a.device)]
    if not rows:
        raise SystemExit("no generate rows in results/bench.jsonl yet")

    series = defaultdict(dict)  # label -> {new_tokens: tok/s}, latest row wins
    for r in rows:
        label = f'{r["impl"]} {r["dtype"]}' + ("" if r["quant"] == "none" else f' {r["quant"]}')
        if r.get("kernel") == "triton":
            label += " triton"
        if r.get("attn"):
            label += f' {r["attn"]}'

        series[label][r["new_tokens"]] = r["tok_per_s"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, pts in sorted(series.items()):
        xs = sorted(pts)
        ax.plot(xs, [pts[x] for x in xs], marker="o", label=label)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("new tokens generated")
    ax.set_ylabel("tokens / second")
    ax.set_title("Nukvah decode throughput" + (f" ({a.device})" if a.device else ""))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
