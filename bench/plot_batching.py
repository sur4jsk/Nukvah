"""Plot static vs continuous batching from results/bench.jsonl -> docs/img/w4-batching-t4.png

    python bench/plot_batching.py --device "Tesla T4"
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench.common import RESULTS, ROOT  # noqa: E402

COLORS = {"continuous": "#257de0", "static": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser()
    p.add_argument("--device", default="Tesla T4")
    p.add_argument("--out", default=str(ROOT / "docs" / "img" / "w4-batching-t4.png"))
    a = p.parse_args()

    rows = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
    data = {}  # (mode, batch size) -> row, latest wins
    for r in rows:
        if r.get("kind") == "batching" and r["device"] == a.device:
            data[r["mode"], r["batch_size"]] = r
    if not data:
        raise SystemExit(f"no batching rows for {a.device} in results/bench.jsonl yet")
    sizes = sorted({b for _, b in data})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor="white")
    panels = [("tok_per_s", "Throughput (tokens / second)", "{:.0f}"),
              ("mean_latency_s", "Mean time until a request is returned (seconds)", "{:.1f}")]
    for ax, (key, title, fmt) in zip(axes, panels):
        for mode, color in COLORS.items():
            xs = [i for i, b in enumerate(sizes) if (mode, b) in data]
            ys = [data[mode, sizes[i]][key] for i in xs]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=mode)
        i = sizes.index(8) if 8 in sizes else len(sizes) - 1  # label one point per line
        pair = sorted((data[m, sizes[i]][key], m) for m in COLORS if (m, sizes[i]) in data)
        for (y, _), dy, va in zip(pair, (-10, 10), ("top", "bottom")):
            ax.annotate(fmt.format(y), (i, y), xytext=(0, dy), textcoords="offset points",
                        ha="center", va=va, color=INK, fontsize=10)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xticks(range(len(sizes)), sizes)
        ax.set_xlabel("batch size (slots)", color=MUTED)
        ax.set_ylim(bottom=0)
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.legend(frameon=False, labelcolor=INK)
    r = next(iter(data.values()))
    fig.text(0.01, 0.01, f'{r["requests"]} requests, {r["new_tokens"]} new tokens, {a.device}, {r["dtype"]}',
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
