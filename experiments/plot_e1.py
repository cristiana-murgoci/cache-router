"""Midterm figure from results/e1.csv: hit rate and TTFT p99 vs sharing ratio.

    python3 -m experiments.plot_e1 [rate]      # default rate 2.0 req/s

Writes report/figures/e1_rate<rate>.pdf and .png. Bars are means over seeds,
error bars are one sample standard deviation.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
POLICIES = [  # (csv name, label, colour: Okabe-Ito, colour-blind safe)
    ("round-robin", "Round-robin", "#999999"),
    ("least-loaded", "Least-loaded", "#56B4E9"),
    ("consistent-hash", "Consistent hash", "#E69F00"),
    ("prefix-aware", "Prefix-aware (α=1)", "#009E73"),
]


def main(rate: float) -> None:
    with (ROOT / "results" / "e1.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if float(r["rate"]) == rate]
    if not rows:
        raise SystemExit(f"no E1 rows at rate {rate}; run experiments.run e1 first")
    sharings = sorted({float(r["sharing"]) for r in rows})
    n_seeds = rows[0]["n_seeds"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    panels = [("hit_rate", "Prefix-cache hit rate"), ("ttft_p99", "TTFT p99 (s)")]
    width = 0.8 / len(POLICIES)
    for ax, (metric, ylabel) in zip(axes, panels):
        for i, (name, label, colour) in enumerate(POLICIES):
            by_r = {float(r["sharing"]): r for r in rows if r["policy"] == name}
            xs = [j + (i - (len(POLICIES) - 1) / 2) * width for j in range(len(sharings))]
            ax.bar(xs, [float(by_r[s][f"{metric}_mean"]) for s in sharings], width * 0.92,
                   yerr=[float(by_r[s][f"{metric}_std"]) for s in sharings],
                   color=colour, label=label, capsize=1.5,
                   error_kw={"elinewidth": 0.7})
        ax.set_xticks(range(len(sharings)), [f"{s:.2f}" for s in sharings])
        ax.set_xlabel("Prefix sharing ratio")
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(f"Simulator (uncalibrated), 2 replicas, {rate:g} req/s, "
                 f"mean ± std over {n_seeds} seeds", fontsize=8)
    fig.tight_layout()
    out = ROOT / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"e1_rate{rate:g}.{ext}", dpi=200)
    print(f"wrote {out}/e1_rate{rate:g}.pdf and .png")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
