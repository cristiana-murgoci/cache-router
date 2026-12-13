"""Figures for the autoscaling experiment (results/autoscale.csv, results/autoscale_step.csv).

    python3 -m experiments.autoscale --plot                 # the first engine model
    python3 -m experiments.autoscale --plot --engine step   # the engine-step model

Writes results/figures/autoscale_cost.png, or autoscale_cost_step.png (and a
title-free copy in results/figures/bare/ for slides): for each cold-start time,
the fewest GPU-hours any autoscaler setting (threshold or predictive) needed to
keep at least 99% of requests within the latency target, next to the cheapest
fixed fleet that does the same.

For the engine-step model it also writes autoscale_tradeoff_step.png: every
setting as one point, cost against the share of late requests, so the comparison
does not hang on the 99% line.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures"
TARGET = 0.99

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b9bec7"
# (start-up time as written in the CSV, short label, what the start is), per engine model
STARTS = {
    "fcfs": (("402.0", "402 s start", "new machine"),
             ("255.0", "255 s start", "stock vLLM, model on disk"),
             ("61.0", "61 s start", "shipped caches")),
    "step": (("376.2", "376 s start", "stock vLLM"),
             ("215.5", "215 s start", "shipped compile caches"),
             ("78.0", "78 s start", "+ local NVMe, background read")),
}


def read(engine: str) -> list[dict[str, str]]:
    name = "autoscale.csv" if engine == "fcfs" else f"autoscale_{engine}.csv"
    return list(csv.DictReader((ROOT / "results" / name).open()))


def cheapest(rows: list[dict[str, str]], policy: str, startup: str | None) -> dict[str, str] | None:
    """Cheapest configuration of `policy` ("autoscaler" = threshold or predictive)."""
    allowed = ("threshold", "predictive") if policy == "autoscaler" else (policy,)
    ok = [r for r in rows if r["policy"] in allowed
          and (startup is None or r["startup_s"] == startup)
          and float(r["slo_attainment_mean"]) >= TARGET]
    return min(ok, key=lambda r: float(r["gpu_hours_mean"])) if ok else None


def bars(engine: str = "fcfs") -> list[tuple[str, float, float, str, str]]:
    """(label, GPU-hours mean, std, colour, setting) per bar, top to bottom."""
    rows = read(engine)
    out = []
    static = cheapest(rows, "static", None)
    if static is not None:
        out.append(("Fixed fleet, no autoscaling", float(static["gpu_hours_mean"]),
                    float(static["gpu_hours_std"]), GREY, static["param"]))
    for startup, short, note in STARTS[engine]:
        label = f"Autoscaler, {short}\n({note})"
        best = cheapest(rows, "autoscaler", startup)
        if best is not None:
            out.append((label, float(best["gpu_hours_mean"]), float(best["gpu_hours_std"]), BLUE,
                        f'{best["policy"]} {best["param"]}'))
    return out


def draw(bare: bool, engine: str = "fcfs") -> Path:
    data = bars(engine)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 21 if bare else 15,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": MUTED})
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.40, right=0.96, top=0.96 if bare else 0.80, bottom=0.13)
    y = list(range(len(data)))[::-1]
    vals = [d[1] for d in data]
    ax.barh(y, vals, xerr=[d[2] for d in data], color=[d[3] for d in data], height=0.58,
            edgecolor="white", linewidth=2, error_kw={"ecolor": MUTED, "capsize": 4})
    ax.set_yticks(y, [d[0] for d in data])
    ax.tick_params(axis="y", length=0, pad=10)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    top = max(vals)
    for yy, (_, v, sd, _, _) in zip(y, data):
        ax.text(v + sd + top * 0.015, yy, f"{v:.1f}", va="center", fontweight="bold")
    ax.set_xlim(0, top * 1.2)
    ax.set_xlabel("GPU-hours to keep 99% of requests under 1 s")
    if not bare:
        fig.text(0.04, 0.94, "What a faster cold start saves an autoscaler", fontsize=22,
                 fontweight="bold")
        fig.text(0.04, 0.87, ("Simulation calibrated on the L40S testbed" if engine == "fcfs" else
                              "Engine-step simulator checked against the L40S testbed")
                 + "; two-hour compressed day; mean ± sd over 3 seeds.", fontsize=13.5,
                 color=MUTED)
    name = "autoscale_cost.png" if engine == "fcfs" else f"autoscale_cost_{engine}.png"
    path = (OUT / "bare" if bare else OUT) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The points no other point beats on both cost and late share, by rising cost."""
    best, out = float("inf"), []
    for cost, late in sorted(points):
        if late < best:
            best = late
            out.append((cost, late))
    return out


def tradeoff(engine: str) -> Path:
    """Every setting as a point: GPU-hours against the share of late requests."""
    rows = read(engine)

    def points(policy: str, startup: str | None) -> list[tuple[float, float]]:
        return [(float(r["gpu_hours_mean"]), 100 * (1 - float(r["slo_attainment_mean"])))
                for r in rows if r["policy"] == policy
                and (startup is None or r["startup_s"] == startup)]

    fixed = sorted(points("static", None))
    names = {float(r["gpu_hours_mean"]): r["param"].replace("n=", "")
             for r in rows if r["policy"] == "static"}
    floor = 0.1
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.70, bottom=0.11, wspace=0.07)
    for ax, (startup, title, note) in zip(axes, STARTS[engine]):
        ax.set_yscale("log")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(100 * (1 - TARGET), color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.plot([c for c, _ in fixed], [max(v, floor) for _, v in fixed], color=GREY,
                linewidth=2, marker="o", markersize=9, markeredgecolor="white",
                markeredgewidth=1.5, zorder=2)
        for cost, late in fixed:
            # The labels go on the side of the curve the autoscaler points leave free.
            below = startup != STARTS[engine][-1][0]
            ax.annotate(names[cost], (cost, max(late, floor)),
                        xytext=(-8, -8) if below else (7, 6), textcoords="offset points",
                        ha="right" if below else "left", va="top" if below else "bottom",
                        color=MUTED, fontsize=11)
        for policy, colour in (("threshold", ORANGE), ("predictive", BLUE)):
            pts = points(policy, startup)
            ax.scatter([c for c, _ in pts], [max(v, floor) for _, v in pts], s=46, color=colour,
                       alpha=0.35, edgecolor="none", zorder=3)
            best = front(pts)
            ax.plot([c for c, _ in best], [max(v, floor) for _, v in best], color=colour,
                    linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=4)
        ax.set_title(f"{title}\n", fontsize=15, fontweight="bold", color=INK, loc="left")
        ax.text(0, 1.025, note, transform=ax.transAxes, fontsize=12, color=MUTED)
        ax.set_xlabel("GPU-hours for the two-hour day")
    axes[0].set_ylabel("Requests later than 1 s (%), log scale")
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[2].text(0.99, 100 * (1 - TARGET) * 1.08, "target: 1% late", ha="right", va="bottom",
                 transform=axes[2].get_yaxis_transform(), fontsize=11, color=INK)
    fig.text(0.07, 0.94, "Cost against late requests, for every autoscaler setting", fontsize=21,
             fontweight="bold", color=INK)
    fig.text(0.07, 0.885, "Engine-step simulator checked against the L40S testbed; two-hour "
             "compressed day; each point is one setting, mean of 3 seeds. Lower left is better.",
             fontsize=12.5, color=MUTED)
    handles = [Line2D([], [], color=GREY, marker="o", linewidth=2, markersize=9,
                          markeredgecolor="white", label="fixed fleet (number of replicas)"),
               Line2D([], [], color=ORANGE, marker="o", linewidth=2, markersize=8,
                          markeredgecolor="white", label="threshold rule"),
               Line2D([], [], color=BLUE, marker="o", linewidth=2, markersize=8,
                          markeredgecolor="white", label="predictive rule"),
               Line2D([], [], color=MUTED, marker="o", linewidth=0, markersize=7, alpha=0.35,
                          label="faint: settings that another setting beats")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.062, 0.865), ncol=4,
               frameon=False, fontsize=12.5, handletextpad=0.5, columnspacing=2.0)
    path = OUT / f"autoscale_tradeoff_{engine}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main(engine: str = "fcfs") -> None:
    for bare in (False, True):
        print(draw(bare, engine).relative_to(ROOT))
    if engine != "fcfs":
        print(tradeoff(engine).relative_to(ROOT))
    for label, v, sd, _, setting in bars(engine):
        print(f"  {label.replace(chr(10), ' '):55s} {v:6.2f} ± {sd:.2f}   ({setting})")


if __name__ == "__main__":
    main()
