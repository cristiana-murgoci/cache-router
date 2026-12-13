"""The real scale-out from one replica to two: what users saw while replica 1 started.

    python3 -m experiments.analyze_demo

Reads what experiments/llmd/autoscale_demo.sh saved in results/autoscale_gpu/
for every run: events_<run>.json (when the autoscaler fired and when replica 1
answered), timeline_<run>.tsv (replica 0's queue every few seconds) and
demo_<run>.csv (every request, with its time to first token). Writes

    results/autoscale_gpu/summary.md
        (with a table of where replica 1's start-up time went, for every run
        whose vLLM log was saved as vllm_r1_<run>.log)
    results/figures/autoscale_real.png   TTFT of every request over time, per condition
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from experiments.validate_sim import percentile

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "autoscale_gpu"
FIGS = ROOT / "results" / "figures"
SLO_S = 1.0
NAMES = {"stock": "Stock vLLM", "shipped": "Shipped compile caches"}
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"


@dataclass(frozen=True)
class Demo:
    tag: str
    cond: str
    trigger: float | None  # seconds after the load started
    ready: float | None
    startup: float | None
    served: tuple[int, int]
    points: tuple[tuple[float, float], ...]  # (send time, TTFT) of answered requests
    failed: int
    max_waiting: int


def load() -> list[Demo]:
    out = []
    for path in sorted(RUNS.glob("events_*.json")):
        e = json.loads(path.read_text())
        tag = e["tag"]
        rows_path = RUNS / f"demo_{tag}.csv"
        if not rows_path.exists():
            continue
        points, failed = [], 0
        with rows_path.open() as f:
            for r in csv.DictReader(f):
                if r["status"] == "200" and r["ttft_s"]:
                    points.append((float(r["scheduled"]), float(r["ttft_s"])))
                else:
                    failed += 1
        waiting = 0
        timeline = RUNS / f"timeline_{tag}.tsv"
        if timeline.exists():
            for line in timeline.read_text().splitlines()[1:]:
                parts = line.split("\t")
                if len(parts) >= 2 and parts[1].strip():
                    waiting = max(waiting, int(float(parts[1])))
        out.append(Demo(tag, tag.rsplit("_", 1)[0], e.get("trigger_s"), e.get("ready_s"),
                        e.get("startup_s"), (int(e.get("served_r0", 0)), int(e.get("served_r1", 0))),
                        tuple(points), failed, waiting))
    return out


def recovered(d: Demo) -> float | None:
    """First send time after replica 1 joined from which a 20 s window meets the SLO at p90."""
    if d.ready is None:
        return None
    t = d.ready
    last = max(p[0] for p in d.points)
    while t < last:
        window = [y for x, y in d.points if t <= x < t + 20]
        if window and percentile(window, 90) <= SLO_S:
            return t
        t += 5
    return None


def summary(demos: list[Demo]) -> str:
    out = ["# Real scale-out from one replica to two", "",
           "Load steps up after 60 s; a threshold autoscaler watching replica 0 starts vLLM on "
           "replica 1 and adds it to llm-d once it answers. Times are seconds after the load "
           f"started. \"Slow\" means time to first token above {SLO_S:g} s. Produced by "
           "`python3 -m experiments.analyze_demo`.", "",
           "| run | replica 1 | autoscaler fired | replica 1 ready | start-up (s) | "
           "back under the SLO | slow requests | failed | TTFT p50 (s) | TTFT p99 (s) | "
           "longest queue | served by replica 0 / 1 |", "|" + "---|" * 12]
    for d in demos:
        t = [y for _, y in d.points]
        slow = sum(1 for y in t if y > SLO_S)
        rec = recovered(d)

        def show(x: float | None) -> str:
            return "never" if x is None else f"{x:.0f}"
        out.append(f"| `{d.tag}` | {NAMES.get(d.cond, d.cond)} | {show(d.trigger)} | {show(d.ready)} | "
                   f"{show(d.startup)} | {show(rec)} | {slow} of {len(t)} ({slow / max(len(t), 1):.0%}) | "
                   f"{d.failed} | {percentile(t, 50):.2f} | {percentile(t, 99):.1f} | "
                   f"{d.max_waiting} | {d.served[0]} / {d.served[1]} |")
    return "\n".join(out) + "\n"


# Lines of vLLM's log that end a start-up stage, in order.
STAGES = (("API server set-up", "Initializing a V1 LLM engine"),
          ("load weights", "Model loading took"),
          ("compile and profile the model", "Available KV cache memory"),
          ("KV cache and CUDA graphs", "Graph capturing finished"),
          ("warm-up and HTTP server", "Application startup complete"))
STAMP = re.compile(r" (\d\d-\d\d \d\d:\d\d:\d\d) \[")


def stamp(text: str) -> datetime:
    """vLLM's log stamps have no year; any leap year will do for differences."""
    return datetime.strptime("2000-" + text, "%Y-%m-%d %H:%M:%S")


def stages(d: Demo) -> tuple[list[float], bool] | None:
    """Seconds replica 1 spent before its first log line and in each stage of STAGES,
    and whether FlashInfer's kernels were off. None without a complete saved log."""
    path = RUNS / f"vllm_r1_{d.tag}.log"
    if not path.exists() or d.startup is None:
        return None
    lines = path.read_text(errors="replace").splitlines()
    stamps = [(stamp(m.group(1)), line)
              for line in lines if (m := STAMP.search(line))]
    if not stamps:
        return None
    first, last = stamps[0][0], stamps[0][0]
    spent = []
    for _, marker in STAGES:
        if marker == "Application startup complete":
            # uvicorn's line has no time stamp: use the last stamped line before it.
            idx = next((i for i, line in enumerate(lines) if marker in line), None)
            if idx is None:
                return None
            before = [m.group(1) for line in lines[:idx] if (m := STAMP.search(line))]
            when = stamp(before[-1])
        else:
            hit = next((t for t, line in stamps if marker in line), None)
            if hit is None:
                return None
            when = hit
        spent.append((when - last).total_seconds())
        last = when
    before_log = d.startup - (last - first).total_seconds()
    off = any("FlashInfer kernels are disabled" in line for line in lines)
    return [before_log, *spent], off


def startup_table(demos: list[Demo]) -> str:
    rows, off = [], False
    for d in demos:
        st = stages(d)
        if st is None:
            continue
        off = off or st[1]
        rows.append(f"| `{d.tag}` | {NAMES.get(d.cond, d.cond)} | {d.startup:.0f} | "
                    + " | ".join(f"{x:.0f}" for x in st[0]) + " |")
    if not rows:
        return ""
    out = ["", "## Where replica 1's start-up time went", "",
           "Seconds, from replica 1's own vLLM log (whole seconds, so stages can be off by "
           "one). The first column is the time from the autoscaler's decision to vLLM's first "
           "log line plus the time until the health check noticed the server: starting the "
           "process over SSH and importing Python modules.", "",
           "| run | replica 1 | total | launch and imports | "
           + " | ".join(name for name, _ in STAGES) + " |", "|" + "---|" * (4 + len(STAGES)),
           *rows]
    if off:
        out += ["", "In these runs vLLM ran without FlashInfer's sampling kernels (its log says "
                "they are disabled because no compiler is on the server's path), on every "
                "replica and in the routing runs too. The separate cold-start measurements "
                "ran with them, and there a stock start also compiles those kernels, so the "
                "stock start-up here is shorter than in that breakdown."]
    return "\n".join(out) + "\n"


def figure(demos: list[Demo]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    firsts: dict[str, Demo] = {}
    for d in demos:
        firsts.setdefault(d.cond, d)
    shown = [firsts[c] for c in NAMES if c in firsts] or list(firsts.values())
    if not shown:
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": MUTED})
    fig, axes = plt.subplots(len(shown), 1, figsize=(12.8, 3.1 * len(shown) + 1.6), sharex=True,
                             sharey=True, squeeze=False)
    height = 3.1 * len(shown) + 1.6
    fig.subplots_adjust(left=0.08, right=0.97, top=1 - 1.25 / height, bottom=0.75 / height,
                        hspace=0.28)
    top = max(y for d in shown for _, y in d.points) * 1.6
    low = min(y for d in shown for _, y in d.points) * 0.8
    for ax, d in zip(axes[:, 0], shown):
        ax.scatter([x for x, _ in d.points], [y for _, y in d.points], s=7, color=BLUE,
                   alpha=0.55, linewidths=0, zorder=3)
        ax.axhline(SLO_S, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        if d.trigger is not None:
            end = d.ready if d.ready is not None else max(x for x, _ in d.points)
            ax.axvspan(d.trigger, end, color=ORANGE, alpha=0.13, zorder=1, linewidth=0)
            note = (f"replica 1 starting: {d.startup:.0f} s" if d.startup is not None
                    else "replica 1 never became ready")
            ax.text(d.trigger + 3, top * 0.75, note, color=INK, fontsize=11.5, va="top")
        ax.set_yscale("log")
        ax.set_ylim(low, top)
        ax.set_yticks([t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if low <= t <= top])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(NAMES.get(d.cond, d.cond), fontsize=13.5, color=INK, loc="left",
                     fontweight="bold")
        ax.grid(True, color=GRID, which="major")
        ax.set_axisbelow(True)
        ax.set_ylabel("Time to first token (s)")
    axes[0, 0].text(axes[0, 0].get_xlim()[1], SLO_S * 1.12, f"{SLO_S:g} s target", ha="right",
                    color=MUTED, fontsize=11)
    axes[-1, 0].set_xlabel("Seconds since the load started (it steps up at 60 s)")
    fig.text(0.03, 1 - 0.50 / height, "A real scale-out: what requests saw while the second "
             "replica started", fontsize=19, fontweight="bold")
    fig.text(0.03, 1 - 0.88 / height, "One dot per request. llm-d in front of vLLM 0.34 with "
             "Qwen3.5-9B on L40S GPUs; the fleet grows from one replica to two.",
             fontsize=11.5, color=MUTED)
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "autoscale_real.png", dpi=200)
    plt.close(fig)


def main() -> None:
    demos = load()
    if not demos:
        raise SystemExit(f"no finished scale-out runs in {RUNS}")
    text = summary(demos) + startup_table(demos)
    (RUNS / "summary.md").write_text(text)
    print(text)
    figure(demos)
    assert all(math.isfinite(y) for d in demos for _, y in d.points)


if __name__ == "__main__":
    main()
