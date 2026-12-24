"""llm-d's default scheduler against load-only routing on the two real GPUs.

    python3 -m experiments.analyze_routing [RESULTS_DIR]   # default results/routing_gpu

Reads the runs that experiments/llmd/routing_run.sh produced
(results/routing_gpu/results.jsonl, one CSV of requests and one TSV of queue
samples per run) and writes

    results/routing_gpu/summary.md       tables: two-replica comparison, one-replica load sweep
    results/figures/routing_real.png     the comparison, one dot per run

Latency numbers leave out the first 10% of each run, like the load generator's
own summary. The queue samples are read through experiments/polls.py: an earlier
version of the script saved the waiting counts doubled, and they are shown as they
really were. The cached-token share comes from vLLM: per request when the
server reports it, otherwise from its /metrics counters for the whole run.
"""

from __future__ import annotations

import statistics
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from experiments.polls import NOTE, read_polls
from experiments.validate_sim import RealRun, Stats, load_runs, measured

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "routing_gpu"
FIGS = ROOT / "results" / "figures"
ARMS = {"llmd": ("llm-d default", "#257de0"), "loadonly": ("load-only", "#f47230")}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def queue(tag: str) -> tuple[float, float, int, bool]:
    """Mean of requests waiting, mean running and the most waiting, summed over replicas,
    and whether the file held doubled waiting counts (experiments/polls.py halves them)."""
    path = RUNS / f"queue_{tag}.tsv"
    if not path.exists():
        return (float("nan"), float("nan"), 0, False)
    waiting: dict[str, float] = defaultdict(float)
    running: dict[str, float] = defaultdict(float)
    polls = read_polls(path, waiting=2)
    for parts, count in polls.rows:
        second = parts[0].split(".")[0]  # samples of one sweep share a second
        waiting[second] += count
        running[second] += float(parts[3])
    if not waiting:
        return (float("nan"), float("nan"), 0, False)
    return (statistics.fmean(waiting.values()), statistics.fmean(running.values()),
            int(max(waiting.values())), polls.doubled)


def spread(xs: list[float], fmt: str) -> str:
    if len(xs) == 1:
        return format(xs[0], fmt)
    return f"{format(statistics.fmean(xs), fmt)} ({format(min(xs), fmt)} to {format(max(xs), fmt)})"


def arrived(r: RealRun) -> float:
    """Requests per second that actually arrived: with a given seed the Poisson gaps add up
    to more or less than the setting's 120 s."""
    return len(r.rows) / max(row.scheduled for row in r.rows)


def summary(runs: list[RealRun], stats: dict[str, Stats]) -> str:
    out = ["# Routing on the real testbed", "",
           "Two g6e.xlarge machines (one L40S each), vLLM 0.34.0, Qwen/Qwen3.5-9B, llm-d's "
           "endpoint picker and Envoy on replica 0. Workload: 3,000-word prompts, half of each a "
           "prefix shared within one of 32 applications, 64 output tokens, Poisson arrivals. "
           "A run sends 120 requests times its rate setting; \"arrived\" is the rate at which "
           "they actually came, which depends on the seed. Produced by "
           "`python3 -m experiments.analyze_routing`.", ""]
    two = [r for r in runs if r.replicas == 2]
    if two:
        out += ["## Two replicas: llm-d's default scorers against load-only", "",
                "Mean over seeds, with the range in brackets.", "",
                "| req/s setting | arrived (req/s) | routing | runs | TTFT p50 (s) | TTFT p99 (s) "
                "| cached tokens |", "|---|---|---|---|---|---|---|"]
        for rate in sorted({r.rate for r in two}):
            for arm, (name, _) in ARMS.items():
                mine = [r for r in two if r.rate == rate and r.arm == arm]
                ss = [stats[r.tag] for r in mine]
                if ss:
                    out.append(f"| {rate:g} | {spread([arrived(r) for r in mine], '.1f')} | {name} | "
                               f"{len(ss)} | {spread([s.p50 for s in ss], '.3f')} | "
                               f"{spread([s.p99 for s in ss], '.3f')} | "
                               f"{spread([100 * s.hit_rate for s in ss], '.1f')}% |")
        out.append("")
    one = sorted((r for r in runs if r.replicas == 1), key=lambda r: r.rate)
    if one:
        queues = {r.tag: queue(r.tag) for r in one}
        out += ["## One replica: how much load it takes", ""]
        if any(doubled for *_, doubled in queues.values()):
            out += [NOTE + ".", ""]
        out += ["| req/s setting | arrived (req/s) | requests | TTFT p50 (s) | TTFT p99 (s) | "
                "cached tokens | waiting, mean | waiting, max | running, mean |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in one:
            s, (w, run, wmax, _) = stats[r.tag], queues[r.tag]
            q = f"{w:.1f} | {wmax} | {run:.1f}" if w == w else "n/a | n/a | n/a"  # NaN: no samples
            out.append(f"| {r.rate:g} | {arrived(r):.1f} | {s.n} | {s.p50:.3f} | {s.p99:.3f} | "
                       f"{s.hit_rate:.1%} | {q} |")
        out.append("")
    return "\n".join(out)


def figure(runs: list[RealRun], stats: dict[str, Stats]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    two = [r for r in runs if r.replicas == 2]
    if not two:
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": MUTED,
                         "axes.labelcolor": MUTED})
    rates = sorted({r.rate for r in two})
    panels: list[tuple[str, Callable[[Stats], float], str]] = [
        ("Cached prompt tokens (%)", lambda s: 100 * s.hit_rate, ".0f"),
        ("Median time to first token (s)", lambda s: s.p50, ".2f"),
        ("99th-percentile time to first token (s)", lambda s: s.p99, ".2f")]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.6))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.70, bottom=0.11, wspace=0.26)
    for ax, (title, get, fmt) in zip(axes, panels):
        for k, (arm, (_, colour)) in enumerate(ARMS.items()):
            for i, rate in enumerate(rates):
                ys = [get(stats[r.tag]) for r in two if r.rate == rate and r.arm == arm]
                if not ys:
                    continue
                x = i + (k - 0.5) * 0.36
                ax.scatter([x] * len(ys), ys, s=46, color=colour, alpha=0.55, zorder=3,
                           edgecolors="white", linewidths=1)
                mean = statistics.fmean(ys)
                ax.plot([x - 0.13, x + 0.13], [mean, mean], color=colour, linewidth=3, zorder=4)
                ax.annotate(format(mean, fmt), (x, max(ys)), xytext=(0, 7),
                            textcoords="offset points", ha="center", fontsize=11.5, color=INK)
        ax.set_xticks(range(len(rates)), [f"{r:g} req/s" for r in rates])
        ax.set_xlim(-0.6, len(rates) - 0.4)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_title(title, fontsize=12.5, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    fig.legend(handles=[Line2D([], [], color=c, linewidth=3, label=n) for n, c in ARMS.values()],
               loc="upper left", bbox_to_anchor=(0.045, 0.845), ncol=2, frameon=False)
    n = max(sum(1 for r in two if r.rate == rates[0] and r.arm == a) for a in ARMS)
    fig.text(0.05, 0.93, "llm-d's cache-aware routing against load-only, on two real GPUs",
             fontsize=19, fontweight="bold")
    fig.text(0.05, 0.875, f"Dots: one 120 s run each ({n} seeds). Bars and numbers: the mean. "
             "vLLM 0.34, Qwen3.5-9B, 2 L40S.", fontsize=11.5, color=MUTED)
    FIGS.mkdir(parents=True, exist_ok=True)
    suffix = "" if RUNS.name == "routing_gpu" else f"_{RUNS.name}"
    fig.savefig(FIGS / f"routing_real{suffix}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    global RUNS
    if len(sys.argv) > 1:
        RUNS = Path(sys.argv[1]).resolve()
    runs = load_runs(RUNS, None)
    if not runs:
        raise SystemExit(f"no finished runs in {RUNS / 'results.jsonl'}")
    stats = {r.tag: measured(r) for r in runs}
    text = summary(runs, stats)
    (RUNS / "summary.md").write_text(text)
    print(text)
    figure(runs, stats)


if __name__ == "__main__":
    main()
