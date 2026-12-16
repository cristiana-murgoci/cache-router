"""Figures for the paper (paper/paper.tex), drawn from the saved results.

    python3 -m experiments.make_paper_figures

Writes vector PDFs sized for a two-column ACM page into paper/figures/:

    coldstart.pdf    where a new replica's start-up time goes, per condition
    scaleout.pdf     the real scale-out from one replica to two, stock against shipped caches
    validation.pdf   simulated against measured time to first token, both engine models
    tradeoff.pdf     autoscaling: GPU-hours against late requests, per start-up time

Every number comes from files in results/; nothing is simulated or measured here.
"""

from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from experiments import analyze_coldstart as cs  # noqa: E402
from experiments import analyze_demo as demo  # noqa: E402
from experiments.plot_autoscale import STARTS, front  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
COLUMN, PAGE = 3.25, 6.75  # inches, ICML two-column layout

INK, MUTED, GRID = "#191919", "#5c5c5c", "#e4e4e4"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b9bec7"


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
        "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "text.color": INK, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "pdf.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save(fig: Figure, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    return path


# --- cold start -------------------------------------------------------------------------

SHORT = {
    "stock_cold": "Stock vLLM",
    "shipped_cold": "Shipped compile caches",
    "shipped_cold_prefetch": "+ background weight read",
    "shipped_cold_nvme": "+ model on local NVMe",
    "shipped_cold_nvme_prefetch": "+ local NVMe, background read",
    "stock_warm": "Stock vLLM",
    "shipped_warm": "Shipped compile caches",
    "plan_apply": "+ saved start-up plan",
    "shipped_warm_eager": "+ no compile, no CUDA graphs",
}
COLD_ROWS = ["stock_cold", "shipped_cold", "shipped_cold_prefetch", "shipped_cold_nvme",
             "shipped_cold_nvme_prefetch"]
WARM_ROWS = ["stock_warm", "shipped_warm", "plan_apply", "shipped_warm_eager"]


def coldstart() -> Path:
    runs = [r for r in cs.load() if r.downloaded_s == 0]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.75))
    y = 0.0
    ys: dict[str, float] = {}
    headings: list[tuple[str, float]] = []
    for title, rows in (("Page cache emptied (files read from disk)", COLD_ROWS),
                        ("Files already in memory (restart)", WARM_ROWS)):
        if ys:
            y -= 0.55
        headings.append((title, y))
        y -= 0.95
        for c in rows:
            if any(r.condition == c for r in runs):
                ys[c] = y
                y -= 1.0
    for c, yy in ys.items():
        rs = [r for r in runs if r.condition == c]
        left = 0.0
        for _, idx, colour in cs.GROUPS:
            width = statistics.mean(sum(r.stages[i] for i in idx) for r in rs)
            ax.barh(yy, width, left=left, color=colour, height=0.68, edgecolor="white",
                    linewidth=0.6)
            left += width
        total = statistics.mean(r.ready_s for r in rs)
        ax.text(total + 4, yy, f"{total:.0f} s", va="center", fontsize=7.5, fontweight="bold")
    for title, at in headings:
        ax.text(-3, at, title, va="center", ha="left", fontsize=7.5, color=MUTED,
                fontstyle="italic")
    ax.set_yticks(list(ys.values()), [SHORT[c] for c in ys])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 420)
    ax.set_ylim(y + 0.45, 0.6)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Seconds from launch until the replica answers")
    names = ["API server start", "Engine process start", "Load weights",
             "Profile run, JIT compilation", "CUDA graph capture", "Finish"]
    ax.legend(handles=[Patch(facecolor=col, label=n) for n, (_, _, col) in zip(names, cs.GROUPS)],
              loc="upper center", bbox_to_anchor=(0.36, 1.21), ncol=3, frameon=False,
              handlelength=1.0, handletextpad=0.4, columnspacing=0.9)
    return save(fig, "coldstart.pdf")


# --- real scale-out ---------------------------------------------------------------------

def scaleout() -> Path:
    """The real scale-outs in results/scaleout_real (replica 1's machine really stopped and
    started). One run per condition: the run with the median share of slow requests among
    that condition's five (demo.representative); the run's tag is on its panel."""
    demos = demo.load(demo.RUNS)
    shown = [r for c in ("stock", "shipped", "best") if (r := demo.representative(demos, c))]
    if not shown:
        raise SystemExit(f"no scale-out runs in {demo.RUNS}")
    fig, axes = plt.subplots(len(shown), 1, figsize=(COLUMN, 1.3 * len(shown) + 0.45),
                             sharex=True, sharey=True, squeeze=False)
    top = max(y for d in shown for _, y in d.points) * 1.5
    low = min(y for d in shown for _, y in d.points) * 0.8
    for ax, d in zip(axes[:, 0], shown):
        ax.scatter([x for x, _ in d.points], [y for _, y in d.points], s=1.2, color=BLUE,
                   alpha=0.6, linewidths=0, zorder=3, rasterized=True)
        ax.axhline(demo.SLO_S, color=INK, linewidth=0.6, linestyle=(0, (3, 2)), zorder=2)
        note = d.tag
        joined = demo.joined(d)
        if d.trigger is not None and joined is not None and d.startup is not None:
            ax.axvspan(d.trigger, joined, color=ORANGE, alpha=0.15, zorder=1, linewidth=0)
            note = f"{d.tag}: replica 1 healthy {d.startup:.0f} s after the decision (shaded)"
        ax.set_yscale("log")
        ax.set_ylim(low, top)
        ax.set_yticks([t for t in (0.1, 0.3, 1, 3, 10, 30) if low <= t <= top])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(demo.NAMES[d.cond], loc="left", fontweight="bold", pad=10)
        ax.text(0, 1.015, note, transform=ax.transAxes, va="bottom", fontsize=7, color=MUTED)
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_ylabel("TTFT (s)")
    axes[-1, 0].set_xlabel("Seconds since the load started (it steps up at 60 s)")
    fig.subplots_adjust(hspace=0.55)
    return save(fig, "scaleout.pdf")


def scaleout_compact() -> Path:
    """The same runs as scaleout(), compact enough for the 6-page report: three short
    panels, one line of text each, one shared y label."""
    demos = demo.load(demo.RUNS)
    shown = [r for c in ("stock", "shipped", "best") if (r := demo.representative(demos, c))]
    if not shown:
        raise SystemExit(f"no scale-out runs in {demo.RUNS}")
    fig, axes = plt.subplots(len(shown), 1, figsize=(COLUMN, 0.52 * len(shown) + 0.40),
                             sharex=True, sharey=True, squeeze=False)
    top = max(y for d in shown for _, y in d.points) * 1.6
    low = min(y for d in shown for _, y in d.points) * 0.8
    for ax, d in zip(axes[:, 0], shown):
        ax.scatter([x for x, _ in d.points], [y for _, y in d.points], s=0.8, color=BLUE,
                   alpha=0.6, linewidths=0, zorder=3, rasterized=True)
        ax.axhline(demo.SLO_S, color=INK, linewidth=0.5, linestyle=(0, (3, 2)), zorder=2)
        joined = demo.joined(d)
        short = {"stock": "Stock vLLM", "shipped": "Shipped caches", "best": "Best start"}[d.cond]
        text = short
        if d.trigger is not None and joined is not None and d.startup is not None:
            ax.axvspan(d.trigger, joined, color=ORANGE, alpha=0.15, zorder=1, linewidth=0)
            text += f": replica 1 healthy {d.startup:.0f} s after the decision (shaded)"
        ax.set_title(text, loc="left", fontsize=6.5, pad=2)
        ax.set_yscale("log")
        ax.set_ylim(low, top)
        ax.set_yticks([t for t in (0.3, 1, 3, 10) if low <= t <= top])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=6.5)
        ax.grid(True, color=GRID, linewidth=0.4)
        ax.set_axisbelow(True)
    fig.supylabel("TTFT (s), log scale", fontsize=7, x=0.02)
    axes[-1, 0].set_xlabel("Seconds since the load started (it steps up at 60 s)", fontsize=7)
    fig.subplots_adjust(hspace=0.42)
    return save(fig, "scaleout_compact.pdf")


# --- simulator validation ---------------------------------------------------------------

ROW = re.compile(r"^\| `(?P<tag>[^`]+)`(?P<fit> \(fitted\))? \| (?P<setup>[^|]+) \| [^|]+ \| [^|]+ \| "
                 r"(?P<p50r>[\d.]+) \| (?P<p50s>[\d.]+) \| [^|]+ \| (?P<p99r>[\d.]+) \| "
                 r"(?P<p99s>[\d.]+) \|")


def validation_rows(heading: str) -> list[dict[str, str]]:
    text = (ROOT / "results" / "sim_validation.md").read_text()
    part = text.split(f"## {heading}", 1)[1].split("\n## ", 1)[0]
    rows = [m.groupdict() for line in part.splitlines() if (m := ROW.match(line))]
    if not rows:
        raise SystemExit(f"no rows under '{heading}' in results/sim_validation.md")
    return rows


def validation() -> Path:
    panels = (("One prefill at a time", validation_rows("One prefill at a time")),
              ("Engine steps (this paper)", validation_rows("Engine-step model")))
    colours = {"1 replica": BLUE, "2 replicas, llm-d": ORANGE, "2 replicas, load-only": AQUA}
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.95), sharex=True, sharey=True)
    lo, hi = 0.12, 60
    for ax, (title, rows) in zip(axes, panels):
        ax.fill_between([lo, hi], [lo / 1.2, hi / 1.2], [lo * 1.2, hi * 1.2], color=GRID,
                        linewidth=0, zorder=1)
        ax.plot([lo, hi], [lo, hi], color=INK, linewidth=0.6, zorder=2)
        for r in rows:
            colour = colours.get(r["setup"].strip(), GREY)
            for real, sim, marker in ((r["p50r"], r["p50s"], "o"), (r["p99r"], r["p99s"], "^")):
                ax.scatter(float(real), float(sim), s=11, marker=marker, zorder=3,
                           facecolor="white" if r["fit"] else colour, edgecolor=colour,
                           linewidth=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        ax.set_title(title, loc="left", fontweight="bold", pad=2)
        ax.set_xlabel("Measured TTFT (s)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Simulated TTFT (s)")
    handles = [Line2D([], [], color=c, marker="o", linestyle="", markersize=3.5, label=k)
               for k, c in colours.items()]
    handles += [Line2D([], [], color=MUTED, marker="o", linestyle="", markersize=3.5,
                       label="median"),
                Line2D([], [], color=MUTED, marker="^", linestyle="", markersize=3.5,
                       label="99th pct."),
                Line2D([], [], color=MUTED, marker="o", markerfacecolor="white",
                       linestyle="", markersize=3.5, label="hollow: fitted")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3,
               frameon=False, handletextpad=0.2, columnspacing=0.8)
    fig.subplots_adjust(wspace=0.12)
    return save(fig, "validation.pdf")


# --- autoscaling trade-off --------------------------------------------------------------

def tradeoff() -> Path:
    rows = list(csv.DictReader((ROOT / "results" / "autoscale_step.csv").open()))

    def points(policy: str, startup: str | None) -> list[tuple[float, float]]:
        return [(float(r["gpu_hours_mean"]), 100 * (1 - float(r["slo_attainment_mean"])))
                for r in rows if r["policy"] == policy
                and (startup is None or r["startup_s"] == startup)]

    fixed = sorted(points("static", None))
    names = {float(r["gpu_hours_mean"]): r["param"].replace("n=", "")
             for r in rows if r["policy"] == "static"}
    floor = 0.1
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.9), sharex=True, sharey=True)
    for i, (ax, (startup, title, note)) in enumerate(zip(axes, STARTS["step"])):
        ax.set_yscale("log")
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color=INK, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.plot([c for c, _ in fixed], [max(v, floor) for _, v in fixed], color=GREY,
                linewidth=1.2, marker="o", markersize=3.5, markeredgecolor="white",
                markeredgewidth=0.6, zorder=2)
        for cost, late in fixed if i == 0 else []:
            if late < 30:
                ax.annotate(names[cost], (cost, max(late, floor)), xytext=(-3, -3),
                            textcoords="offset points", ha="right", va="top", color=MUTED,
                            fontsize=7)
        for policy, colour in (("threshold", ORANGE), ("predictive", BLUE)):
            pts = points(policy, startup)
            ax.scatter([c for c, _ in pts], [max(v, floor) for _, v in pts], s=6, color=colour,
                       alpha=0.3, linewidths=0, zorder=3)
            best = front(pts)
            ax.plot([c for c, _ in best], [max(v, floor) for _, v in best], color=colour,
                    linewidth=1.2, marker="o", markersize=3, markeredgecolor="white",
                    markeredgewidth=0.5, zorder=4)
        ax.set_title(title, loc="left", fontweight="bold", pad=10)
        ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
        ax.set_xlabel("GPU-hours for the two-hour day")
        if i == 0:
            ax.set_ylabel("Requests with TTFT > 1 s (%)")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[-1].text(axes[-1].get_xlim()[1], 1.12, "target: 1%", ha="right", va="bottom",
                  fontsize=7, color=INK)
    handles = [Line2D([], [], color=GREY, marker="o", linewidth=1.2, markersize=3.5,
                      label="fixed fleet (replicas)"),
               Line2D([], [], color=ORANGE, marker="o", linewidth=1.2, markersize=3,
                      label="threshold rule"),
               Line2D([], [], color=BLUE, marker="o", linewidth=1.2, markersize=3,
                      label="predictive rule"),
               Line2D([], [], color=MUTED, marker="o", linewidth=0, markersize=3, alpha=0.4,
                      label="faint: dominated settings")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4,
               frameon=False)
    fig.subplots_adjust(wspace=0.08)
    return save(fig, "tradeoff.pdf")


TARGETS = (0.98, 0.985, 0.99)


def autoscale_table() -> Path:
    """GPU-hours of each rule's cheapest setting that meets each latency target."""
    rows = list(csv.DictReader((ROOT / "results" / "autoscale_step.csv").open()))

    def cheapest(policy: str, startup: str | None, target: float) -> float | None:
        costs = [float(r["gpu_hours_mean"]) for r in rows if r["policy"] == policy
                 and (startup is None or r["startup_s"] == startup)
                 and float(r["slo_attainment_mean"]) >= target]
        return min(costs) if costs else None

    fixed = [cheapest("static", None, t) for t in TARGETS]
    if None in fixed:
        raise SystemExit("no fixed fleet meets every target")
    head = " & ".join(f"{100 * t:g}\\%" for t in TARGETS)
    lines = ["\\begin{tabular}{@{}llrrr@{}}", "\\toprule",
             "& & \\multicolumn{3}{c}{GPU-hours when the target share is} \\\\",
             "\\cmidrule(l){3-5}", f"Start & Rule & {head} \\\\", "\\midrule",
             "--- & fixed fleet & " + " & ".join(f"{c:.1f}" for c in fixed if c) + " \\\\"]
    for startup, _, _ in STARTS["step"]:
        lines.append("\\midrule")
        for i, policy in enumerate(("predictive", "threshold")):
            cells = []
            for target, base in zip(TARGETS, fixed):
                cost = cheapest(policy, startup, target)
                if cost is None or base is None:
                    cells.append("---")
                    continue
                change = 100 * (cost / base - 1)
                sign = "$-$" if change < 0 else "+"
                cells.append(f"{cost:.1f} ({sign}{abs(change):.0f}\\%)")
            first = f"\\multirow{{2}}{{*}}{{{int(float(startup))}\\s}}" if i == 0 else ""
            lines.append(f"{first} & {policy} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "autoscale_table.tex"
    path.write_text("\n".join(lines))
    return path


PIPE_GREY = "#8a8f98"


def pipeline_stages() -> list[dict[str, str]]:
    """The path from a stopped machine to a served request, one entry per stage: its
    name, its time (cold start with the model on disk: stock -> best; the machine part from
    full boots of a stopped machine), the systems that target it, and the step evaluated
    in this work. Times come from results/coldstart2 and results/boot_gpu."""
    from experiments.analyze_boot import load_boots
    runs = [r for r in cs.load() if r.downloaded_s == 0]

    def group(cond: str, idx: list[int]) -> float:
        rs = [r for r in runs if r.condition == cond]
        return statistics.mean(sum(r.stages[i] for i in idx) for r in rs)

    def both(idx: list[int]) -> str:
        return f"{group('stock_cold', idx):.0f} → {group('shipped_cold_nvme_prefetch', idx):.0f} s"

    boots = load_boots()
    ssh = statistics.mean(b.to_ssh for b in boots if b.condition == "stock_ebs")
    fresh = statistics.mean(b.to_ready for b in boots if b.condition == "ami_lazy")
    cpu, weights, jit, graphs, finish = [0, 1, 2], [3], [4], [5], [6]
    return [
        {"name": "EC2 start,\nboot", "time": f"{ssh:.0f} s\nnew machine: {fresh / 60:.0f} min",
         "prior": "", "ours": "faster disk fill"},
        {"name": "CPU-side init\n(two processes)", "time": both(cpu), "colour": cs.GROUPS[0][2],
         "prior": "DeepServe,\nInstantInfer", "ours": "text-only"},
        {"name": "Read and\nload weights", "time": both(weights), "colour": cs.GROUPS[2][2],
         "prior": "ServerlessLLM,\nBlitzScale, HydraServe", "ours": "NVMe, read ahead"},
        {"name": "Profile run,\nJIT compile", "time": both(jit), "colour": cs.GROUPS[3][2],
         "prior": "Medusa, Cairn", "ours": "shipped caches"},
        {"name": "CUDA graph\ncapture", "time": both(graphs), "colour": cs.GROUPS[4][2],
         "prior": "Medusa, Foundry", "ours": ""},
        {"name": "KV cache,\nHTTP server", "time": both(finish), "colour": cs.GROUPS[5][2],
         "prior": "", "ours": ""},
        {"name": "Router adds\nthe replica", "time": "", "prior": "",
         "ours": "scale-out,\nautoscaling"},
    ]


def pipeline() -> Path:
    """A full-width diagram of the start-up path, for a figure* in the paper: one row of
    plain boxes (stage, then its time), prior systems in grey below each box, and what
    this work evaluates as blue labels under those."""
    from matplotlib.patches import FancyBboxPatch
    stages = pipeline_stages()
    n = len(stages)
    height = 1.36
    fig = plt.figure(figsize=(PAGE, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, PAGE)
    ax.set_ylim(0, height)
    ax.axis("off")
    labels, end, gap = 0.55, 0.40, 0.17
    w = (PAGE - labels - end - gap * (n - 1)) / n
    y0, h = 0.66, 0.58
    rows = {"prior": y0 - 0.10, "ours": y0 - 0.40}
    for k, s in enumerate(stages):
        x = labels + k * (w + gap)
        cx = x + w / 2
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor="white", edgecolor=MUTED, linewidth=0.6))
        ax.text(cx, y0 + h - 0.08, s["name"], ha="center", va="top", fontsize=7,
                fontweight="bold", linespacing=1.05)
        if s["time"]:
            first, _, second = s["time"].partition("\n")
            ax.text(cx, y0 + (0.17 if second else 0.08), first, ha="center", va="bottom",
                    fontsize=7, color=INK)
            if second:
                ax.text(cx, y0 + 0.05, second, ha="center", va="bottom", fontsize=5,
                        color=MUTED)
        if s["prior"]:
            ax.text(cx, rows["prior"], s["prior"], ha="center", va="top", fontsize=6,
                    color=MUTED, linespacing=1.05)
        if s["ours"]:
            ax.text(cx, rows["ours"], s["ours"], ha="center", va="top", fontsize=6,
                    color="white", fontweight="bold", linespacing=1.05,
                    bbox={"boxstyle": "round,pad=0.25,rounding_size=0.25", "facecolor": BLUE,
                          "edgecolor": "none"})
        if k < n - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, y0 + h / 2), xytext=(x + w + 0.02, y0 + h / 2),
                        arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 0.6,
                                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})
    x_end = labels + n * w + (n - 1) * gap
    ax.annotate("", xy=(x_end + 0.15, y0 + h / 2), xytext=(x_end + 0.02, y0 + h / 2),
                arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 0.6,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})
    ax.text(x_end + 0.18, y0 + h / 2, "first\ntoken", ha="left", va="center", fontsize=6.5,
            linespacing=1.0)
    ax.text(0.0, y0 + h / 2, "seconds:\nstock \u2192 best", ha="left", va="center",
            fontsize=6, color=MUTED, linespacing=1.05)
    ax.text(0.0, rows["prior"], "prior work", ha="left", va="top", fontsize=6, color=MUTED)
    ax.text(0.0, rows["ours"] + 0.01, "this work", ha="left", va="top", fontsize=6, color=BLUE,
            fontweight="bold")
    return save(fig, "pipeline.pdf")


def main() -> None:
    style()
    for make in (coldstart, scaleout, validation, tradeoff, autoscale_table):
        print(make().relative_to(ROOT))


if __name__ == "__main__":
    main()
