"""Figures for the final presentation, drawn from the saved results.

    python3 -m experiments.make_talk_figures

Reads results/coldstart/gpu*/coldstart_*.json (and, when present, the repeat
runs under results/coldstart/repeats/) and writes PNGs to results/figures/.
Numbers that are not in those files (the simulator comparison) are copied from
the run output and say so next to where they are defined.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "coldstart"
OUT = ROOT / "results" / "figures"
# Slide decks put the title on the slide, so they get a second set without one.
BARE = False

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b9bec7"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def ready(path: Path) -> float:
    return float(json.loads(path.read_text())["ready_s"])


def runs(pattern: str) -> list[float]:
    return sorted(ready(p) for p in RES.glob(pattern))


def hbars(ax: Axes, labels: list[str], values: list[float], colors: list[str],
          notes: list[str] | None = None, unit: str = " s") -> None:
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=colors, height=0.58, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(list(y), labels, fontsize=fs(15))
    ax.tick_params(axis="y", length=0, pad=10)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    top = max(values)
    for i, (yy, v) in enumerate(zip(y, values)):
        text = f"{v:.0f}{unit}"
        if notes and notes[i]:
            text += f"   {notes[i]}"
        ax.text(v + top * 0.012, yy, text, va="center", ha="left", fontsize=fs(15),
                color=INK, fontweight="bold" if not (notes and notes[i]) else "normal")
    ax.set_xlim(0, top * 1.32)


def fs(size: float) -> float:
    return size * 1.45 if BARE else size


def left(with_title: float) -> float:
    return min(0.62, with_title * 1.35) if BARE else with_title


def top(with_title: float) -> float:
    return 0.96 if BARE else with_title


def title(fig: Figure, head: str, sub: str) -> None:
    if BARE:
        return
    fig.text(0.04, 0.94, head, fontsize=22, fontweight="bold", ha="left", va="top")
    fig.text(0.04, 0.865, sub, fontsize=fs(13.5), color=MUTED, ha="left", va="top")


def fig_shipping() -> None:
    """New replica, model on disk: no caches / caches copied / copied + date fix."""
    groups = {
        "Baseline: stock vLLM,\nno caches": runs("gpu1/coldstart_nocache*.json")
        + runs("repeats/nocache_*.json"),
        "Caches copied\nfrom another machine": runs("gpu1/coldstart_shipped.json")
        + runs("repeats/shipped_*.json"),
        "Caches copied\n+ file dates fixed": runs("gpu1/coldstart_shipped_fixed*.json")
        + runs("repeats/fixed_*.json"),
        "Reference: same machine,\nalready warm": runs("gpu0/coldstart_stable_*.json")
        + runs("gpu0/coldstart_warm_debug.json"),
    }
    labels, values, notes = [], [], []
    for name, xs in groups.items():
        labels.append(name)
        values.append(statistics.mean(xs))
        digits = 1 if len(xs) > 1 and max(xs) - min(xs) < 5 else 0
        notes.append(f"n = {len(xs)}" + (f", range {min(xs):.{digits}f} to {max(xs):.{digits}f}"
                                         if len(xs) > 1 else ""))
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=left(0.27), right=0.97, top=top(0.78), bottom=0.12)
    hbars(ax, labels, values, [BLUE, BLUE, BLUE, GREY], notes)
    ax.set_xlabel("seconds from launch until the replica answers")
    title(fig, "Starting a new replica: 255 s down to 61 s",
          "vLLM 0.34, Qwen3.5-9B, one L40S (AWS g6e.xlarge), model already on disk. "
          "The caches are 74 MB.")
    fig.savefig(out_dir() / "coldstart_shipping.png", dpi=200)
    plt.close(fig)


def fig_warm_stages() -> None:
    """Where the stable warm start goes, from the debug-logging run on gpu0."""
    d = json.loads((RES / "gpu0" / "coldstart_warm_debug.json").read_text())
    log = d["log"]

    def first(substr: str) -> float:
        return float(next(t for t, line in log if substr in line))

    t_cfg = first("startup.py")  # API server finished importing
    t_spawn = first("Warming up multi-modal processing")  # engine process is spawned
    t_engine = d["markers"]["engine_init_started"]
    t_loaded = first("Model loading took")
    t_prof = first("Memory profiling takes")
    t_graph = d["markers"]["graph_capture_done"]
    t_ready = d["ready_s"]
    stages = [
        ("Server process: load libraries", t_cfg),
        ("Server process: build the config", t_spawn - t_cfg),
        ("Engine process: load libraries again", t_engine - t_spawn),
        ("Create model, load 17.6 GiB of weights", t_loaded - t_engine),
        ("Profile run (compile for the largest batch)", t_prof - t_loaded),
        ("Capture 86 CUDA graphs", t_graph - t_prof),
        ("KV cache, web server", t_ready - t_graph),
    ]
    labels = [s for s, _ in stages]
    values = [v for _, v in stages]
    idle = sum(values[:3])
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=left(0.40), right=0.97, top=top(0.78), bottom=0.12)
    hbars(ax, labels, values, [GREY, GREY, GREY, BLUE, BLUE, BLUE, BLUE])
    ax.set_xlabel("seconds")
    title(fig, f"A warm start takes {t_ready:.0f} s, and the GPU is idle for the first {idle:.0f}",
          "Stable over four runs (53.1 to 53.4 s). Grey = before the engine process starts. "
          "Medusa targets the profile run and the graphs.")
    fig.savefig(out_dir() / "coldstart_warm_stages.png", dpi=200)
    plt.close(fig)


def fig_first_start() -> None:
    """The very first start on a new machine, split into what is one-time."""
    d = json.loads((RES / "gpu0" / "coldstart_fetch_1.json").read_text())
    total = float(d["ready_s"])
    download = float(next(s for _, what, s in d["reported"] if "downloading weights" in what))
    init_first = float(next(s for _, what, s in d["reported"] if "init engine" in what))
    warm = [json.loads(p.read_text()) for p in sorted((RES / "gpu0").glob("coldstart_stable_*.json"))]
    init_warm = statistics.mean(
        float(next(s for _, what, s in w["reported"] if "init engine" in what)) for w in warm)
    compile_once = init_first - init_warm
    rest = total - download - compile_once
    fig, ax = plt.subplots(figsize=(12.8, 6.2))
    fig.subplots_adjust(left=left(0.36), right=0.97, top=top(0.74), bottom=0.15)
    hbars(ax, ["Compiling GPU code, once per machine", "Downloading the model",
               "Everything else"],
          [compile_once, download, rest], [BLUE, BLUE, GREY])
    ax.set_xlabel("seconds")
    title(fig, f"The first start on a new machine takes {total:.0f} s",
          f"One-time compiling = engine setup on the first start ({init_first:.0f} s) "
          f"minus on warm starts ({init_warm:.0f} s).")
    fig.savefig(out_dir() / "coldstart_first_start.png", dpi=200)
    plt.close(fig)


def fig_sim_replicas() -> None:
    """Simulator, Mooncake tool-and-agent trace: TTFT p99 by policy and fleet size.

    Values are from the run of 2026-11-19 (one run of one trace, prompts over
    32k tokens dropped, uncalibrated cost model); they are not stored in a
    results file, so they are written out here.
    """
    p99 = {"least-loaded": (13.76, 6.64), "llm-d": (12.28, 6.14), "prefix-aware (mine)": (13.47, 6.21)}
    colors = {"least-loaded": BLUE, "llm-d": ORANGE, "prefix-aware (mine)": AQUA}
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=left(0.09), right=0.97, top=top(0.76), bottom=0.14)
    width = 0.25
    for i, (name, vals) in enumerate(p99.items()):
        xs = [g + (i - 1) * (width + 0.02) for g in range(2)]
        ax.bar(xs, vals, width=width, color=colors[name], label=name,
               edgecolor=SURFACE, linewidth=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=fs(15), color=INK)
    ax.set_xticks([0, 1], ["8 replicas", "16 replicas"], fontsize=fs(16))
    ax.tick_params(axis="x", length=0, pad=8, colors=INK)
    ax.set_ylabel("TTFT p99, seconds")
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 16.5)
    ax.legend(frameon=False, loc="upper right", fontsize=fs(14))
    title(fig, "How many replicas matters more than which replica",
          "Simulator, one hour of real traffic (Mooncake tool-and-agent trace), one run.")
    fig.savefig(out_dir() / "sim_replicas_vs_policy.png", dpi=200)
    plt.close(fig)


def out_dir() -> Path:
    return OUT / "bare" if BARE else OUT


def main() -> None:
    global BARE
    for bare in (False, True):
        BARE = bare
        plt.rcParams.update({"font.size": fs(15)})
        out_dir().mkdir(parents=True, exist_ok=True)
        fig_shipping()
        fig_warm_stages()
        fig_first_start()
        fig_sim_replicas()
    for p in sorted(OUT.rglob("*.png")):
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
