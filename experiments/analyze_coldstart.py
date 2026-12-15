"""Where a replica's start-up time goes: tables and a figure from the timed starts.

    python3 -m experiments.analyze_coldstart

Reads results/coldstart2/gpu*/breakdown/*.json, written on the GPU machines by
experiments/coldstart_breakdown.sh. Every file is one start of `vllm serve`
with its full timestamped log. Writes

    results/coldstart2/summary.md          the tables
    results/figures/coldstart_stages.png   one stacked bar per condition
    results/figures/bare/coldstart_stages.png   the same without a title, for slides

A start is cut into stages at the first appearance of known log lines
(ANCHORS). If a line never appears (for example, no CUDA graphs are captured
with --enforce-eager) its stage has length 0 and the time falls into the
next one. A run whose log shows a model download is not a "model on disk"
start; it is listed separately and left out of the averages.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "coldstart2"
FIGS = ROOT / "results" / "figures"

# (anchor name, pattern of the log line that ends the stage before it)
ANCHORS: list[tuple[str, str]] = [
    ("banner", r"\[startup\.py"),                  # API server has finished importing
    ("spawn", r"numa_utils\.py"),                  # API server starts the engine process
    ("load", r"Loading model from scratch|Starting to load model"),
    ("loaded", r"Model loading took"),
    ("kv", r"Available KV cache memory"),          # profile run is over
    ("graphs", r"Graph capturing finished"),
]
# (stage name, anchor that ends it); the last stage ends when /health answers.
STAGES: list[tuple[str, str]] = [
    ("API server: Python imports", "banner"),
    ("API server: config, tokenizer", "spawn"),
    ("Engine process: imports, CUDA", "load"),
    ("Load weights", "loaded"),
    ("Profile run and JIT compilation", "kv"),
    ("CUDA graph capture", "graphs"),
    ("Finish: KV cache, HTTP server", "ready"),
]
# Stages as drawn: the first two share a colour group.
GROUPS: list[tuple[str, list[int], str]] = [
    ("API server start", [0, 1], "#257de0"),
    ("Engine process start", [2], "#f47230"),
    ("Load weights", [3], "#00b894"),
    ("Profile run and JIT compilation", [4], "#f2a600"),
    ("CUDA graph capture", [5], "#ee7fac"),
    ("Finish", [6], "#008a17"),
]
# condition -> (label, group heading)
COLD, WARM = "Page cache emptied: every file is read from disk", "Files already in memory"
CONDITIONS: dict[str, tuple[str, str]] = {
    "stock_cold": ("Stock vLLM", COLD),
    "shipped_cold": ("Shipped compile caches", COLD),
    "shipped_cold_prefetch": ("+ weights read in the background", COLD),
    "shipped_cold_nvme": ("+ model on the local NVMe disk", COLD),
    "shipped_cold_nvme_prefetch": ("+ local NVMe and background read", COLD),
    "stock_warm": ("Stock vLLM", WARM),
    "shipped_warm": ("Shipped compile caches", WARM),
    "native_warm": ("Plain restart (own caches)", WARM),
    "plan_apply": ("Shipped caches + saved startup plan", WARM),
    "shipped_warm_eager": ("+ no compile, no CUDA graphs", WARM),
}
DRAWN = ["stock_cold", "shipped_cold", "shipped_cold_prefetch", "shipped_cold_nvme",
         "shipped_cold_nvme_prefetch", "stock_warm", "shipped_warm", "shipped_warm_eager"]

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


@dataclass
class Run:
    machine: str
    condition: str
    name: str
    ready_s: float
    stages: list[float]  # seconds per entry of STAGES
    downloaded_s: float  # > 0 if the server downloaded weights during this start
    weights_s: float  # what vLLM reports for "Loading weights took"


def cut(log: list[tuple[float, str]], ready_s: float) -> list[float]:
    """Seconds spent in each stage of STAGES."""
    when: dict[str, float] = {"ready": ready_s}
    for name, pattern in ANCHORS:
        rx = re.compile(pattern)
        when[name] = next((t for t, line in log if rx.search(line)), -1.0)
    out, prev = [], 0.0
    for _, end in STAGES:
        t = when[end]
        if t < prev:  # anchor missing: no time here, the next stage takes it
            out.append(0.0)
            continue
        out.append(t - prev)
        prev = t
    return out


def reported(log: list[tuple[float, str]], pattern: str) -> float:
    """The first number of seconds a log line matching `pattern` states, else 0."""
    rx = re.compile(pattern + r"\D*?(\d+(?:\.\d+)?)")
    for _, line in log:
        m = rx.search(line)
        if m:
            return float(m.group(1))
    return 0.0


def load() -> list[Run]:
    runs = []
    for path in sorted(RUNS.glob("gpu*/breakdown/*.json")):
        if path.name.endswith(".prefetch.json"):
            continue
        d = json.loads(path.read_text())
        if d.get("ready_s") is None:
            continue
        log = [(float(t), str(line)) for t, line in d["log"]]
        runs.append(Run(
            machine=path.parts[-3], condition=path.stem.rsplit("_", 1)[0], name=path.stem,
            ready_s=float(d["ready_s"]), stages=cut(log, float(d["ready_s"])),
            downloaded_s=reported(log, r"Time spent downloading weights[^:]*:"),
            weights_s=reported(log, r"Loading weights took")))
    return runs


def mean_sd(xs: list[float]) -> tuple[float, float]:
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def summary(runs: list[Run]) -> str:
    good = [r for r in runs if r.downloaded_s == 0]
    by: dict[str, list[Run]] = {}
    for r in good:
        by.setdefault(r.condition, []).append(r)
    order = [c for c in [*CONDITIONS, "plan_save"] if c in by]

    def label(c: str) -> str:
        if c not in CONDITIONS:
            return c
        text, group = CONDITIONS[c]
        return f"{text} ({'page cache emptied' if group == COLD else 'in memory'})"

    totals = []
    for c in order:
        m, sd = mean_sd([r.ready_s for r in by[c]])
        totals.append([f"`{c}`", label(c), str(len(by[c])), f"{m:.1f}", f"{sd:.1f}",
                       f"{min(r.ready_s for r in by[c]):.1f} to {max(r.ready_s for r in by[c]):.1f}"])
    stages = []
    for c in order:
        cols = [f"{statistics.mean(r.stages[i] for r in by[c]):.1f}" for i in range(len(STAGES))]
        stages.append([f"`{c}`", *cols, f"{statistics.mean(r.ready_s for r in by[c]):.1f}"])
    parts = [
        "# Cold start of one vLLM replica, stage by stage",
        "",
        "Two AWS g6e.xlarge machines (one NVIDIA L40S each), vLLM 0.34.0, Qwen/Qwen3.5-9B, "
        "`--max-model-len 32768`. The model is on the machine's disk in every run. Times are "
        "from launching `vllm serve` until `/health` answers. Produced by "
        "`python3 -m experiments.analyze_coldstart` from `results/coldstart2/`.",
        "",
        "## Time to ready (seconds)",
        "",
        table(["condition", "what it is", "runs", "mean", "sd", "range"], totals),
        "",
        "## Mean seconds per stage",
        "",
        table(["condition", *[s for s, _ in STAGES], "total"], stages),
        "",
        "Two things to know when reading the stage table:",
        "",
        "- With the startup plan applied (`plan_apply`), vLLM does not print the line that "
        "ends the profile run, so that time is counted under CUDA graph capture.",
        "- With the weights read in the background from the same disk "
        "(`shipped_cold_prefetch`), the API server's own imports wait for that disk, so the "
        "time moves from \"Load weights\" to \"API server: Python imports\".",
    ]
    bad = [r for r in runs if r.downloaded_s > 0]
    if bad:
        parts += ["", "## Runs left out", "",
                  "These starts downloaded the weights (the copy on the local NVMe disk was "
                  "incomplete), so they are not model-on-disk starts:", ""]
        parts += [f"- `{r.name}` on {r.machine}: ready after {r.ready_s:.1f} s, of which "
                  f"{r.downloaded_s:.1f} s was the download" for r in bad]
    reads = []
    for path in sorted(RUNS.glob("gpu*/breakdown/disk_read.jsonl")):
        for line in path.read_text().splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            gb = d["read"]["bytes"] / 1e9
            reads.append([path.parts[-3], d["disk"], f"{gb:.1f}", f'{d["read"]["seconds"]:.1f}',
                          f'{gb * 1000 / d["read"]["seconds"]:.0f}'])
    for path in sorted(RUNS.glob("gpu*/breakdown/*nvme_prefetch*.prefetch.json")):
        d = json.loads(path.read_text())
        gb = d["bytes"] / 1e9
        reads.append([path.parts[-3], "nvme (during a start)", f"{gb:.1f}", f'{d["seconds"]:.1f}',
                      f'{gb * 1000 / d["seconds"]:.0f}'])
    if reads:
        parts += ["", "## Reading the weight files with nothing in memory", "",
                  table(["machine", "disk", "GB", "seconds", "MB/s"], reads)]
    return "\n".join(parts) + "\n"


def draw(runs: list[Run], bare: bool) -> Path:
    good = [r for r in runs if r.downloaded_s == 0]
    conds = [c for c in DRAWN if any(r.condition == c for r in good)]
    size = 19 if bare else 13
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": size, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": MUTED})
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=0.40 if bare else 0.31, right=0.96,
                        top=0.86 if bare else 0.74, bottom=0.11)
    # Rows from the top; a gap and a heading separate the two groups.
    y, ys, heading_at = 0.0, {}, {}
    last_group = None
    for c in conds:
        group = CONDITIONS[c][1]
        if group != last_group:
            y -= 0.9 if last_group is not None else 0.0
            heading_at[group] = y
            y -= 0.85
            last_group = group
        ys[c] = y
        y -= 1.0
    longest = 0.0
    for c in conds:
        rs = [r for r in good if r.condition == c]
        left = 0.0
        for _, idx, colour in GROUPS:
            width = statistics.mean(sum(r.stages[i] for i in idx) for r in rs)
            ax.barh(ys[c], width, left=left, color=colour, height=0.62, edgecolor="white",
                    linewidth=1.5)
            left += width
        total = statistics.mean(r.ready_s for r in rs)
        ax.text(total + 4, ys[c], f"{total:.0f} s", va="center", fontweight="bold")
        longest = max(longest, total)
    ax.set_yticks([ys[c] for c in conds], [CONDITIONS[c][0] for c in conds])
    ax.tick_params(axis="y", length=0, pad=8)
    for group, at in heading_at.items():
        ax.text(0, at, group, va="center", ha="left", color=MUTED, fontsize=size * 0.95,
                fontstyle="italic", zorder=3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.5})
    ax.set_xlim(0, longest * 1.12)
    ax.set_ylim(y + 0.4, 0.6)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Seconds from launch until the replica answers")
    fig.legend(handles=[Patch(facecolor=col, label=name) for name, _, col in GROUPS],
               loc="upper left", bbox_to_anchor=(0.03, 0.985 if bare else 0.865), ncol=3,
               frameon=False, fontsize=size * 0.92, handlelength=1.2, columnspacing=1.6)
    if not bare:
        fig.text(0.03, 0.95, "Where a new replica's start-up time goes", fontsize=21,
                 fontweight="bold")
        n = min(sum(1 for r in good if r.condition == c) for c in conds)
        fig.text(0.03, 0.895, "vLLM 0.34, Qwen3.5-9B on one L40S, model on local disk; "
                 f"mean of {n} or more starts per bar, on two machines.",
                 fontsize=12.5, color=MUTED)
    path = (FIGS / "bare" if bare else FIGS) / "coldstart_stages.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    runs = load()
    if not runs:
        raise SystemExit(f"no runs under {RUNS}")
    text = summary(runs)
    (RUNS / "summary.md").write_text(text)
    print(text)
    for bare in (False, True):
        print(draw(runs, bare).relative_to(ROOT))


if __name__ == "__main__":
    main()
