"""The real scale-out from one replica to two: what users saw while replica 1 started.

    python3 -m experiments.analyze_demo                              # results/scaleout_real
    python3 -m experiments.analyze_demo --dir results/autoscale_gpu  # the older runs
    python3 -m experiments.analyze_demo --figure results/figures/scaleout_real.png

Reads what experiments/llmd/autoscale_demo.sh saved in the folder for every run:
events_<run>.json (when the autoscaler fired and when replica 1 answered),
timeline_<run>.tsv (replica 0's queue every few seconds), demo_<run>.csv (every
request, with its time to first token) and, when they were saved,
boot_<run>.json (BOOT=1: when replica 1's machine was started, reported running,
took SSH and launched vLLM) and replica 1's vLLM log (vllm_r1_<run>.log in older
folders, vllm_demo_<run>_1.log in newer ones). The queue lengths and the limit of
the scale-out rule are read through experiments/polls.py: an earlier version of the
script saved them doubled, and they are shown as they really were. Writes

    <folder>/summary.md
        one row per run, then mean ± sd over the runs of each condition, where
        replica 1's start-up time went, and the stages of its vLLM log
    the figure given with --figure (TTFT of every request over time, one
        representative run per condition); without --figure no figure is drawn
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from experiments.polls import NOTE, read_polls, waiting_limit
from experiments.validate_sim import percentile

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "scaleout_real"
SLO_S = 1.0
NAMES = {"stock": "Stock vLLM", "shipped": "Shipped compile caches",
         "best": "Shipped caches, text-only, files read ahead"}
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"


@dataclass(frozen=True)
class Boot:
    """Replica 1's machine start (BOOT=1), as epochs on the laptop's clock."""
    start_call: float  # just before the first EC2 start request
    running: float  # EC2 first said the machine is running
    ssh: float  # first SSH login that worked
    vllm_started: float  # the SSH command that launches vLLM came back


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
    added: float | None = None  # when replica 1 was written into llm-d's endpoints
    boot: Boot | None = None
    log: Path | None = None  # replica 1's vLLM log
    booted: bool = False  # replica 1's machine was stopped and the autoscaler started it
    # Load and scale-out settings of the run; QHI is the limit in real waiting requests.
    rule: tuple[tuple[str, str], ...] = ()
    # The run's files hold doubled waiting counts (experiments/polls.py); shown corrected.
    doubled: bool = False


def read_boot(path: Path) -> Boot | None:
    """The EC2 times of a run, or None if not saved or the boot failed part way."""
    if not path.exists():
        return None
    b = json.loads(path.read_text())
    keys = ("start_call", "running", "ssh", "vllm_started")
    if not all(isinstance(b.get(k), (int, float)) for k in keys):
        return None
    return Boot(*(float(b[k]) for k in keys))


def order(d: Demo) -> tuple[int, str, int]:
    """Conditions in the order of NAMES, then runs by number."""
    run = d.tag.rsplit("_", 1)[-1]
    rank = list(NAMES).index(d.cond) if d.cond in NAMES else len(NAMES)
    return rank, d.cond, int(run) if run.isdigit() else 0


def load(runs: Path = RUNS) -> list[Demo]:
    out = []
    for path in runs.glob("events_*.json"):
        e = json.loads(path.read_text())
        tag = e["tag"]
        rows_path = runs / f"demo_{tag}.csv"
        if not rows_path.exists():
            continue
        points, failed = [], 0
        with rows_path.open() as f:
            for r in csv.DictReader(f):
                if r["status"] == "200" and r["ttft_s"]:
                    points.append((float(r["scheduled"]), float(r["ttft_s"])))
                else:
                    failed += 1
        waiting, doubled = 0, False
        timeline = runs / f"timeline_{tag}.tsv"
        if timeline.exists():
            polls = read_polls(timeline, waiting=1)
            waiting = max((int(count) for _, count in polls.rows), default=0)
            doubled = polls.doubled
        log = next((p for p in (runs / f"vllm_r1_{tag}.log", runs / f"vllm_demo_{tag}_1.log")
                    if p.exists()), None)
        rule = {str(k): str(v) for k, v in (e.get("rule") or {}).items()}
        limit = waiting_limit(e)
        if limit is not None:
            # as a real queue length: an older run's file has the limit on the doubled count
            doubled = doubled or float(rule["QHI"]) != limit
            rule["QHI"] = f"{limit:g}"
        out.append(Demo(tag, tag.rsplit("_", 1)[0], e.get("trigger_s"), e.get("ready_s"),
                        e.get("startup_s"), (int(e.get("served_r0", 0)), int(e.get("served_r1", 0))),
                        tuple(points), failed, waiting, e.get("added_s"),
                        read_boot(runs / f"boot_{tag}.json"), log, bool(e.get("boot")),
                        tuple(sorted(rule.items())), doubled))
    return sorted(out, key=order)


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


def joined(d: Demo) -> float | None:
    """When replica 1 joined: written into llm-d's endpoints file (older runs: healthy)."""
    return d.added if d.added is not None else d.ready


def slow_split(d: Demo) -> tuple[tuple[int, int], tuple[int, int]]:
    """(slow, answered) among requests sent before replica 1 joined, and from then on."""
    j = joined(d)
    before = [y for x, y in d.points if j is None or x < j]
    after = [y for x, y in d.points if j is not None and x >= j]
    return ((sum(y > SLO_S for y in before), len(before)),
            (sum(y > SLO_S for y in after), len(after)))


def boot_split(d: Demo) -> tuple[float, float, float, float] | None:
    """Replica 1's start from the autoscaler's decision to healthy, in four parts that add
    up to the decision-to-healthy time (events startup_s):

    1. EC2 start request -> running: boot running - start_call. start_call is taken just
       before the first `aws ec2 start-instances` (refused requests are retried, and count
       here); running is the first `describe-instances` poll, about once a second, that
       said running.
    2. running -> SSH: boot ssh - running, until the first SSH login that worked (tried
       about once a second, including the wait for the public address).
    3. SSH -> vLLM launched: boot vllm_started - ssh, until the SSH command that launches
       vLLM in the background came back ("best" also starts its read-ahead there).
    4. vLLM launched -> healthy: startup_s - (vllm_started - start_call). The end is the
       autoscaler's first /health poll that got 200 (polled every 2-3 s). The decision's
       own clock time was not saved, so this part also holds the short gap between the
       decision and start_call (a few local commands, well under a second).
    """
    if d.boot is None or d.startup is None:
        return None
    b = d.boot
    return (b.running - b.start_call, b.ssh - b.running, b.vllm_started - b.ssh,
            d.startup - (b.vllm_started - b.start_call))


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
    """Seconds of replica 1's vLLM start not covered by its log (launch, imports and the
    health poll's delay) and in each stage of STAGES, and whether FlashInfer's kernels
    were off. With a boot record the machine's part is left out. None without a full log."""
    if d.log is None or d.startup is None:
        return None
    lines = d.log.read_text(errors="replace").splitlines()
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
    split = boot_split(d)
    vllm_part = split[3] if split is not None else d.startup
    before_log = vllm_part - (last - first).total_seconds()
    off = any("FlashInfer kernels are disabled" in line for line in lines)
    return [before_log, *spent], off


# --- numbers per run and per condition --------------------------------------------------

def share(slow: int, n: int) -> float:
    return slow / n if n else math.nan


def metrics(d: Demo) -> dict[str, float]:
    """The numbers of one run that the per-condition table averages."""
    t = [y for _, y in d.points]
    (sb, nb), (sa, na) = slow_split(d)
    split = boot_split(d)
    nan = math.nan
    ec2, to_ssh, launch, to_healthy = split if split is not None else (nan, nan, nan, nan)
    return {"startup": nan if d.startup is None else d.startup,
            "slow": share(sum(y > SLO_S for y in t), len(t)),
            "slow_before": share(sb, nb), "slow_after": share(sa, na),
            "p99": percentile(t, 99), "max_waiting": float(d.max_waiting),
            "failed": float(d.failed),
            "ec2": ec2, "to_ssh": to_ssh, "launch": launch, "to_healthy": to_healthy}


def mean_sd(xs: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (n - 1) of the finite values."""
    vals = [x for x in xs if math.isfinite(x)]
    if not vals:
        return math.nan, math.nan
    return statistics.fmean(vals), statistics.stdev(vals) if len(vals) > 1 else math.nan


def by_condition(demos: Sequence[Demo]) -> dict[str, dict[str, tuple[float, float]]]:
    """Per condition, mean and sd over its runs of every number in metrics()."""
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for cond in dict.fromkeys(d.cond for d in demos):
        ms = [metrics(d) for d in demos if d.cond == cond]
        out[cond] = {k: mean_sd([m[k] for m in ms]) for k in ms[0]}
    return out


def representative(demos: Sequence[Demo], cond: str) -> Demo | None:
    """The run of a condition with the median share of slow requests (the lower middle
    one for an even count)."""
    runs = sorted((d for d in demos if d.cond == cond), key=lambda d: (metrics(d)["slow"], d.tag))
    return runs[(len(runs) - 1) // 2] if runs else None


# --- summary.md -------------------------------------------------------------------------

def show(x: float | None, digits: int = 0) -> str:
    return "never" if x is None else f"{x:.{digits}f}"


def pm(v: tuple[float, float], digits: int = 1, scale: float = 1.0, unit: str = "") -> str:
    m, s = v
    if not math.isfinite(m):
        return "–"
    sd = f"{scale * s:.{digits}f}" if math.isfinite(s) else "–"
    return f"{scale * m:.{digits}f} ± {sd}{unit}"


def intro(demos: Sequence[Demo]) -> list[str]:
    rule = dict(demos[0].rule)
    if rule and all(dict(d.rule) == rule for d in demos):
        load_text = (f"The load generator sends {rule.get('RATE1')} requests/s for "
                     f"{rule.get('SWITCH')} s, then {rule.get('RATE2')} requests/s, "
                     f"{rule.get('NREQ')} requests in all. A threshold autoscaler polls replica "
                     f"0's queue (vLLM's waiting requests) about every 2 s and starts replica 1 "
                     f"when more than {rule.get('QHI')} requests wait at two polls in a row; "
                     "llm-d gets replica 1 once it answers /health.")
    else:
        load_text = ("The load steps up after 60 s; a threshold autoscaler watching replica 0 "
                     "starts replica 1 and adds it to llm-d once it answers.")
    if demos and all(d.booted for d in demos):
        start_text = ("Replica 1's machine was stopped before every run, and the autoscaler's "
                      "decision starts it through EC2 (BOOT=1), so its start includes the EC2 "
                      "start, the boot, and an empty page cache.")
    else:
        start_text = ("Replica 1's machine was already running; its start is the vLLM "
                      "process only.")
    return ["# Real scale-out from one replica to two", "",
            f"{load_text} {start_text} Times are seconds after the load started. "
            f"\"Slow\" means time to first token (TTFT) above {SLO_S:g} s, among answered "
            "requests; failed requests are counted apart. \"Joined\" is when the autoscaler "
            "wrote replica 1 into llm-d's endpoints file (older runs: when it answered). The "
            "longest queue is the most requests waiting on replica 0 at any poll. Produced by "
            "`python3 -m experiments.analyze_demo`.", "",
            *([f"{NOTE}, and so is the rule's limit, which that script applied to the doubled "
               "count.", ""] if any(d.doubled for d in demos) else [])]


def run_table(demos: Sequence[Demo]) -> list[str]:
    out = ["## Every run", "",
           "| run | replica 1 | autoscaler fired | replica 1 joined | decision to healthy (s) | "
           "back under the SLO | slow requests | slow: sent before / after joining | failed | "
           "TTFT p50 (s) | TTFT p99 (s) | longest queue | served by replica 0 / 1 |",
           "|" + "---|" * 13]
    for d in demos:
        t = [y for _, y in d.points]
        slow = sum(1 for y in t if y > SLO_S)
        (sb, nb), (sa, na) = slow_split(d)
        out.append(f"| `{d.tag}` | {NAMES.get(d.cond, d.cond)} | {show(d.trigger)} | "
                   f"{show(joined(d))} | {show(d.startup)} | {show(recovered(d))} | "
                   f"{slow} of {len(t)} ({share(slow, len(t)):.0%}) | "
                   f"{sb} of {nb} ({share(sb, nb):.0%}) / {sa} of {na} ({share(sa, na):.0%}) | "
                   f"{d.failed} | {percentile(t, 50):.2f} | {percentile(t, 99):.1f} | "
                   f"{d.max_waiting} | {d.served[0]} / {d.served[1]} |")
    return out


def condition_table(demos: Sequence[Demo]) -> list[str]:
    stats = by_condition(demos)
    count = {c: sum(d.cond == c for d in demos) for c in stats}
    out = ["", "## Mean ± sd per condition", "",
           "Over the runs of each condition; sd is the sample standard deviation (n - 1). "
           "Shares of slow requests are worked out per run, then averaged.", "",
           "| replica 1 | runs | decision to healthy (s) | slow | slow, sent before joining | "
           "slow, sent after joining | TTFT p99 (s) | longest queue | failed per run |",
           "|" + "---|" * 9]
    for c, s in stats.items():
        out.append(f"| {NAMES.get(c, c)} | {count[c]} | {pm(s['startup'])} | "
                   f"{pm(s['slow'], 1, 100, '%')} | {pm(s['slow_before'], 1, 100, '%')} | "
                   f"{pm(s['slow_after'], 1, 100, '%')} | {pm(s['p99'], 2)} | "
                   f"{pm(s['max_waiting'])} | {pm(s['failed'])} |")
    return out


def boot_tables(demos: Sequence[Demo]) -> list[str]:
    rows = [(d, split) for d in demos if (split := boot_split(d)) is not None]
    if not rows:
        return []
    head = ("EC2 start request → running | running → SSH | SSH → vLLM launched | "
            "vLLM launched → healthy")
    out = ["", "## Where replica 1's start-up time went: machine and vLLM", "",
           "Seconds, from boot_<run>.json (laptop clock) and the events file. The four parts "
           "add up to the decision-to-healthy time.", "",
           "* EC2 start request → running: from just before the first EC2 start request "
           "(refused requests are retried and count here) to the first EC2 status poll, about "
           "once a second, that said running.",
           "* running → SSH: to the first SSH login that worked (tried about once a second).",
           "* SSH → vLLM launched: to when the SSH command that launches vLLM in the "
           "background came back (\"best\" also starts its read-ahead there).",
           "* vLLM launched → healthy: the rest of the decision-to-healthy time, up to the "
           "autoscaler's first /health poll that got an answer (polled every 2-3 s). It also "
           "holds the short gap between the decision and the first EC2 request, whose clock "
           "time was not saved (a few local commands, well under a second).", "",
           f"| run | replica 1 | {head} | decision to healthy |", "|" + "---|" * 7]
    for d, (ec2, to_ssh, launch, to_healthy) in rows:
        out.append(f"| `{d.tag}` | {NAMES.get(d.cond, d.cond)} | {ec2:.1f} | {to_ssh:.1f} | "
                   f"{launch:.1f} | {to_healthy:.1f} | {show(d.startup, 1)} |")
    stats = by_condition([d for d, _ in rows])
    out += ["", "Mean ± sd per condition:", "",
            f"| replica 1 | runs | {head} | decision to healthy |", "|" + "---|" * 7]
    for c, s in stats.items():
        n = sum(d.cond == c for d, _ in rows)
        out.append(f"| {NAMES.get(c, c)} | {n} | {pm(s['ec2'])} | {pm(s['to_ssh'])} | "
                   f"{pm(s['launch'])} | {pm(s['to_healthy'])} | {pm(s['startup'])} |")
    return out


def startup_table(demos: Sequence[Demo]) -> list[str]:
    rows, off, any_boot, logs = [], False, False, 0
    for d in demos:
        st = stages(d)
        if st is None:
            continue
        logs += 1
        off = off or st[1]
        split = boot_split(d)
        any_boot = any_boot or split is not None
        machine = (" | ".join(f"{x:.0f}" for x in split[:3]) if split is not None
                   else "– | – | –")
        rows.append((d, machine, st[0]))
    if not rows:
        return []
    first_col = "vLLM launch, imports and health poll" if any_boot else "launch and imports"
    out = ["", "## Where replica 1's start-up time went: stages of its vLLM log", "",
           "Seconds, from replica 1's own vLLM log (whole seconds, so stages can be off by "
           "one); stage lengths are differences within that one log. "
           + ("The first three columns are the machine's part (previous section). "
              if any_boot else "")
           + f"\"{first_col}\" is the rest of the start that the log does not cover: "
           "launching the process, importing Python modules before vLLM's first stamped log "
           "line, and the time until the autoscaler's health poll noticed the server.", ""]
    machine_head = ("EC2 start | boot to SSH | launch over SSH | " if any_boot else "")
    width = 4 + (3 if any_boot else 0) + len(STAGES)
    out += [f"| run | replica 1 | total | {machine_head}{first_col} | "
            + " | ".join(name for name, _ in STAGES) + " |", "|" + "---|" * width]
    for d, machine, spent in rows:
        out.append(f"| `{d.tag}` | {NAMES.get(d.cond, d.cond)} | {show(d.startup)} | "
                   + (f"{machine} | " if any_boot else "")
                   + " | ".join(f"{x:.0f}" for x in spent) + " |")
    if off:
        out += ["", "In these runs vLLM ran without FlashInfer's sampling kernels (its log says "
                "they are disabled because no compiler is on the server's path), on every "
                "replica and in the routing runs too. The separate cold-start measurements "
                "ran with them, and there a stock start also compiles those kernels, so the "
                "stock start-up here is shorter than in that breakdown."]
    else:
        out += ["", f"None of these {logs} logs of replica 1 says that FlashInfer's kernels "
                "are disabled."]
    return out


def summary(demos: list[Demo]) -> str:
    out = intro(demos) + run_table(demos) + condition_table(demos)
    out += boot_tables(demos) + startup_table(demos)
    return "\n".join(out) + "\n"


# --- figure -----------------------------------------------------------------------------

def figure(demos: list[Demo], path: Path) -> None:
    """TTFT of every request over time, for the representative run of each condition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    conds = [c for c in NAMES if any(d.cond == c for d in demos)]
    conds += [c for c in dict.fromkeys(d.cond for d in demos) if c not in conds]
    shown = [r for c in conds if (r := representative(demos, c)) is not None]
    if not shown:
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": MUTED})
    height = 3.1 * len(shown) + 1.6
    fig, axes = plt.subplots(len(shown), 1, figsize=(12.8, height), sharex=True,
                             sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.97, top=1 - 1.25 / height, bottom=0.75 / height,
                        hspace=0.28)
    top = max(y for d in shown for _, y in d.points) * 1.6
    low = min(y for d in shown for _, y in d.points) * 0.8
    for ax, d in zip(axes[:, 0], shown):
        ax.scatter([x for x, _ in d.points], [y for _, y in d.points], s=7, color=BLUE,
                   alpha=0.55, linewidths=0, zorder=3)
        ax.axhline(SLO_S, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        if d.trigger is not None:
            j = joined(d)
            end = j if j is not None else max(x for x, _ in d.points)
            ax.axvspan(d.trigger, end, color=ORANGE, alpha=0.13, zorder=1, linewidth=0)
            note = (f"replica 1 starting: {d.startup:.0f} s" if d.startup is not None
                    else "replica 1 never became ready")
            ax.text(d.trigger + 3, top * 0.75, note, color=INK, fontsize=11.5, va="top")
        ax.set_yscale("log")
        ax.set_ylim(low, top)
        ax.set_yticks([t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if low <= t <= top])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{NAMES.get(d.cond, d.cond)} ({d.tag})", fontsize=13.5, color=INK,
                     loc="left", fontweight="bold")
        ax.grid(True, color=GRID, which="major")
        ax.set_axisbelow(True)
        ax.set_ylabel("Time to first token (s)")
    axes[0, 0].text(axes[0, 0].get_xlim()[1], SLO_S * 1.12, f"{SLO_S:g} s target", ha="right",
                    color=MUTED, fontsize=11)
    axes[-1, 0].set_xlabel("Seconds since the load started")
    fig.text(0.03, 1 - 0.50 / height, "A real scale-out: what requests saw while the second "
             "replica started", fontsize=19, fontweight="bold")
    fig.text(0.03, 1 - 0.88 / height, "One dot per request; per condition, the run with the "
             "median share of slow requests. llm-d in front of vLLM 0.34 with Qwen3.5-9B on "
             "L40S GPUs.", fontsize=11.5, color=MUTED)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def resolve(path: Path) -> Path:
    """A relative path from the current folder, or else from the repository."""
    return path if path.is_absolute() or path.exists() else ROOT / path


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--dir", type=Path, default=RUNS,
                   help="folder of scale-out runs (default results/scaleout_real)")
    p.add_argument("--figure", type=Path, default=None,
                   help="also draw TTFT over time to this file (default: no figure)")
    a = p.parse_args(argv)
    runs = resolve(a.dir)
    demos = load(runs)
    if not demos:
        raise SystemExit(f"no finished scale-out runs in {runs}")
    assert all(math.isfinite(y) for d in demos for _, y in d.points)
    text = summary(demos)
    (runs / "summary.md").write_text(text)
    print(text)
    if a.figure is not None:
        figure(demos, a.figure)


if __name__ == "__main__":
    main()
