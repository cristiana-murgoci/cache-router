"""Real autoscaling over real arrival times: one pool machine for one hour (report
section 'Real Autoscaling'), or a fleet of several pool machines (the paper).

    python3 -m experiments.analyze_autoscale_real [RUN_DIR]   # default results/autoscale_1h
    python3 -m experiments.analyze_autoscale_real --dir results/autoscale_fleet
    python3 -m experiments.analyze_autoscale_real --dir D --figure F.pdf

Reads the runs that experiments/llmd/gpu_night.sh made, each named
<rule>_<start>_<repeat> (rule: threshold, predictive, or staticN for a fixed
fleet of N replicas):

    <name>.jsonl           the controller's event log (experiments/controller.py)
    scale_<name>.csv       one row per request: arrival offset, HTTP status, TTFT
    scale_<name>.summary   the load generator's own summary (last 90% of requests)
    arrivals.json          the trace window the arrival times come from

and writes

    RUN_DIR/summary.md                 per run, and per rule and start
    paper/figures/autoscale_real.pdf   for results/autoscale_1h; for any other
                                       RUN_DIR, paper/figures/<RUN_DIR's name>.pdf:
                                       arrivals, replicas serving and p99 TTFT per minute

Only the run files at the top of RUN_DIR are read. The folders next to them
(broken_*, best_hf_download) hold other attempts and are listed, not used.

How the numbers are counted:

* GPU-hours: over the controlled window, from `control_start` to `shutdown`
  (3900 s, the --duration, in every 1-hour run). Replica 0 counts for the
  whole window; each pool machine (replica 1, or replicas 1 to 3 in the fleet)
  for its EC2 running time inside the window, from the ec2_state events. The
  controller's own `gpu_hours_window` runs to `end` instead, which comes up to
  300 s later when it waited for a pool machine to reach "stopped"; it is
  shown too.
* TTFT: over every request of the window (the load generator's own summary
  leaves out the first 10%). A request is late if its TTFT is over 1 s;
  requests that got no first token (HTTP 503 or other errors) are counted apart.
* Scale-out: a `decision` to start a replica after `control_start` (a fixed
  fleet starts its pool replicas before it). Decision to serving: from that
  decision to the `added` event, when the replica is in llm-d's endpoints
  file. A start that is stopped before it serves has none.
* Scale-in: a `decision` to remove a replica after `control_start`, also one
  still starting (its machine is then stopped at once).
* Replicas in service: the replicas in llm-d's endpoints file, from each
  `endpoints` event.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.controller import read_log, running_seconds
from experiments.loadgen import percentile

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "autoscale_1h"
FIGURES = ROOT / "paper" / "figures"
FIGURE = FIGURES / "autoscale_real.pdf"
LATE_S = 1.0

NAME = re.compile(r"^(static\d+|threshold|predictive)_(stock|best)_(\d+)$")
RULES = {"threshold": "Threshold", "predictive": "Predictive"}
WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}
# The other attempts kept next to the runs, and why (from results/gpu_night/driver.log),
# by run folder.
OTHER: dict[str, dict[str, str]] = {"autoscale_1h": {
    "broken_signin_expired": "first predictive_stock_1: the AWS sign-in expired after 54 min "
                             "and the controller stopped (exit 5); redone",
    "broken_stale_read": "first threshold_stock_2: two scale-outs failed because EC2 still "
                         "read 'stopped' right after the start was accepted (a bug in the "
                         "start-up code, since fixed), so replica 1 served only from minute "
                         "55; redone",
    "broken_test_mistake": "second threshold_stock_2: a local test of the driver stopped both "
                           "machines 15 min in; redone",
    "best_hf_download": "first threshold_best_1, with the earlier best start that downloaded "
                        "the model from Hugging Face; redone after start_best.sh changed",
}}
# Notes about single runs, by run folder (also from results/gpu_night/driver.log).
RUN_NOTES: dict[str, dict[str, str]] = {"autoscale_1h": {
    "static2_best_1": "Fixed, 2 (`static2_best_1`) started replica 1 before control began, "
                      "with the earlier best start (model downloaded from Hugging Face; "
                      "results/gpu_night/driver.log, 20:32:22). That start-up is outside the "
                      "window, so it changes none of its numbers here. The other best runs "
                      "read the model from the machine's own disk.",
}}


def rule_label(rule: str) -> str:
    return f"Fixed, {rule[len('static'):]}" if rule.startswith("static") else RULES[rule]


def rule_order(rule: str) -> tuple[int, int]:
    """Fixed fleets first, smallest first; then the rules in RULES order."""
    if rule.startswith("static"):
        return 0, int(rule[len("static"):])
    return 1, list(RULES).index(rule)


def figure_path(folder: Path) -> Path:
    """paper/figures/autoscale_real.pdf for the 1-hour runs, else the folder's name."""
    name = folder.resolve().name
    return FIGURE if name == RUNS.name else FIGURES / f"{name}.pdf"


# ---------------------------------------------------------------- one run

@dataclass(frozen=True)
class Start:
    """One decision to start a replica."""

    decided_s: float  # seconds since control_start
    serving_s: float | None  # when it was added to the endpoints file; None if never
    to_serving_s: float | None  # decision to `added`, as the controller logged it
    refusals: int  # times AWS had no capacity: refused the start, or accepted and undid it
    replica: str = ""
    undone: int = 0  # of the refusals: starts AWS accepted and then undid
    ended_s: float | None = None  # added, or stopped before it served; None if neither


@dataclass(frozen=True)
class Requests:
    arrivals: list[float]  # offset of each request, seconds since the load started
    ttft: list[float | None]  # None: no first token
    rejected: int  # HTTP 503
    errors: int  # any other failure

    @property
    def n(self) -> int:
        return len(self.arrivals)

    @property
    def answered(self) -> list[float]:
        return [t for t in self.ttft if t is not None]

    @property
    def over(self) -> int:
        return sum(t > LATE_S for t in self.answered)

    @property
    def within(self) -> int:
        return sum(t <= LATE_S for t in self.answered)


@dataclass(frozen=True)
class Run:
    name: str
    rule: str
    start: str
    repeat: int
    poll_s: float  # configured
    ticks: list[float]  # seconds between ticks, as they happened
    window_s: float  # control_start to shutdown
    fixed: int
    pool_window_s: float  # pool machines: EC2 running seconds inside the window, summed
    pool_total_s: float  # ... over the whole log
    recorded_gpu_h: float | None  # the controller's own summary
    initial: list[Start]  # made before control_start
    outs: list[Start]  # scale-outs
    ins: int
    req: Requests
    tool: dict[str, float]  # the load generator's summary
    serving: list[tuple[float, int]]  # (seconds since control_start, replicas serving)
    settings: dict[str, Any]  # the rule's settings, and the look-ahead it was given
    views: list[dict[str, Any]]  # what the rule saw at each tick that started a replica
    pool: dict[str, str] | None = None  # instance id -> replica name, from `config`
    pool_window: dict[str, float] | None = None  # instance id -> running seconds in the window
    ins_starting: int = 0  # scale-ins of a replica that was still starting
    end_after_s: float | None = None  # `shutdown` to the controller's `end`

    @property
    def gpu_h(self) -> float:
        return (self.fixed * self.window_s + self.pool_window_s) / 3600

    @property
    def to_serving(self) -> list[float]:
        return [o.to_serving_s for o in self.outs if o.to_serving_s is not None]

    @property
    def machines(self) -> int:
        return len(self.pool or {})


def _first(records: Sequence[dict[str, Any]], event: str) -> dict[str, Any] | None:
    return next((r for r in records if r.get("event") == event), None)


def starts(records: Sequence[dict[str, Any]], t0: float) -> tuple[list[Start], list[Start]]:
    """Every start decision, paired with the next `added` of the same replica:
    those made before t0 (the initial fleet) and those after (scale-outs)."""
    pending: dict[str, tuple[float, int, int]] = {}
    done: list[Start] = []

    def close(replica: str, at: float | None, serving: float | None,
              after: float | None) -> None:
        decided, refusals, undone = pending.pop(replica)
        done.append(Start(decided, serving, after, refusals, replica, undone, at))

    for r in records:
        ev, rep = r.get("event"), str(r.get("replica", ""))
        at = float(r["t"]) - t0
        if ev == "decision" and r.get("action") == "start":
            pending[rep] = (at, 0, 0)
        elif ev == "boot" and r.get("step") == "no_capacity" and rep in pending:
            decided, refusals, undone = pending[rep]
            accepted = str(r.get("message", "")).startswith("the start was accepted")
            pending[rep] = (decided, refusals + 1, undone + accepted)
        elif ev == "added" and rep in pending:
            close(rep, at, at, float(r["after_s"]))
        elif ev in ("stop", "removed") and rep in pending:
            close(rep, at, None, None)  # stopped before it served
    for rep in list(pending):
        close(rep, None, None, None)
    done.sort(key=lambda o: o.decided_s)
    return [o for o in done if o.decided_s < 0], [o for o in done if o.decided_s >= 0]


def scale_ins(records: Sequence[dict[str, Any]], t0: float) -> tuple[int, int]:
    """Decisions to remove a replica after t0, and how many of them were of a
    replica still starting (decided, not yet added or stopped)."""
    starting: set[str] = set()
    n = while_starting = 0
    for r in records:
        ev, rep = r.get("event"), str(r.get("replica", ""))
        if ev == "decision" and r.get("action") == "start":
            starting.add(rep)
        elif ev in ("added", "stop", "removed"):
            starting.discard(rep)
        elif ev == "decision" and r.get("action") == "remove" and float(r["t"]) >= t0:
            n += 1
            while_starting += rep in starting
    return n, while_starting


def read_requests(path: Path) -> Requests:
    arrivals: list[float] = []
    ttft: list[float | None] = []
    rejected = errors = 0
    with path.open() as f:
        for row in csv.DictReader(f):
            arrivals.append(float(row["scheduled"]))
            if row["status"] == "200" and row["ttft_s"] not in ("", "None"):
                ttft.append(float(row["ttft_s"]))
                continue
            ttft.append(None)
            if row["status"] == "503":
                rejected += 1
            else:
                errors += 1
    return Requests(arrivals, ttft, rejected, errors)


def load_run(folder: Path, name: str) -> Run:
    m = NAME.match(name)
    if m is None:
        raise ValueError(f"{name}: not <rule>_<start>_<repeat>")
    records = read_log(folder / f"{name}.jsonl")
    cfg = _first(records, "config") or {}
    begin = _first(records, "control_start")
    if begin is None:
        raise ValueError(f"{name}: no control_start in the log")
    t0 = float(begin["t"])
    stop = _first(records, "shutdown")
    end = _first(records, "end")
    t1 = float((stop or end or records[-1])["t"])
    ticks = [float(r["t"]) for r in records if r.get("event") == "tick"]
    initial, outs = starts(records, t0)
    ins, ins_starting = scale_ins(records, t0)
    summary = _first(records, "summary")
    tool: dict[str, float] = {}
    tool_path = folder / f"scale_{name}.summary"
    if tool_path.exists():
        lines = [x for x in tool_path.read_text().splitlines() if x.startswith("{")]
        if lines:
            tool = {k: float(v) for k, v in json.loads(lines[-1]).items()}
    window = running_seconds(records, (t0, t1))
    return Run(
        name=name, rule=m[1], start=m[2], repeat=int(m[3]),
        poll_s=float(cfg.get("fleet", {}).get("tick_s", math.nan)),
        ticks=[b - a for a, b in zip(ticks, ticks[1:])],
        window_s=t1 - t0, fixed=len(cfg.get("fixed", [])),
        pool_window_s=sum(window.values()),
        pool_total_s=sum(running_seconds(records).values()),
        recorded_gpu_h=float(summary["gpu_hours_window"]) if summary else None,
        initial=initial, outs=outs, ins=ins,
        req=read_requests(folder / f"scale_{name}.csv"), tool=tool,
        serving=[(max(0.0, float(r["t"]) - t0), len(r["names"])) for r in records
                 if r.get("event") == "endpoints"],
        settings={**cfg.get("rule", {}), "startup_s": cfg.get("fleet", {}).get("startup_s")},
        views=[dict(r.get("view", {})) for r in records if r.get("event") == "tick"
               and str(r.get("action", "")).startswith("start")],
        pool={str(k): str(v) for k, v in cfg.get("pool", {}).items()},
        pool_window=window, ins_starting=ins_starting,
        end_after_s=float(end["t"]) - float(stop["t"]) if stop and end else None)


def recorded(folder: Path) -> list[str]:
    return [p.stem for p in folder.glob("*.jsonl")
            if NAME.match(p.stem) and (folder / f"scale_{p.stem}.csv").exists()]


def unfinished(folder: Path) -> list[str]:
    """Runs with data but no NAME.done: the controller did not exit cleanly, so the
    driver will repeat them. Not read."""
    return sorted(n for n in recorded(folder) if not (folder / f"{n}.done").exists())


def load_runs(folder: Path) -> list[Run]:
    names = [n for n in recorded(folder) if (folder / f"{n}.done").exists()]
    runs = [load_run(folder, n) for n in names]
    runs.sort(key=lambda r: (rule_order(r.rule), r.start != "stock", r.repeat))
    return runs


def other_attempts(folder: Path) -> list[tuple[str, str]]:
    why = OTHER.get(folder.resolve().name, {})
    return [(p.name, why.get(p.name, "not one of the runs; not read"))
            for p in sorted(folder.iterdir()) if p.is_dir() and not p.name.startswith("boot_")]


def is_fleet(runs: Sequence[Run]) -> bool:
    """More than one pool machine: the fleet runs, with their own tables and wording."""
    return max((r.machines for r in runs), default=0) > 1


# ---------------------------------------------------------------- derived numbers

def late_by_phase(run: Run) -> tuple[int, int, int] | None:
    """Late requests, by arrival, before the first scale-out decision, while that
    replica started, and after it served. Arrival offsets count from the load's
    start, which is a few seconds after control_start; they are used as is."""
    if not run.outs or run.outs[0].serving_s is None:
        return None
    a, b = run.outs[0].decided_s, run.outs[0].serving_s
    out = [0, 0, 0]
    for s, t in zip(run.req.arrivals, run.req.ttft):
        if t is None or t > LATE_S:
            out[0 if s < a else 1 if s < b else 2] += 1
    return out[0], out[1], out[2]


def start_spans(run: Run) -> list[tuple[float, float]]:
    """(decision, served or stopped) of every scale-out; one never closed runs to
    the end of the window."""
    return [(o.decided_s, o.ended_s if o.ended_s is not None else run.window_s)
            for o in run.outs]


def union_s(spans: Sequence[tuple[float, float]]) -> float:
    """Seconds covered by at least one span."""
    total, reach = 0.0, -math.inf
    for a, b in sorted(spans):
        if b <= reach:
            continue
        total += b - max(a, reach)
        reach = b
    return total


def late_while_starting(run: Run) -> tuple[int, int]:
    """Late or failed requests, by arrival: while at least one scale-out was under
    way (decision to serving, or to being stopped), and otherwise."""
    spans = start_spans(run)
    during = other = 0
    for s, t in zip(run.req.arrivals, run.req.ttft):
        if t is None or t > LATE_S:
            if any(a <= s < b for a, b in spans):
                during += 1
            else:
                other += 1
    return during, other


def time_in_service(run: Run) -> dict[int, float]:
    """Seconds of the window with each number of replicas in service."""
    out: dict[int, float] = {}
    n, since = 0, 0.0
    for t, k in run.serving:
        t = min(t, run.window_s)
        out[n] = out.get(n, 0.0) + max(0.0, t - since)
        n, since = k, max(since, t)
    out[n] = out.get(n, 0.0) + max(0.0, run.window_s - since)
    return {k: v for k, v in sorted(out.items()) if v > 0}


def serving_h(run: Run) -> float:
    """Replica-hours in service over the window."""
    return sum(k * s for k, s in time_in_service(run).items()) / 3600


def p99_per_minute(req: Requests) -> list[tuple[float, float]]:
    """(middle of the minute, p99 TTFT of the answered requests that arrived in it)."""
    bins: dict[int, list[float]] = {}
    for s, t in zip(req.arrivals, req.ttft):
        if t is not None:
            bins.setdefault(int(s // 60), []).append(t)
    return [(m + 0.5, percentile(v, 99)) for m, v in sorted(bins.items())]


def rate_per_minute(offsets: Sequence[float]) -> list[float]:
    """Requests per second in each whole minute of the window."""
    counts = [0] * (int(max(offsets) // 60) + 1 if offsets else 0)
    for s in offsets:
        counts[int(s // 60)] += 1
    return [c / 60 for c in counts]


def groups(runs: Sequence[Run]) -> list[list[Run]]:
    out: dict[tuple[str, str], list[Run]] = {}
    for r in runs:
        out.setdefault((r.rule, r.start), []).append(r)
    return list(out.values())


def both(xs: Sequence[float], fmt: str) -> str:
    """The mean, and each value in brackets when there is more than one."""
    if not xs:
        return "--"
    if len(xs) == 1:
        return format(xs[0], fmt)
    return f"{format(statistics.fmean(xs), fmt)} ({', '.join(format(x, fmt) for x in xs)})"


def mean_or_nan(xs: Sequence[float]) -> float:
    return statistics.fmean(xs) if xs else math.nan


# ---------------------------------------------------------------- summary.md

def _row(cells: Sequence[object]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(head: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return [_row(head), _row(["---"] * len(head)), *(_row(r) for r in rows)]


def _poll(r: Run) -> str:
    if not r.ticks:
        return f"{r.poll_s:g}"
    return (f"{r.poll_s:g} (measured {statistics.fmean(r.ticks):.2f}, "
            f"{min(r.ticks):.2f} to {max(r.ticks):.2f})")


def _start_label(rule: str, start: str) -> str:
    return "---" if rule.startswith("static") else start


def _hours(h: object) -> str:
    if isinstance(h, (int, float)) and h != 1:
        return f"{h} hours"
    return f"{h} hour"


def _min(s: float | None) -> str:
    return "--" if s is None else f"{s / 60:.1f}"


def report_rows(runs: Sequence[Run], with_ins: bool = False) -> list[str]:
    """Rows of the report's table (GPU-h, share within 1 s, p99, scale-outs and,
    with_ins, scale-ins), means over repeats."""
    lines = []
    for g in groups(runs):
        r0 = g[0]
        gpu = statistics.fmean(r.gpu_h for r in g)
        within = statistics.fmean(100 * r.req.within / r.req.n for r in g)
        p99 = statistics.fmean(percentile(r.req.answered, 99) for r in g)
        outs = statistics.fmean(len(r.outs) for r in g)
        ins = f" & {statistics.fmean(r.ins for r in g):g}" if with_ins else ""
        lines.append(f"{rule_label(r0.rule)} & {_start_label(r0.rule, r0.start)} & {gpu:.2f} & "
                     f"{within:.1f}\\% & {p99:.2f} & {outs:g}{ins} \\\\")
    return lines


def pool_names(runs: Sequence[Run]) -> list[tuple[str, str]]:
    """(instance id, replica name) of every pool machine, by replica name."""
    seen: dict[str, str] = {}
    for r in runs:
        seen.update(r.pool or {})
    return sorted(seen.items(), key=lambda kv: (kv[1], kv[0]))


def fleet_sections(runs: Sequence[Run]) -> list[str]:
    """The tables only the fleet runs get: each pool machine, every scale-out,
    replicas in service, and late requests while a scale-out was under way."""
    machines = pool_names(runs)
    L = ["", "## Pool machines", "",
         "EC2 running seconds inside the controlled window, and the starts decided for "
         "each machine (before control began too).", ""]
    rows: list[list[object]] = []
    for r in runs:
        cells: list[object] = [f"`{r.name}`"]
        for inst, rep in machines:
            n = sum(o.replica == rep for o in [*r.initial, *r.outs])
            secs = (r.pool_window or {}).get(inst, 0.0)
            cells.append(f"{secs:.1f} ({n} start{'' if n == 1 else 's'})"
                         if inst in (r.pool or {}) else "--")
        cells.append(f"{r.pool_window_s:.1f}")
        rows.append(cells)
    L += _table(["Run", *(f"{rep} ({inst})" for inst, rep in machines), "all pool machines"],
                rows)

    L += ["", "## Every scale-out", "",
          "Minutes since control_start. AWS no capacity: the start was refused, or accepted "
          "and then undone (in brackets); the controller asked again.", ""]
    rows = []
    for r in runs:
        for o in r.outs:
            gave_up = (f"stopped at {_min(o.ended_s)} min before it served"
                       if o.serving_s is None and o.ended_s is not None
                       else "never served" if o.serving_s is None else "")
            rows.append([f"`{r.name}`", o.replica, _min(o.decided_s), _min(o.serving_s),
                         "--" if o.to_serving_s is None else f"{o.to_serving_s:.1f}",
                         f"{o.refusals} ({o.undone})", gave_up])
    L += _table(["Run", "replica", "decision (min)", "serving (min)", "decision to serving (s)",
                 "AWS no capacity (undone)", "note"], rows)

    counts = sorted({k for r in runs for k in time_in_service(r)})
    L += ["", "## Replicas in service", "",
          "From llm-d's endpoints file over the controlled window. In service: replica-hours "
          "in the endpoints file. Not in service: GPU-h minus that (machines starting, "
          "draining or stopping).", ""]
    rows = []
    for r in runs:
        at = time_in_service(r)
        mean = sum(k * s for k, s in at.items()) / r.window_s if r.window_s > 0 else math.nan
        rows.append([f"`{r.name}`", f"{mean:.2f}", max(at, default=0),
                     *(f"{at.get(k, 0.0) / 60:.1f}" for k in counts),
                     f"{r.gpu_h:.3f}", f"{serving_h(r):.3f}", f"{r.gpu_h - serving_h(r):.3f}"])
    L += _table(["Run", "mean in service", "most in service",
                 *(f"minutes with {k}" for k in counts), "GPU-h", "in service (replica-h)",
                 "not in service (h)"], rows)

    L += ["", "## Late requests while a scale-out was under way", "",
          "Late or failed requests by arrival: while at least one scale-out was under way "
          "(decision to serving, or to being stopped), and otherwise.", ""]
    rows = []
    for r in runs:
        during, other = late_while_starting(r)
        rows.append([f"`{r.name}`", len(r.outs), f"{union_s(start_spans(r)) / 60:.1f}",
                     during, other, r.req.over + r.req.rejected + r.req.errors])
    L += _table(["Run", "scale-outs", "minutes with a scale-out under way",
                 "late or failed meanwhile", "late or failed otherwise", "all late or failed"],
                rows)
    return L


def summary_md(folder: Path, runs: Sequence[Run], shown: Sequence[Run] = (),
               fig: Path = FIGURE) -> str:
    fleet = is_fleet(runs)
    meta: dict[str, Any] = {}
    if (folder / "arrivals.json").exists():
        meta = json.loads((folder / "arrivals.json").read_text())
    if fleet:
        most = max(r.fixed + r.machines for r in runs)
        span = _hours(meta["hours"]) if "hours" in meta else "a window"
        title = f"# Real autoscaling of up to {most} replicas over {span} of real arrival times"
    else:
        title = "# Real autoscaling over one hour of real arrival times"
    L: list[str] = [
        title, "",
        f"Written by `python3 -m experiments.analyze_autoscale_real` from {_rel(folder)}; "
        "every number below comes from the files there.", "",
        "## The window", "",
    ]
    if meta:
        L += [f"- Trace: {meta.get('trace')} (Azure LLM inference trace 2024, code service).",
              f"- Window: {meta.get('window_start_utc')} UTC, {_hours(meta.get('hours'))}.",
              f"- Requests in the window: {meta.get('requests_in_window')}; each kept with "
              f"probability {meta.get('keep_probability'):.4f} (seed {meta.get('seed')}), "
              f"{meta.get('requests_kept')} kept.",
              f"- Busiest 5 minutes: {meta.get('raw_peak_rps_5min')} requests/s in the trace, "
              f"{meta.get('kept_peak_rps_5min')} after thinning (target "
              f"{meta.get('target_peak_rps_5min')}).",
              f"- Mean rate after thinning: {meta.get('kept_mean_rps')} requests/s."]
    if runs:
        per_min = rate_per_minute(runs[0].req.arrivals)
        same = all(r.req.arrivals == runs[0].req.arrivals for r in runs)
        L.append(f"- Per minute after thinning: {min(per_min):.2f} to {max(per_min):.2f} "
                 f"requests/s (first minute {per_min[0]:.2f}, last {per_min[-1]:.2f}). "
                 + (f"Every run sent the same {runs[0].req.n} requests at the same offsets."
                    if same else "The runs did NOT all send the same arrival times."))
    L += ["", "## Runs", "",
          "Used: " + ", ".join(f"`{r.name}`" for r in runs) + ".", "",
          "Not used (other attempts, kept in their own folders):", ""]
    L += [f"- `{n}/`: {why}." for n, why in other_attempts(folder)]
    L += [f"- `{n}`: not finished (no `{n}.done`); not read." for n in unfinished(folder)]

    if fleet:
        names = ", ".join(rep for _, rep in pool_names(runs))
        L += ["", "## Per run", "",
              f"GPU-h counts replica 0 for the whole controlled window and each pool machine "
              f"({names}) for its EC2 running time inside it. TTFT is over all requests of "
              f"the window. Late: TTFT over 1 s.", ""]
        machine = "pool machines"
    else:
        L += ["", "## Per run", "",
              "GPU-h counts replica 0 for the whole controlled window and replica 1's machine "
              "for its EC2 running time inside it. TTFT is over all requests of the hour. "
              "Late: TTFT over 1 s.", ""]
        machine = "replica 1"
    rows: list[list[object]] = []
    for r in runs:
        q = r.req
        rows.append([
            f"`{r.name}`", f"{r.gpu_h:.3f}",
            f"{r.recorded_gpu_h:.4f}" if r.recorded_gpu_h is not None else "--",
            f"{r.window_s:.1f}", f"{r.pool_window_s:.1f}", f"{r.pool_total_s:.1f}", q.n,
            f"{percentile(q.answered, 50):.3f}", f"{percentile(q.answered, 99):.3f}",
            f"{q.over} ({100 * q.over / q.n:.2f}%)", f"{100 * q.within / q.n:.2f}%",
            f"{q.rejected} / {q.errors}", len(r.outs), r.ins,
            both(r.to_serving, ".1f"), sum(o.refusals for o in r.outs), _poll(r)])
    L += _table(["Run", "GPU-h", "GPU-h, controller's record", "window (s)",
                 f"{machine} running in window (s)", f"{machine} running in all (s)",
                 "requests", "p50 TTFT (s)", "p99 TTFT (s)", "late", "within 1 s",
                 "no first token (503 / other)", "scale-outs", "scale-ins",
                 "decision to serving (s)", "AWS refusals", "poll interval (s)"], rows)

    L += ["", "## Per rule and start", "",
          "The mean over repeats; each repeat's value in brackets, in repeat order.", ""]
    rows = []
    for g in groups(runs):
        r0 = g[0]
        rows.append([
            rule_label(r0.rule), r0.start, ", ".join(str(r.repeat) for r in g),
            both([r.gpu_h for r in g], ".3f"),
            both([percentile(r.req.answered, 50) for r in g], ".3f"),
            both([percentile(r.req.answered, 99) for r in g], ".2f"),
            both([float(r.req.over) for r in g], "g"),
            both([100 * r.req.over / r.req.n for r in g], ".2f"),
            both([100 * r.req.within / r.req.n for r in g], ".2f"),
            both([float(r.req.rejected + r.req.errors) for r in g], "g"),
            both([float(len(r.outs)) for r in g], "g"), both([float(r.ins) for r in g], "g"),
            both([mean_or_nan(r.to_serving) for r in g if r.to_serving], ".1f"),
            both([statistics.fmean(r.ticks) for r in g if r.ticks], ".2f")])
    L += _table(["Rule", "Start", "repeats", "GPU-h", "p50 TTFT (s)", "p99 TTFT (s)",
                 "late (count)", "late (%)", "within 1 s (%)", "no first token",
                 "scale-outs", "scale-ins", "decision to serving (s)", "poll interval (s)"], rows)

    if fleet:
        L += fleet_sections(runs)
        L += [""]
    else:
        L += ["", "## When the late requests arrived", "",
              "Runs with a scale-out. Minutes since control_start; requests by arrival time.",
              ""]
        rows = []
        for r in runs:
            ph = late_by_phase(r)
            if ph is None:
                continue
            o = r.outs[0]
            assert o.serving_s is not None
            v = r.views[0] if r.views else {}
            rows.append([f"`{r.name}`", f"{o.decided_s / 60:.1f}", f"{o.serving_s / 60:.1f}",
                         v.get("arrival_rate", "--"), v.get("waiting_per_active", "--"),
                         ph[0], ph[1], ph[2], r.req.over + r.req.rejected + r.req.errors])
        L += _table(["Run", "decision (min)", "serving (min)", "rate seen (req/s)",
                     "waiting per replica seen", "late before the decision",
                     "late while replica 1 starts", "late after it serves",
                     "all late or failed"], rows)
        L += [""]
    L += ["The rules' settings, from each log's `config` event (`startup_s` is the "
          "look-ahead the predictive rule was given):", ""]
    L += [f"- `{r.name}`: " + ", ".join(f"{k} {v}" for k, v in r.settings.items()
                                        if k != "name" and (k != "startup_s" or
                                                            r.rule == "predictive"))
          for r in runs if r.rule in ("threshold", "predictive")]

    starts0 = [(r, o) for r in runs for o in r.initial]
    if starts0:
        sizes = sorted({int(r.rule[len("static"):]) for r, _ in starts0
                        if r.rule.startswith("static")})
        which = (f"the fixed fleet of {WORDS.get(sizes[0], str(sizes[0]))}" if len(sizes) == 1
                 else "the fixed fleets")
        L += ["", f"Starts before control began ({which}): " + "; ".join(
            f"`{r.name}`{f' {o.replica}' if fleet else ''} decision to serving "
            f"{o.to_serving_s:.1f} s" for r, o in starts0 if o.to_serving_s is not None) + "."]

    L += ["", "## Check against the load generator's own summary", "",
          "The load generator leaves out the first 10% of requests; the tables above do not.", ""]
    rows = [[f"`{r.name}`", int(r.tool.get("n", 0)), f"{r.tool.get('ttft_p50', math.nan):.3f}",
             f"{r.tool.get('ttft_p99', math.nan):.3f}", int(r.tool.get("rejected", 0)),
             int(r.tool.get("errors", 0)), f"{percentile(r.req.answered, 99):.3f}"]
            for r in runs]
    L += _table(["Run", "requests kept", "p50 (s)", "p99 (s)", "503", "other errors",
                 "p99 over all requests (s)"], rows)

    L += ["", "## Rows for the report's table", ""]
    if fleet:
        L += ["Rule & Start & GPU-h & within 1 s & p99 (s) & scale-outs & scale-ins, means "
              "over repeats:", "", "```latex", *report_rows(runs, with_ins=True), "```", ""]
    else:
        L += ["Rule & Start & GPU-h & within 1 s & p99 (s) & scale-outs, means over repeats:",
              "", "```latex", *report_rows(runs), "```", ""]

    L += ["## Notes", ""]
    L += fleet_notes(runs) if fleet else hour_notes(runs)
    L += [f"- {text}" for name, text in RUN_NOTES.get(folder.resolve().name, {}).items()
          if any(r.name == name for r in runs)]
    L.append("- The load generator is started over SSH right after the controller touches "
             "its ready file, so the load begins a few seconds after `control_start`. Minutes "
             "in the figure and in the late-request table count from `control_start` for the "
             "controller and from the load's start for requests.")
    for r in runs:
        n = sum(o.refusals for o in r.outs)
        if n and not fleet:
            L.append(f"- `{r.name}`: AWS accepted the start of replica 1 and then undid it "
                     f"{n} time(s) (no capacity); the controller asked again. Its decision to "
                     f"serving includes that wait.")
        elif n:
            undone = sum(o.undone for o in r.outs)
            L.append(f"- `{r.name}`: AWS had no capacity for a start {n} time(s) ({n - undone} "
                     f"refused, {undone} accepted and then undone); the controller asked "
                     f"again. Where such a start served, its decision to serving includes "
                     f"that wait.")
    if shown:
        L.append(f"- Figure ({_rel(fig)}): " + " and ".join(f"`{r.name}`" for r in shown) + ".")
    return "\n".join(L) + "\n"


def hour_notes(runs: Sequence[Run]) -> list[str]:
    """Notes on the 1-hour runs (one pool machine)."""
    L = []
    started = [r for r in runs if r.recorded_gpu_h is not None and r.pool_total_s > 0]
    alone = [r for r in runs if r.recorded_gpu_h is not None and r.pool_total_s == 0]
    if started:
        gaps = [r.recorded_gpu_h - r.gpu_h for r in started if r.recorded_gpu_h is not None]
        L.append(f"- GPU-hours: the controller's record (`summary.json`) runs to its `end` "
                 f"event. In the runs that started replica 1 that came about 300 s after "
                 f"`shutdown`, because the controller waits up to 300 s to see the machine "
                 f"stopped and replica 0 counts meanwhile; there the record is "
                 f"{min(gaps):.3f} to {max(gaps):.3f} GPU-h above the count used here, which "
                 f"ends at `shutdown` in every run."
                 + (" In " + ", ".join(f"`{r.name}`" for r in alone) + " (no machine "
                    "started) the two agree." if alone else ""))
    if runs and not any(r.ins for r in runs):
        tail = statistics.fmean(r.window_s - max(r.req.arrivals) for r in runs)
        calm = sorted({float(v) for r in runs for k, v in r.settings.items()
                       if k in ("stable_in_s", "scale_in_delay_s")})
        L.append(f"- No run scaled in. The load rises through the hour, and after the last "
                 f"arrival the controller ran only {tail:.0f} s more"
                 + (f"; the rules want {' or '.join(f'{c:g}' for c in calm)} s of low load "
                    f"before they remove a replica." if calm else "."))
    return L


def fleet_notes(runs: Sequence[Run]) -> list[str]:
    """Notes on the fleet runs (several pool machines)."""
    L = []
    started = [r for r in runs if r.recorded_gpu_h is not None and r.pool_total_s > 0]
    alone = [r for r in runs if r.recorded_gpu_h is not None and r.pool_total_s == 0]
    if started:
        gaps = [r.recorded_gpu_h - r.gpu_h for r in started if r.recorded_gpu_h is not None]
        after = [r.end_after_s for r in started if r.end_after_s is not None]
        when = (f"came {min(after):.0f} to {max(after):.0f} s after `shutdown`" if after
                else "has no `shutdown` to compare with")
        L.append(f"- GPU-hours: the controller's record (`summary.json`) runs to its `end` "
                 f"event. In the runs that started a pool machine that {when}, because the "
                 f"controller waits to see the machines stopped and replica 0 counts "
                 f"meanwhile; there the record is {min(gaps):.3f} to {max(gaps):.3f} GPU-h "
                 f"above the count used here, which ends at `shutdown` in every run."
                 + (" In " + ", ".join(f"`{r.name}`" for r in alone) + " (no machine "
                    "started) the two agree." if alone else ""))
    if runs and not any(r.ins for r in runs):
        tail = statistics.fmean(r.window_s - max(r.req.arrivals) for r in runs)
        L.append(f"- No run scaled in. After the last arrival the controller ran "
                 f"{tail:.0f} s more.")
    else:
        n, k = sum(r.ins for r in runs), sum(r.ins_starting for r in runs)
        L.append(f"- Scale-ins: {n} in all, {k} of them of a replica still starting, whose "
                 f"machine was stopped at once.")
    for r in runs:
        for o in r.outs:
            if o.serving_s is None:
                end = (f"was stopped at minute {_min(o.ended_s)}" if o.ended_s is not None
                       else "was still starting when the log ends")
                L.append(f"- `{r.name}`: the start of {o.replica} decided at minute "
                         f"{_min(o.decided_s)} never served; it {end}.")
    return L


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------- figure

INK, MUTED, GRID = "#191919", "#5c5c5c", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
COLUMN = 3.25  # inches, one column of the paper


def _style(plt: Any) -> None:
    """The look of experiments/make_paper_figures.py."""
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


def figure(shown: Sequence[Run], path: Path) -> Path:
    """Three panels over the window: arrivals per minute; replicas serving; p99 TTFT
    per minute. One line per run in `shown` (two runs: stock and best start). Each
    panel has one y-axis. With one pool machine, the first scale-out is marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter

    fleet = is_fleet(shown)
    _style(plt)
    colours = [ORANGE, BLUE]
    fig, axes = plt.subplots(3, 1, figsize=(COLUMN, 3.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 0.75, 1.2]})
    end = max(max(r.window_s for r in shown) / 60, max(shown[0].req.arrivals) / 60)
    for ax in axes:
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)

    rate = rate_per_minute(shown[0].req.arrivals)
    ax = axes[0]
    ax.step(range(len(rate) + 1), [*rate, rate[-1]], where="post", color=INK, linewidth=0.9)
    ax.set_ylim(0, math.ceil(max(rate) / 2 + 0.5) * 2)
    ax.set_yticks(range(0, int(ax.get_ylim()[1]) + 1, 4 if fleet and max(rate) > 8 else 2))
    ax.set_ylabel("Arrivals (req/s)")

    ax = axes[1]
    for k, (r, c) in enumerate(zip(shown, colours)):
        pts = [(t, n) for t, n in r.serving if t <= r.window_s]  # after shutdown: not shown
        if pts:
            pts.append((r.window_s, pts[-1][1]))
        ax.step([t / 60 for t, _ in pts], [n for _, n in pts], where="post", color=c,
                linewidth=1.6 if k == 0 else 1.0, label=_label(r))
        # Decision to serving, as a bar at its own height (one pool machine only).
        for o in [] if fleet else r.outs[:1]:
            if o.serving_s is None:
                continue
            y = 1.7 - 0.35 * k
            ax.plot([o.decided_s / 60, o.serving_s / 60], [y, y], color=c, linewidth=2.2,
                    solid_capstyle="butt")
            ax.annotate(f"{(o.serving_s - o.decided_s) / 60:.1f} min to serve",
                        (o.decided_s / 60, y), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=6.5, color=c)
    decided = [] if fleet else [o.decided_s / 60 for r in shown for o in r.outs]
    if decided:
        d = min(decided)
        ax.axvline(d, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
        ax.annotate("scale-out decision", (d, 0.4), xytext=(-3, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=6.5, color=MUTED)
    if fleet:
        most = max(r.fixed + r.machines for r in shown)
        ax.set_ylim(0, most + 0.5)
        ax.set_yticks(range(0, most + 1))
    else:
        ax.set_ylim(0, 2.5)
        ax.set_yticks([0, 1, 2])
    ax.set_ylabel("Replicas")

    ax = axes[2]
    lo, hi = math.inf, 0.0
    for r, c in zip(shown, colours):
        p99 = p99_per_minute(r.req)
        ax.plot([m for m, _ in p99], [v for _, v in p99], color=c, linewidth=0.9,
                marker="o", markersize=1.6)
        lo, hi = min([lo, *(v for _, v in p99)]), max([hi, *(v for _, v in p99)])
    ax.axhline(LATE_S, color=INK, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.set_yscale("log")
    marks = (0.3, 0.5, 1, 2, 3, 5, 10, 20, 50) + ((100, 200, 500) if fleet else ())
    ax.set_yticks([t for t in marks if lo * 0.8 <= t <= hi * 1.25])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("p99 TTFT (s)")
    ax.set_xlabel("Minutes since the start of the window" if fleet
                  else "Minutes since the start of the hour")
    ax.set_xlim(0, end)
    ax.set_xticks(range(0, int(end) + 1, 30 if fleet and end > 90 else 10))

    fig.subplots_adjust(hspace=0.22, top=0.92)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.55, 0.92), frameon=False, handlelength=1.4,
               columnspacing=1.0)
    fig.align_ylabels(axes)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _label(r: Run) -> str:
    return f"{rule_label(r.rule)}, {r.start} start (run {r.repeat})"


def pick(runs: Sequence[Run], rule: str = "threshold") -> list[Run]:
    """The first repeat of the rule with each start, stock first."""
    out = []
    for start in ("stock", "best"):
        found = [r for r in runs if r.rule == rule and r.start == start]
        if found:
            out.append(min(found, key=lambda r: r.repeat))
    return out


# ---------------------------------------------------------------- main

def main(argv: Sequence[str] | None = None,
         draw: Callable[[Sequence[Run], Path], Path] = figure, out: Path | None = None) -> None:
    p = argparse.ArgumentParser(prog="python3 -m experiments.analyze_autoscale_real",
                                description="Summary and figure of the real autoscaling runs.")
    p.add_argument("run_dir", nargs="?", type=Path, help=f"default {_rel(RUNS)}")
    p.add_argument("--dir", type=Path, dest="dir_flag", help="the same as RUN_DIR")
    p.add_argument("--figure", type=Path,
                   help="default paper/figures/autoscale_real.pdf for the 1-hour runs, "
                        "else paper/figures/<RUN_DIR's name>.pdf")
    a = p.parse_args(list(sys.argv[1:] if argv is None else argv))
    if a.run_dir is not None and a.dir_flag is not None and a.run_dir != a.dir_flag:
        p.error("give the run directory once")
    folder: Path = a.dir_flag or a.run_dir or RUNS
    fig: Path = a.figure or out or figure_path(folder)
    runs = load_runs(folder)
    if not runs:
        raise SystemExit(f"no runs in {folder}")
    shown = pick(runs)
    if len(shown) == 2:
        print(draw(shown, fig))
    else:
        shown = []
    path = folder / "summary.md"
    path.write_text(summary_md(folder, runs, shown, fig))
    print(path)


if __name__ == "__main__":
    main()
