"""Real autoscaling over real arrival times: one pool machine for one hour (report
section 'Real Autoscaling'), or a fleet of several pool machines (the paper).

    python3 -m experiments.analyze_autoscale_real [RUN_DIR]   # default results/autoscale_1h
    python3 -m experiments.analyze_autoscale_real --dir results/autoscale_fleet
    python3 -m experiments.analyze_autoscale_real --dir D --figure F.pdf --frontier G.pdf

Reads the runs that experiments/llmd/gpu_night.sh made, each named
<rule>_<start>_<repeat> (rule: threshold, predictive, or staticN for a fixed
fleet of N replicas), or <rule>-<variant>_<start>_<repeat> for a rule run at
other settings (predictive-h1.0_best_2: headroom 1.0; the letters are listed
at VARIANT_KEYS):

    <name>.jsonl           the controller's event log (experiments/controller.py)
    scale_<name>.csv       one row per request: arrival offset, HTTP status, TTFT
    scale_<name>.summary   the load generator's own summary (last 90% of requests)
    arrivals.json          the trace window the arrival times come from

and writes

    RUN_DIR/summary.md                 per run, and per rule, variant and start
    paper/figures/autoscale_real.pdf   for results/autoscale_1h; for any other
                                       RUN_DIR, paper/figures/<RUN_DIR's name>.pdf:
                                       arrivals, replicas serving and p99 TTFT per minute
    paper/figures/autoscale_frontier.pdf   fleet runs only (for results/autoscale_fleet;
                                       for any other RUN_DIR, <RUN_DIR's name>_frontier.pdf,
                                       next to the figure above): GPU-hours against the
                                       requests not answered within 1 s, one point per
                                       rule, variant and start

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
* Cut off: an answer that began (HTTP 200 and a first token) but ended before
  the server's last chunk, which carries the token counts (so the request's
  row has 0 prompt tokens). It is what a request sees when its replica's
  machine stops under it. It counts as not answered within 1 s, whatever its
  TTFT. Only told where the server sends token counts at all.
* Scale-out: a `decision` to start a replica after `control_start` (a fixed
  fleet starts its pool replicas before it). Decision to serving: from that
  decision to the `added` event, when the replica is in llm-d's endpoints
  file. A start that is stopped before it serves has none.
* Scale-in: a `decision` to remove a replica after `control_start`, also one
  still starting (its machine is then stopped at once). What follows it comes
  from the controller's `drain`, `drained`, `stop`, `ec2_state` and `removed`
  events, or from `kept` when the removal was given up because llm-d's
  endpoints file could not be written.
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from experiments.controller import read_log, running_seconds
from experiments.loadgen import percentile

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "autoscale_1h"
FIGURES = ROOT / "paper" / "figures"
FIGURE = FIGURES / "autoscale_real.pdf"
FLEET = "autoscale_fleet"  # the fleet runs' default folder (gpu_night.sh, phase fleet)
FRONTIER = FIGURES / "autoscale_frontier.pdf"
LATE_S = 1.0

_SETTING = r"[a-z]\d+(?:\.\d+)?"
NAME = re.compile(rf"^(static\d+|threshold|predictive)(?:-({_SETTING}(?:\+{_SETTING})*))?"
                  r"_(stock|best)_(\d+)$")
RULES = {"threshold": "Threshold", "predictive": "Predictive"}
# A variant's letters (variant_args in experiments/llmd/gpu_night.sh) and the setting each
# one changes, as the controller's `config` event names it. `d` is the time a lower target
# must hold before a replica is removed: stable_in_s (threshold), scale_in_delay_s (predictive).
VARIANT_KEYS = {"h": "headroom", "r": "per_replica_rps", "q": "queue_hi", "c": "cooldown_out_s"}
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


def variant_settings(rule: str, variant: str) -> dict[str, float]:
    """The settings a variant names: 'h1.0+d120' of the predictive rule is
    {'headroom': 1.0, 'scale_in_delay_s': 120.0}. A letter not in VARIANT_KEYS is kept."""
    out: dict[str, float] = {}
    for part in filter(None, variant.split("+")):
        hold = "stable_in_s" if rule == "threshold" else "scale_in_delay_s"
        out[hold if part[0] == "d" else VARIANT_KEYS.get(part[0], part[0])] = float(part[1:])
    return out


def variant_order(variant: str) -> tuple[tuple[str, float], ...]:
    """The plain rule first, then its variants by letter and number, setting by setting
    as the name has them (h1.0, h1.0+d120, h1.4)."""
    return tuple((part[0], float(part[1:])) for part in filter(None, variant.split("+")))


def group_label(rule: str, variant: str) -> str:
    return rule_label(rule) + (f", {variant}" if variant else "")


def figure_path(folder: Path) -> Path:
    """paper/figures/autoscale_real.pdf for the 1-hour runs, else the folder's name."""
    name = folder.resolve().name
    return FIGURE if name == RUNS.name else FIGURES / f"{name}.pdf"


def frontier_path(folder: Path, fig: Path | None = None) -> Path:
    """autoscale_frontier.pdf for the fleet runs' default folder, else the folder's name
    and _frontier, next to the folder's other figure (`fig`, default figure_path)."""
    name = folder.resolve().name
    there = (fig or figure_path(folder)).parent
    return there / (FRONTIER.name if name == FLEET else f"{name}_frontier.pdf")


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
class Removal:
    """One decision to remove a replica, and what the controller logged until its
    machine was stopped. Times are seconds since control_start."""

    replica: str
    decided_s: float
    served_s: float | None  # how long it had been in service; None: it was still starting
    load: float | None = None  # requests waiting or running on it at the decision
    drain_s: float | None = None  # how long the controller waited for it to empty
    empty: bool | None = None  # it held no request when that wait ended
    stop_s: float | None = None  # the stop request
    left_running_s: float | None = None  # EC2 first reported it out of "running"
    removed_s: float | None = None  # EC2 reported it stopped
    arrived: float | None = None  # requests that reached it after it left the endpoints file
    last_arrival_s: float | None = None  # ... the last of them, seconds after it left the file
    kept_s: float | None = None  # given up then: the replica went on serving
    kept_why: str | None = None  # ... and why, as the controller logged it
    why: str | None = None  # why the machine was stopped, from the `stop` event

    @property
    def kept(self) -> bool:
        return self.kept_s is not None


@dataclass(frozen=True)
class Requests:
    arrivals: list[float]  # offset of each request, seconds since the load started
    ttft: list[float | None]  # None: no first token
    rejected: int  # HTTP 503
    errors: int  # any other failure
    status: list[str] = field(default_factory=list)  # each request's HTTP status
    cut: list[bool] = field(default_factory=list)  # each request: its answer was cut off
    ended: list[float | None] = field(default_factory=list)  # offset at which each one ended

    @property
    def n(self) -> int:
        return len(self.arrivals)

    @property
    def answered(self) -> list[float]:
        return [t for t in self.ttft if t is not None]

    @property
    def over(self) -> int:
        return sum(t > LATE_S for t in self.answered)

    def is_cut(self, i: int) -> bool:
        return i < len(self.cut) and self.cut[i]

    def bad(self, i: int) -> bool:
        """Request i was not answered in full within 1 s: no first token, a late one,
        or an answer cut off."""
        t = self.ttft[i]
        return t is None or t > LATE_S or self.is_cut(i)

    @property
    def within(self) -> int:
        return sum(not self.bad(i) for i in range(self.n))

    @property
    def missed(self) -> int:
        """Late or failed: every request that is not `within`."""
        return self.n - self.within

    @property
    def cut_off(self) -> int:
        return sum(self.cut)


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
    ins: int  # scale-ins: decisions to remove a replica that were not given up (`kept`)
    req: Requests
    tool: dict[str, float]  # the load generator's summary
    serving: list[tuple[float, int]]  # (seconds since control_start, replicas serving)
    settings: dict[str, Any]  # the rule's settings, and the look-ahead it was given
    views: list[dict[str, Any]]  # what the rule saw at each tick that started a replica
    pool: dict[str, str] | None = None  # instance id -> replica name, from `config`
    pool_window: dict[str, float] | None = None  # instance id -> running seconds in the window
    ins_starting: int = 0  # scale-ins of a replica that was still starting
    given_up: int = 0  # removals given up: the replica was kept in service
    end_after_s: float | None = None  # `shutdown` to the controller's `end`
    variant: str = ""  # the rule's other settings, as the run's name has them ('' if none)
    removals: tuple[Removal, ...] = ()  # every scale-in

    @property
    def gpu_h(self) -> float:
        return (self.fixed * self.window_s + self.pool_window_s) / 3600

    @property
    def to_serving(self) -> list[float]:
        return [o.to_serving_s for o in self.outs if o.to_serving_s is not None]

    @property
    def machines(self) -> int:
        return len(self.pool or {})

    @property
    def missed_pct(self) -> float:
        """Requests not answered within 1 s (late, cut off, or no first token), in percent."""
        return 100 * self.req.missed / self.req.n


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


def removals(records: Sequence[dict[str, Any]], t0: float) -> list[Removal]:
    """Every decision to remove a replica after t0, with what the controller logged
    about it until the machine was stopped (or until the log ends)."""
    since: dict[str, float] = {}  # replica -> when it was added
    cur: dict[str, dict[str, Any]] = {}  # replica -> its removal under way
    out: list[dict[str, Any]] = []
    for r in records:
        ev, rep = r.get("event"), str(r.get("replica", ""))
        at = float(r["t"]) - t0
        if ev == "added":
            since[rep] = at
        elif ev == "decision" and r.get("action") == "remove" and at >= 0:
            cur[rep] = {"replica": rep, "decided_s": at, "load": r.get("load"),
                        "served_s": at - since[rep] if rep in since else None}
            out.append(cur[rep])
        elif rep and rep in cur:
            d = cur[rep]
            if ev == "drained":
                d["drain_s"], d["empty"] = r.get("waited_s"), r.get("empty")
                d["arrived"], d["last_arrival_s"] = r.get("arrived"), r.get("last_arrival_s")
            elif ev == "kept":
                d["kept_s"], d["kept_why"] = at, r.get("why")
                del cur[rep]
            elif ev == "stop":
                d.setdefault("stop_s", at)
                d.setdefault("why", r.get("why"))
            elif ev == "ec2_state" and r.get("to") in ("stopping", "stopped"):
                d.setdefault("left_running_s", at)
            elif ev == "removed":
                d["removed_s"] = at
                del cur[rep]
        if ev in ("stop", "removed"):
            since.pop(rep, None)  # out of service, whatever the reason
    return [Removal(**d) for d in out]


def requests_between(req: Requests, a: float, b: float) -> tuple[int, int, int, int]:
    """Requests that arrived in [a, b): all of them, the late ones, those refused
    (HTTP 503) and those that failed otherwise."""
    n = late = refused = failed = 0
    for i, (s, t) in enumerate(zip(req.arrivals, req.ttft)):
        if not a <= s < b:
            continue
        n += 1
        if t is None:
            is_503 = i < len(req.status) and req.status[i] == "503"
            refused, failed = refused + is_503, failed + (not is_503)
        elif t > LATE_S:
            late += 1
    return n, late, refused, failed


def under_way_between(req: Requests, a: float, b: float) -> tuple[int, int]:
    """Requests under way at some moment of [a, b) that were not answered in full,
    whenever they arrived: those with no first token, and those cut off. A request
    is under way from its arrival to the end of its answer (to its arrival alone
    where the file does not say when it ended)."""
    failed = cut = 0
    for i, (s, t) in enumerate(zip(req.arrivals, req.ttft)):
        end = req.ended[i] if i < len(req.ended) else None
        if s >= b or (s if end is None else max(s, end)) < a:
            continue
        if t is None:
            failed += 1
        elif req.is_cut(i):
            cut += 1
    return failed, cut


def _number(text: str | None) -> float | None:
    try:
        return float(text) if text not in (None, "", "None") else None
    except ValueError:
        return None


def read_requests(path: Path) -> Requests:
    arrivals: list[float] = []
    ttft: list[float | None] = []
    status: list[str] = []
    ended: list[float | None] = []
    tokens: list[float] = []
    rejected = errors = 0
    with path.open() as f:
        for row in csv.DictReader(f):
            arrivals.append(float(row["scheduled"]))
            status.append(row["status"])
            total = _number(row.get("total_s"))
            ended.append(None if total is None else arrivals[-1] + total)
            tokens.append(_number(row.get("prompt_tokens")) or 0.0)
            if row["status"] == "200" and row["ttft_s"] not in ("", "None"):
                ttft.append(float(row["ttft_s"]))
                continue
            ttft.append(None)
            if row["status"] == "503":
                rejected += 1
            else:
                errors += 1
    # The server's last chunk carries the token counts, so an answer without them ended
    # before its end. That can only be told where some answer has them.
    counts = any(k > 0 for k, t in zip(tokens, ttft) if t is not None)
    cut = [counts and t is not None and k == 0 for k, t in zip(tokens, ttft)]
    return Requests(arrivals, ttft, rejected, errors, status, cut, ended)


def load_run(folder: Path, name: str) -> Run:
    m = NAME.match(name)
    if m is None:
        raise ValueError(f"{name}: not <rule>_<start>_<repeat> or "
                         "<rule>-<variant>_<start>_<repeat>")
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
    gone = removals(records, t0)
    given_up = sum(x.kept for x in gone)
    summary = _first(records, "summary")
    tool: dict[str, float] = {}
    tool_path = folder / f"scale_{name}.summary"
    if tool_path.exists():
        lines = [x for x in tool_path.read_text().splitlines() if x.startswith("{")]
        if lines:
            tool = {k: float(v) for k, v in json.loads(lines[-1]).items()}
    window = running_seconds(records, (t0, t1))
    return Run(
        name=name, rule=m[1], variant=m[2] or "", start=m[3], repeat=int(m[4]),
        poll_s=float(cfg.get("fleet", {}).get("tick_s", math.nan)),
        ticks=[b - a for a, b in zip(ticks, ticks[1:])],
        window_s=t1 - t0, fixed=len(cfg.get("fixed", [])),
        pool_window_s=sum(window.values()),
        pool_total_s=sum(running_seconds(records).values()),
        recorded_gpu_h=float(summary["gpu_hours_window"]) if summary else None,
        initial=initial, outs=outs, ins=ins - given_up, given_up=given_up,
        req=read_requests(folder / f"scale_{name}.csv"), tool=tool,
        serving=[(max(0.0, float(r["t"]) - t0), len(r["names"])) for r in records
                 if r.get("event") == "endpoints"],
        settings={**cfg.get("rule", {}), "startup_s": cfg.get("fleet", {}).get("startup_s")},
        views=[dict(r.get("view", {})) for r in records if r.get("event") == "tick"
               and str(r.get("action", "")).startswith("start")],
        pool={str(k): str(v) for k, v in cfg.get("pool", {}).items()},
        pool_window=window, ins_starting=ins_starting,
        end_after_s=float(end["t"]) - float(stop["t"]) if stop and end else None,
        removals=tuple(gone))


def recorded(folder: Path) -> list[str]:
    return [p.stem for p in folder.glob("*.jsonl")
            if NAME.match(p.stem) and (folder / f"scale_{p.stem}.csv").exists()]


def unfinished(folder: Path) -> list[str]:
    """Runs with a log but no NAME.done: the controller did not exit cleanly, or the run
    ended before its load did (it then has no request file either). The driver will
    repeat them. Not read."""
    return sorted(p.stem for p in folder.glob("*.jsonl")
                  if NAME.match(p.stem) and not (folder / f"{p.stem}.done").exists())


def earlier_attempts(folder: Path) -> list[tuple[str, str]]:
    """(log file, run name) of each attempt the driver set aside when it ran a run again:
    it renames the run's files to NAME.jsonl.attempt_HHMMSS and so on. Not read."""
    out = []
    for p in sorted(folder.glob("*.jsonl.attempt_*")):
        name = p.name.split(".jsonl.attempt_")[0]
        if NAME.match(name):
            out.append((p.name, name))
    return out


def load_runs(folder: Path) -> list[Run]:
    names = [n for n in recorded(folder) if (folder / f"{n}.done").exists()]
    runs = [load_run(folder, n) for n in names]
    runs.sort(key=lambda r: (rule_order(r.rule), r.start != "stock", variant_order(r.variant),
                             r.repeat))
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
    for i, s in enumerate(run.req.arrivals):
        if run.req.bad(i):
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
    for i, s in enumerate(run.req.arrivals):
        if run.req.bad(i):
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
    """The repeats of each rule, variant and start."""
    out: dict[tuple[str, str, str], list[Run]] = {}
    for r in runs:
        out.setdefault((r.rule, r.variant, r.start), []).append(r)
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


def _num(x: float | None, fmt: str) -> str:
    return "--" if x is None else format(x, fmt)


def setting_keys(runs: Sequence[Run], rule: str) -> list[str]:
    """What tells one row of the cost table from another of the same rule: a fixed
    fleet's size; else the settings that this folder's variants of the rule change,
    and the predictive rule's look-ahead."""
    if rule.startswith("static"):
        return ["n"]
    keys = sorted({k for r in runs if r.rule == rule
                   for k in variant_settings(rule, r.variant)})
    return keys + (["startup_s"] if rule == "predictive" else [])


def _setting(v: object) -> str:
    return "?" if v is None else f"{v:g}" if isinstance(v, (int, float)) else str(v)


def _values(g: Sequence[Run], key: str) -> list[str]:
    """The setting's value in each repeat's `config` event, each different value once."""
    seen: list[str] = []
    for r in g:
        text = _setting(r.settings.get(key))
        if text not in seen:
            seen.append(text)
    return seen


def differing(g: Sequence[Run]) -> list[str]:
    """The settings that are not the same in every repeat of the group: any setting of
    the rule, and the predictive rule's look-ahead."""
    keys: list[str] = []
    for r in g:
        for k in r.settings:
            if k not in keys and k != "name" and (k != "startup_s" or r.rule == "predictive"):
                keys.append(k)
    return [k for k in keys if len(_values(g, k)) > 1]


def settings_cell(g: Sequence[Run], keys: Sequence[str]) -> str:
    """The values of `keys` in the group's `config` events, and of any other setting
    in which its repeats differ; each value, where they differ."""
    shown = [*keys, *(k for k in differing(g) if k not in keys)]
    return ", ".join(f"{k} {' / '.join(_values(g, k))}" for k in shown) or "--"


def cost_section(runs: Sequence[Run]) -> list[str]:
    """Cost against lateness: one row per rule, variant and start."""
    L = ["", "## Cost against lateness", "",
         "One row per rule, variant and start: the mean over repeats, each repeat's value in "
         "brackets, in repeat order. Late: TTFT over 1 s. Within 1 s: answered in full with "
         "a first token within 1 s. Late or failed: all the others (late, no first token, or "
         "cut off); the figure of cost against lateness, where one is drawn, plots it against "
         "GPU-h. Scale-ins: removals that were carried out, not those given up. Settings, "
         "from the logs' `config` events: a fixed fleet's size (`n`), what the variants of "
         "the rule change, the predictive rule's look-ahead (`startup_s`), and any other "
         "setting in which the repeats of a row differ (`a / b`).", ""]
    rows: list[list[object]] = []
    for g in groups(runs):
        r0 = g[0]
        rows.append([
            rule_label(r0.rule), r0.variant or "--", r0.start,
            ", ".join(str(r.repeat) for r in g),
            both([r.gpu_h for r in g], ".3f"),
            both([100 * r.req.over / r.req.n for r in g], ".2f"),
            both([100 * r.req.within / r.req.n for r in g], ".2f"),
            both([r.missed_pct for r in g], ".2f"),
            both([percentile(r.req.answered, 99) for r in g], ".2f"),
            both([float(len(r.outs)) for r in g], "g"), both([float(r.ins) for r in g], "g"),
            settings_cell(g, setting_keys(runs, r0.rule))])
    return L + _table(["Rule", "Variant", "Start", "repeats", "GPU-h", "late (%)",
                       "within 1 s (%)", "late or failed (%)", "p99 TTFT (s)", "scale-outs",
                       "scale-ins", "settings"], rows)


KEPT_WHY = "llm-d's endpoints file could not be written"  # a `kept` event that says no more


def scale_in_section(runs: Sequence[Run]) -> list[str]:
    """Every scale-in: when, which replica, how long it had served, its drain, how long
    its machine took to stop, and the requests that arrived meanwhile."""
    L = ["", "## Every scale-in", "",
         "Minutes since control_start. Had served: from the replica's `added` to the "
         "decision; `--` for a replica still starting, whose machine is stopped at once. "
         "Drain: how long the controller waited, from the decision (the time to get the "
         "replica out of llm-d's endpoints file included), for it to hold no request and "
         "to have been sent none for the quiet time, and whether both were so when the wait "
         "ended (`--` also where its metrics could not be read then). Sent to it after it "
         "left the file: the requests that "
         "still reached the replica then, and how long after it left the file the last one "
         "came; `--` where the log does not say. Out of `running`, stopped: seconds from the "
         "decision until EC2 first reported the machine out of `running` (it counts in "
         "GPU-h until then), and until it was stopped. Meanwhile: between the decision and "
         "the machine being stopped. Arrived, late and no first token count the requests of "
         "the whole fleet that arrived meanwhile. A request the replica still held when its "
         "machine stopped arrived earlier, so it is not among them: under way meanwhile "
         "counts the requests, whenever they arrived, that were under way at some moment of "
         "the span (sent before it ended, not over when it began) and that got no first "
         "token or were cut off. Where a replica that had served was not empty after the "
         "drain, requests may have been lost this way. A request sent to a replica just "
         "after its machine stopped is in no row here: it shows as no first token under "
         "Per run.", ""]
    rows: list[list[object]] = []
    for r in runs:
        for x in r.removals:
            end = next(t for t in (x.removed_s, x.kept_s, r.window_s) if t is not None)
            n, late, refused, failed = requests_between(r.req, x.decided_s, end)
            lost, cut = under_way_between(r.req, x.decided_s, end)
            note = "; ".join(
                ["still starting"] * (x.served_s is None)
                + [f"given up: {x.kept_why or KEPT_WHY}; kept in service"] * x.kept
                + ["its metrics could not be read: not known whether it was empty"]
                * (x.drain_s is not None and x.empty is None)
                + ["its machine had stopped by itself"] * (x.why == "lost")
                + ["the drain ended with an error (see the log)"]
                * ("drain failed" in (x.why or ""))
                + ["not stopped when the window ended"] * (x.removed_s is None and not x.kept))
            sent = ("--" if x.arrived is None else f"{x.arrived:g}" if x.last_arrival_s is None
                    else f"{x.arrived:g} (last after {x.last_arrival_s:.1f} s)")
            rows.append([
                f"`{r.name}`", x.replica, _min(x.decided_s), _min(x.served_s),
                _num(x.load, "g"), _num(x.drain_s, ".1f"),
                "--" if x.empty is None else "yes" if x.empty else "no", sent,
                _num(None if x.left_running_s is None else x.left_running_s - x.decided_s, ".1f"),
                _num(None if x.removed_s is None else x.removed_s - x.decided_s, ".1f"),
                n, late, f"{refused} / {failed}", f"{lost} / {cut}", note])
    if not rows:
        return L + ["No run removed a replica."]
    return L + _table(["Run", "replica", "decision (min)", "had served (min)",
                       "requests on it at the decision", "drain (s)", "empty after the drain",
                       "sent to it after it left the file", "out of `running` after (s)",
                       "stopped after (s)", "arrived meanwhile", "late meanwhile",
                       "no first token meanwhile (503 / other)",
                       "under way meanwhile, no first token / cut off", "note"], rows)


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
        lines.append(f"{group_label(r0.rule, r0.variant)} & "
                     f"{_start_label(r0.rule, r0.start)} & {gpu:.2f} & "
                     f"{within:.1f}\\% & {p99:.2f} & {outs:g}{ins} \\\\")
    return lines


def pool_names(runs: Sequence[Run]) -> list[tuple[str, str]]:
    """(instance id, replica name) of every pool machine, by replica name."""
    seen: dict[str, str] = {}
    for r in runs:
        seen.update(r.pool or {})
    return sorted(seen.items(), key=lambda kv: (kv[1], kv[0]))


def fleet_sections(runs: Sequence[Run]) -> list[str]:
    """The tables only the fleet runs get: cost against lateness, each pool machine,
    every scale-out and scale-in, replicas in service, and late requests while a
    scale-out was under way."""
    machines = pool_names(runs)
    L = cost_section(runs)
    L += ["", "## Pool machines", "",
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
    L += scale_in_section(runs)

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
                     during, other, r.req.missed])
    L += _table(["Run", "scale-outs", "minutes with a scale-out under way",
                 "late or failed meanwhile", "late or failed otherwise", "all late or failed"],
                rows)
    return L


def summary_md(folder: Path, runs: Sequence[Run], shown: Sequence[Run] = (),
               fig: Path = FIGURE, frontier_fig: Path | None = None) -> str:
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
    L += [f"- `{n}`: not finished (no `{n}.done`"
          + ("" if (folder / f"scale_{n}.csv").exists()
             else f", and no request file `scale_{n}.csv`") + "); not read."
          for n in unfinished(folder)]
    L += [f"- `{f}` (and the other files with that ending): an earlier attempt at `{n}`, "
          "set aside when the driver ran it again; not read."
          for f, n in earlier_attempts(folder)]
    if L[-1] == "":
        L.append("- none.")

    if fleet:
        names = ", ".join(rep for _, rep in pool_names(runs))
        L += ["", "## Per run", "",
              f"GPU-h counts replica 0 for the whole controlled window and each pool machine "
              f"({names}) for its EC2 running time inside it. TTFT is over all requests of "
              f"the window. Late: TTFT over 1 s. Cut off: the answer began (HTTP 200 and a "
              f"first token) but ended before the server's last chunk, as when the replica's "
              f"machine stops under it; such a request is not counted within 1 s, whatever "
              f"its TTFT.", ""]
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
            f"{q.rejected} / {q.errors}", *([q.cut_off] if fleet else []), len(r.outs), r.ins,
            both(r.to_serving, ".1f"), sum(o.refusals for o in r.outs), _poll(r)])
    L += _table(["Run", "GPU-h", "GPU-h, controller's record", "window (s)",
                 f"{machine} running in window (s)", f"{machine} running in all (s)",
                 "requests", "p50 TTFT (s)", "p99 TTFT (s)", "late", "within 1 s",
                 "no first token (503 / other)", *(["cut off"] if fleet else []),
                 "scale-outs", "scale-ins",
                 "decision to serving (s)", "AWS refusals", "poll interval (s)"], rows)

    L += ["", "## Per rule and start", "",
          "The mean over repeats; each repeat's value in brackets, in repeat order.", ""]
    rows = []
    for g in groups(runs):
        r0 = g[0]
        rows.append([
            group_label(r0.rule, r0.variant), r0.start, ", ".join(str(r.repeat) for r in g),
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
                         ph[0], ph[1], ph[2], r.req.missed])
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
    for r in runs:  # a variant's name against what the controller was really given
        for k, want in variant_settings(r.rule, r.variant).items():
            got = r.settings.get(k)
            if not isinstance(got, (int, float)) or not math.isclose(got, want):
                L.append(f"- `{r.name}`: its name says {k} {want:g}, but the controller's "
                         f"`config` event has {got}.")
    if shown:
        L.append(f"- Figure ({_rel(fig)}): " + " and ".join(f"`{r.name}`" for r in shown) + ".")
    if frontier_fig is not None:
        L.append(f"- Figure of cost against lateness ({_rel(frontier_fig)}): GPU-h against "
                 "late or failed (%), one point per row of that table.")
        for start in START_COLOURS:
            leads = _values([g[0] for g in groups(runs) if g[0].rule == "predictive"
                             and g[0].start == start], "startup_s")
            if len(leads) > 1:
                L.append(f"- In that figure a line joins the predictive rule's points that "
                         f"differ in headroom alone. Those of the {start} start did not all "
                         f"look ahead by the same time (startup_s {' / '.join(leads)}): "
                         f"points with different look-aheads are not joined. SCALE_LEAD_STOCK "
                         f"and SCALE_LEAD_BEST give every run the same one.")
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
    if runs and not any(r.removals for r in runs):  # not one decision to remove a replica
        tail = statistics.fmean(r.window_s - max(r.req.arrivals) for r in runs)
        calm = sorted({float(v) for r in runs for k, v in r.settings.items()
                       if k in ("stable_in_s", "scale_in_delay_s")})
        L.append(f"- No run scaled in. The load rises through the hour, and after the last "
                 f"arrival the controller ran only {tail:.0f} s more"
                 + (f"; the rules want {' or '.join(f'{c:g}' for c in calm)} s of low load "
                    f"before they remove a replica." if calm else "."))
    return L + given_up_notes(runs)


def given_up_notes(runs: Sequence[Run]) -> list[str]:
    """One note per run and reason for its removals that were given up (`kept`)."""
    L: list[str] = []
    for r in runs:
        whys: dict[str, int] = {}
        for x in r.removals:
            if x.kept:
                whys[x.kept_why or KEPT_WHY] = whys.get(x.kept_why or KEPT_WHY, 0) + 1
        for why, kept in whys.items():
            L.append(f"- `{r.name}`: {kept} removal{' was' if kept == 1 else 's were'} given "
                     f"up ({why}); the replica stayed in service, and the rule decided "
                     f"again. Not counted among its {r.ins} scale-in(s).")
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
    L += given_up_notes(runs)
    for r in runs:
        if r.req.cut_off:
            L.append(f"- `{r.name}`: {r.req.cut_off} answer(s) were cut off after their first "
                     f"token. They count as late or failed.")
    for g in groups(runs):
        keys = differing(g)
        if keys:
            L.append("- " + ", ".join(f"`{r.name}`" for r in g) + ": averaged as repeats, but "
                     "they did not run with the same settings: "
                     + ", ".join(f"{k} {' / '.join(_values(g, k))}" for k in keys) + ".")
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
    return f"{group_label(r.rule, r.variant)}, {r.start} start (run {r.repeat})"


# ---------------------------------------------------------------- figure: cost against lateness

MARKERS = {"fixed": "s", "threshold": "^", "predictive": "o"}  # one shape per kind of rule
START_COLOURS = {"stock": ORANGE, "best": BLUE}  # as in the other figure
FLOOR = 0.1  # percent: the lowest value the log axis shows; smaller ones are drawn there


class NoCurve(ValueError):
    """The runs do not make a curve of cost against lateness; the message says why."""


@dataclass(frozen=True)
class Point:
    """One rule, variant and start in the figure of cost against lateness."""

    rule: str
    variant: str
    start: str
    gpu_h: tuple[float, ...]  # each repeat
    missed: tuple[float, ...]  # each repeat: requests not answered within 1 s, in percent
    label: str
    headroom: float = math.inf  # the predictive rule's, from its `config` event
    others: tuple[tuple[str, str], ...] = ()  # the rule's other settings, from the same event

    @property
    def x(self) -> float:
        return statistics.fmean(self.gpu_h)

    @property
    def y(self) -> float:
        return statistics.fmean(self.missed)

    @property
    def kind(self) -> str:
        return "fixed" if self.rule.startswith("static") else self.rule


def point_label(runs: Sequence[Run], run: Run) -> str:
    """What is written next to a point: a fixed fleet's size, a variant as the run's
    name has it, and for the plain rule its own values of what its variants in this
    folder change (h1.2 next to h1.0 and h1.4), or 'default' if it has no variant."""
    if run.rule.startswith("static"):
        return f"{run.rule[len('static'):]} fixed"
    if run.variant:
        return run.variant
    letters: list[str] = []  # in the order the rule's variants bring them
    for r in runs:
        for part in filter(None, r.variant.split("+") if r.rule == run.rule else []):
            if part[0] not in letters:
                letters.append(part[0])
    parts = []
    for c in letters:
        (key,) = variant_settings(run.rule, f"{c}0")
        if isinstance(run.settings.get(key), (int, float)):
            parts.append(f"{c}{run.settings[key]:g}")
    return "+".join(parts) or "default"


def frontier_points(runs: Sequence[Run]) -> list[Point]:
    """One point per rule, variant and start. Raises NoCurve when there is no curve
    to draw: no run of the threshold or the predictive rule, or a start with only one
    of them (fixed fleets do not count: the start plays no part in them)."""
    pts = []
    for g in groups(runs):
        r0 = g[0]
        h = r0.settings.get("headroom")
        # the look-ahead is a setting of the predictive rule only (as in `differing`)
        others = tuple(sorted((k, _setting(v)) for k, v in r0.settings.items()
                              if k not in ("name", "headroom")
                              and (k != "startup_s" or r0.rule == "predictive")))
        pts.append(Point(r0.rule, r0.variant, r0.start, tuple(r.gpu_h for r in g),
                         tuple(r.missed_pct for r in g), point_label(runs, r0),
                         float(h) if isinstance(h, (int, float)) else math.inf, others))
    scaled = [p for p in pts if p.kind != "fixed"]
    if not scaled:
        raise NoCurve("no finished run of the threshold or the predictive rule")
    for start in START_COLOURS:
        mine = [group_label(p.rule, p.variant) for p in scaled if p.start == start]
        if len(mine) == 1:
            raise NoCurve(f"the {start} start has one point only ({mine[0]}); a curve "
                          "needs at least two rules or variants with the same start")
    return pts


def frontier_lines(pts: Sequence[Point]) -> list[list[Point]]:
    """The lines of the figure: for each start, the predictive rule's points that differ
    in headroom alone, in order of headroom, so that a line reads as a sweep of headroom
    and nothing else. A point with another scale-in delay, rate per replica or look-ahead
    is not on the line of the plain rule; points that share such a setting have their own
    line, and a point alone with its settings is on none."""
    out = []
    for start in START_COLOURS:
        same: dict[tuple[tuple[str, str], ...], list[Point]] = {}
        for p in pts:
            if p.rule == "predictive" and p.start == start:
                same.setdefault(p.others, []).append(p)
        out += [sorted(line, key=lambda p: (p.headroom, variant_order(p.variant)))
                for line in same.values() if len(line) > 1]
    return out


Box = tuple[float, float, float, float]  # left, bottom, right, top, in pixels


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _around(x: float, y: float, half: float) -> Box:
    return x - half, y - half, x + half, y + half


def _inside(a: tuple[float, float], b: tuple[float, float], box: Box) -> float:
    """The length of the part of the segment a-b that lies inside the box."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for step, room in ((-dx, a[0] - box[0]), (dx, box[2] - a[0]),
                       (-dy, a[1] - box[1]), (dy, box[3] - a[1])):
        if step == 0:
            if room < 0:
                return 0.0
        elif step < 0:
            t0 = max(t0, room / step)
        else:
            t1 = min(t1, room / step)
    return max(0.0, t1 - t0) * math.hypot(dx, dy)


def _gap(x: float, y: float, box: Box) -> float:
    """The distance from a point to the box (0 inside it)."""
    return math.hypot(max(box[0] - x, 0.0, x - box[2]), max(box[1] - y, 0.0, y - box[3]))


# Where a label can go, nearest first: the gap in points between its point and its near
# edge. Three rings of eight places: right, above, below, left, then the corners.
RINGS = (5.0, 9.0, 13.0)
LABEL_CLASH = 1e6  # the cost of a label on a marker or on another label (_place_labels)


def _places(gap: float) -> list[tuple[float, float, str, str]]:
    c = 0.8 * gap
    return [(gap, 0, "left", "center"), (0, gap, "center", "bottom"), (0, -gap, "center", "top"),
            (-gap, 0, "right", "center"), (c, c, "left", "bottom"), (c, -c, "left", "top"),
            (-c, c, "right", "bottom"), (-c, -c, "right", "top")]


def _place_labels(ax: Any, items: Sequence[tuple[float, float, str]],
                  dots: Sequence[tuple[float, float]] = (),
                  lines: Sequence[Sequence[tuple[float, float]]] = (), size: float = 6.5) -> None:
    """Write each point's label next to it, at the nearest place where it stays inside
    the axes and meets no other point, no label, no line and no smaller dot. Where there
    is none, the place that costs least is taken: a marker or a label under it costs
    most, then a line, then being nearer to another point than to its own, then a
    repeat's dot. Labels are measured as drawn. The label that would lose most by not
    getting its best place is written first. A thin white edge keeps a label readable
    where it does meet something."""
    from matplotlib import patheffects

    edge = [patheffects.withStroke(linewidth=1.6, foreground="white")]
    renderer = ax.figure.canvas.get_renderer()
    px = ax.figure.dpi / 72  # points to pixels
    box = ax.get_window_extent()
    pad = 0.7 * px  # the white edge, and a little air

    def on_page(v: tuple[float, float]) -> tuple[float, float]:
        qx, qy = ax.transData.transform(v)
        return float(qx), float(qy)

    at = [on_page((x, y)) for x, y, _ in items]
    # the mean markers are 5.5 points wide with a white edge, the repeats' dots about 2.6
    markers = [_around(*q, 3.2 * px) for q in at]
    small = [_around(*on_page(d), 1.6 * px) for d in dots]
    pieces: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for line in lines:
        ends = [on_page(v) for v in line]
        pieces += list(zip(ends, ends[1:]))

    def cost(k: int, ring: int, rect: Box) -> float:
        """What the label would meet there, but for other labels."""
        wide = (rect[0] - pad, rect[1] - pad, rect[2] + pad, rect[3] + pad)
        outside = not (box.x0 <= rect[0] and rect[2] <= box.x1
                       and box.y0 <= rect[1] and rect[3] <= box.y1)
        on_marker = sum(_overlap(wide, m) for j, m in enumerate(markers) if j != k)
        crossed = sum(_inside(a, b, wide) for a, b in pieces) / px
        # nearer to another point than to its own, it would be read as that point's label;
        # about as near to one, it could be
        own = _gap(*at[k], rect)
        others = [_gap(*q, rect) for j, q in enumerate(at) if j != k]
        return (1e9 * outside + LABEL_CLASH * on_marker
                + (1e4 + 100 * crossed if crossed > 0 else 0.0)
                + 1e3 * sum(g < own for g in others)
                + 100 * sum(_overlap(wide, d) for d in small)
                + 10 * sum(g < 1.5 * own for g in others) + ring)

    # Every place of every label: (cost but for other labels, offset, alignment, its box).
    spots: list[list[tuple[float, float, float, str, str, Box]]] = []
    for k, (x, y, text) in enumerate(items):
        probe = ax.annotate(text, (x, y), fontsize=size)  # its size as it will be drawn
        extent = probe.get_window_extent(renderer)
        probe.remove()
        w, h = float(extent.width), float(extent.height)
        mine = []
        for ring, gap in enumerate(RINGS):
            for dx, dy, ha, va in _places(gap):
                x0 = at[k][0] + dx * px - {"left": 0.0, "center": w / 2, "right": w}[ha]
                y0 = at[k][1] + dy * px - {"bottom": 0.0, "center": h / 2, "top": h}[va]
                rect = (x0, y0, x0 + w, y0 + h)
                mine.append((cost(k, ring, rect), dx, dy, ha, va, rect))
        spots.append(mine)

    written: list[Box] = []

    def ranked(k: int) -> list[tuple[float, int]]:
        """The label's places, cheapest first, given the labels already written."""
        return sorted((c[0] + LABEL_CLASH * sum(
            _overlap((c[5][0] - pad, c[5][1] - pad, c[5][2] + pad, c[5][3] + pad), t)
            for t in written), i) for i, c in enumerate(spots[k]))

    left = list(range(len(items)))
    while left:
        # next: the label with most to lose if its best place went to another
        options = {k: ranked(k) for k in left}
        k = max(left, key=lambda k: (options[k][1][0] - options[k][0][0], -k))
        _, dx, dy, ha, va, rect = spots[k][options[k][0][1]]
        x, y, text = items[k]
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=size, color=INK, zorder=5, path_effects=edge)
        written.append(rect)
        left.remove(k)


def draw_frontier(runs: Sequence[Run]) -> Any:
    """Cost against lateness: GPU-hours against the requests not answered within 1 s
    (late or failed), on one log axis, one point per rule, variant and start. The
    colour is the start (grey for fixed fleets, where the start plays no part), the
    marker's shape the kind of rule. A point is the mean of its repeats, which are
    drawn small and faint, and has its variant written next to it (a mean under the
    axis's lowest value is drawn there, hollow); the predictive
    rule's points of one start that differ in headroom alone are joined in order of
    headroom (frontier_lines). Raises NoCurve when there is no curve to draw
    (frontier_points). Returns the figure, for the caller to save and close."""
    pts = frontier_points(runs)  # refuses before anything is drawn
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter

    _style(plt)
    fig, ax = plt.subplots(figsize=(COLUMN, 2.5))
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_yscale("log")

    def colour(p: Point) -> str:
        return MUTED if p.kind == "fixed" else START_COLOURS[p.start]

    def shown(v: float) -> float:
        return max(v, FLOOR)

    joined = [[(p.x, shown(p.y)) for p in line] for line in frontier_lines(pts)]
    for line, xy in zip(frontier_lines(pts), joined):
        ax.plot(*zip(*xy), color=START_COLOURS[line[0].start], linewidth=1.0, zorder=2)
    for p in pts:
        if len(p.gpu_h) > 1:
            ax.scatter(p.gpu_h, [shown(v) for v in p.missed], s=7, marker=MARKERS[p.kind],
                       color=colour(p), alpha=0.35, linewidths=0, zorder=3)
        # a value under the axis's floor is drawn there, hollow: it is not a measured 0.1
        under = p.y < FLOOR
        ax.plot([p.x], [shown(p.y)], marker=MARKERS[p.kind], markersize=5.5, color=colour(p),
                markerfacecolor="white" if under else colour(p),
                markeredgecolor=colour(p) if under else "white",
                markeredgewidth=0.9 if under else 0.6, linestyle="none", zorder=4)

    xs = [v for p in pts for v in p.gpu_h]
    ys = [shown(v) for p in pts for v in p.missed]
    pad = 0.08 * ((max(xs) - min(xs)) or 1.0)
    ax.set_xlim(min(xs) - pad, max(xs) + 2 * pad)  # room for the labels on the right
    lo, hi = min(ys) / 1.6, max(ys) * 1.6
    ax.set_ylim(lo, hi)
    coarse = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
    fine = (0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100)
    marks = [t for t in coarse if lo <= t <= hi]
    ax.set_yticks(marks if len(marks) >= 3 else [t for t in fine if lo <= t <= hi])
    below = any(v < FLOOR for p in pts for v in p.missed)
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: rf"$\leq${v:g}" if below and math.isclose(v, FLOOR) else f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("GPU-hours over the window")
    ax.set_ylabel("Requests not answered within 1 s (%)")

    fig.canvas.draw()  # the axes' place on the page, which the labels' positions need
    _place_labels(ax, [(p.x, shown(p.y), p.label) for p in pts],
                  dots=[(x, shown(v)) for p in pts if len(p.gpu_h) > 1
                        for x, v in zip(p.gpu_h, p.missed)], lines=joined)

    names = {"fixed": "fixed fleet", "threshold": "threshold rule", "predictive": "predictive rule"}
    handles = [Line2D([], [], color=c, linewidth=2.5, label=f"{start} start")
               for start, c in START_COLOURS.items()
               if any(p.start == start and p.kind != "fixed" for p in pts)]
    handles += [Line2D([], [], color=MUTED, marker=m, linestyle="none", markersize=4.5,
                       label=names[kind])
                for kind, m in MARKERS.items() if any(p.kind == kind for p in pts)]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.88),
               frameon=False, handlelength=1.2, columnspacing=1.0, handletextpad=0.5)
    return fig


def frontier(runs: Sequence[Run], path: Path) -> Path:
    """The figure of cost against lateness (draw_frontier), written to `path`."""
    fig = draw_frontier(runs)
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def pick(runs: Sequence[Run], rule: str = "threshold") -> list[Run]:
    """The first repeat of the rule with each start, stock first. Both at the same
    settings: the plain rule if it ran with both starts, else its first variant that did."""
    mine = [r for r in runs if r.rule == rule]
    if not mine:
        return []
    variants = sorted({r.variant for r in mine}, key=variant_order)
    paired = [v for v in variants
              if {r.start for r in mine if r.variant == v} >= {"stock", "best"}]
    chosen = (paired or variants)[0]
    out = []
    for start in ("stock", "best"):
        found = [r for r in mine if r.start == start and r.variant == chosen]
        if found:
            out.append(min(found, key=lambda r: r.repeat))
    return out


# ---------------------------------------------------------------- main

def main(argv: Sequence[str] | None = None,
         draw: Callable[[Sequence[Run], Path], Path] = figure, out: Path | None = None,
         curve: Callable[[Sequence[Run], Path], Path] = frontier) -> None:
    p = argparse.ArgumentParser(prog="python3 -m experiments.analyze_autoscale_real",
                                description="Summary and figure of the real autoscaling runs.")
    p.add_argument("run_dir", nargs="?", type=Path, help=f"default {_rel(RUNS)}")
    p.add_argument("--dir", type=Path, dest="dir_flag", help="the same as RUN_DIR")
    p.add_argument("--figure", type=Path,
                   help="default paper/figures/autoscale_real.pdf for the 1-hour runs, "
                        "else paper/figures/<RUN_DIR's name>.pdf")
    p.add_argument("--frontier", type=Path,
                   help="the fleet runs' figure of cost against lateness; default next to "
                        "the other figure, autoscale_frontier.pdf for results/autoscale_fleet, "
                        "else <RUN_DIR's name>_frontier.pdf")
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
    drawn: Path | None = None
    if is_fleet(runs):
        try:
            drawn = curve(runs, a.frontier or frontier_path(folder, fig))
            print(drawn)
        except NoCurve as e:  # the summary is still written
            print(f"figure of cost against lateness not drawn: {e}", file=sys.stderr)
    path = folder / "summary.md"
    path.write_text(summary_md(folder, runs, shown, fig, drawn))
    print(path)


if __name__ == "__main__":
    main()
