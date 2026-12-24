"""Does the autoscaling simulator reproduce the real scale-out from one replica to two?

    python3 -m experiments.validate_fleet

experiments/validate_sim.py checks a fixed fleet. This checks the simulator
that the autoscaling results come from (sim/fleet.py) against the real
scale-out runs saved by experiments/llmd/autoscale_demo.sh in
results/autoscale_gpu/: one replica, a load step that overloads it, an
autoscaler that starts a second replica, and the recovery once it joins.

Each real run is replayed request by request (same arrival times,
applications and prompt lengths) with the engine model that was fitted to
the one-replica runs (experiments/autoscale.py, STEP). Nothing is fitted to
the scale-out runs. Two replays per run:

* "same trigger": the second replica is launched when the real autoscaler
  fired and becomes usable when the real one was added to the router. This
  tests the serving model through an overload and a recovery.
* "own rule": the simulator applies the demo's rule itself (replica 0's
  waiting queue above the threshold at two polls two seconds apart) and the
  second replica takes as long to start as it really did. This also tests
  whether the simulator predicts when the rule fires.

Writes results/fleet_validation.md and results/figures/fleet_validation.png.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from experiments.analyze_demo import NAMES, SLO_S
from experiments.autoscale import STEP
from experiments.polls import waiting_limit
from experiments.validate_sim import (BLUE, GRID, INK, KV_BLOCK, KV_TOKENS, MUTED, ROUTER_BLOCK,
                                      RealRun, Row, err, percentile, read_rows, to_trace)
from router.policy import LlmdWeighted, Policy
from sim.fleet import Autoscaler, FleetConfig, FleetView, simulate_fleet

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
POLL_S = 2.0  # how often the demo's autoscaler reads the queue
WINDOW_S = 20.0

Points = list[tuple[float, float]]  # (send time, TTFT) of every answered request


@dataclass(frozen=True)
class Real:
    tag: str
    cond: str
    rows: tuple[Row, ...]
    trigger: float  # seconds after the load started
    added: float  # when the router could use replica 1
    qhi: float
    max_tokens: int


@dataclass
class At(Autoscaler):
    """Two replicas from a fixed moment on."""

    when: float
    name: str = "scripted"

    def desired(self, view: FleetView, cfg: FleetConfig) -> int:
        return 2 if view.now >= self.when else 1


@dataclass
class DemoRule(Autoscaler):
    """The demo's rule: the waiting queue above `qhi` at two polls in a row."""

    qhi: float
    fired_at: float | None = None
    high: int = 0
    name: str = "demo rule"

    def desired(self, view: FleetView, cfg: FleetConfig) -> int:
        if self.fired_at is None:
            self.high = self.high + 1 if view.waiting_per_active > self.qhi else 0
            if self.high >= 2:
                self.fired_at = view.now
        return 1 if self.fired_at is None else 2


def load(runs: Path) -> list[Real]:
    out = []
    for path in sorted(runs.glob("events_*.json")):
        e = json.loads(path.read_text())
        rows_path = runs / f"demo_{e['tag']}.csv"
        joined = e.get("added_s") or e.get("ready_s")
        if not rows_path.exists() or e.get("trigger_s") is None or joined is None:
            continue
        rule = e.get("rule") or {}
        # The limit in real waiting requests, which is what the simulator's queue holds. A
        # run saved without its rule used the script's limit of the time: 4 on a count
        # that was twice the real queue.
        limit = waiting_limit(e)
        out.append(Real(e["tag"], e["tag"].rsplit("_", 1)[0], read_rows(rows_path),
                        float(e["trigger_s"]), float(joined), 2.0 if limit is None else limit,
                        int(rule.get("MAX_TOKENS") or 64)))
    return out


def policy(cfg: FleetConfig) -> Policy:
    return LlmdWeighted(cfg.max_queue, cfg.max_replicas, block_group=1,
                        lru_blocks=cfg.cache_blocks)


def replay(real: Real, scaler: Autoscaler, startup_s: float, tick_s: float) -> Points:
    run = RealRun(real.tag, "llmd", 0.0, 0, 1, real.max_tokens, real.rows)
    cfg = FleetConfig(initial_replicas=1, min_replicas=1, max_replicas=2, startup_s=startup_s,
                      cache_blocks=KV_TOKENS // ROUTER_BLOCK, max_queue=10**9, tick_s=tick_s,
                      step=STEP, block_tokens=ROUTER_BLOCK, hit_group=KV_BLOCK // ROUTER_BLOCK)
    res = simulate_fleet(to_trace(run), scaler, cfg, policy)
    return [(o.arrival, o.ttft) for o in res.outcomes if o.ttft is not None]


def measured(real: Real) -> Points:
    return [(r.scheduled, r.ttft) for r in real.rows if r.status == 200 and r.ttft is not None]


def recovered(points: Points, joined: float) -> float | None:
    """First send time after replica 1 joined from which a 20 s window meets the SLO at p90."""
    t, last = joined, max(x for x, _ in points)
    while t < last:
        window = [y for x, y in points if t <= x < t + WINDOW_S]
        if window and percentile(window, 90) <= SLO_S:
            return t
        t += 5
    return None


@dataclass(frozen=True)
class Shape:
    p50: float
    p99: float
    worst: float  # highest median TTFT of any 20 s window
    late: float  # share of requests over the SLO
    recovered: float | None


def shape(points: Points, joined: float) -> Shape:
    ys = [y for _, y in points]
    worst, t, last = 0.0, 0.0, max(x for x, _ in points)
    while t < last:
        window = [y for x, y in points if t <= x < t + WINDOW_S]
        if window:
            worst = max(worst, percentile(window, 50))
        t += WINDOW_S / 2
    return Shape(percentile(ys, 50), percentile(ys, 99), worst,
                 sum(y > SLO_S for y in ys) / len(ys), recovered(points, joined))


def show(x: float | None) -> str:
    return "never" if x is None else f"{x:.0f}"


def report(reals: Sequence[Real], same: dict[str, Points], own: dict[str, tuple[Points, float | None]]
           ) -> str:
    lines = ["# Autoscaling simulator against the real scale-out", "",
             "Produced by `python3 -m experiments.validate_fleet`. Each real scale-out run is "
             "replayed in `sim/fleet.py` with the engine model fitted to the one-replica runs; "
             "nothing is fitted to these runs. \"Worst window\" is the highest median TTFT of "
             f"any {WINDOW_S:.0f} s window. \"Late\" is the share of requests whose first token "
             f"took more than {SLO_S:g} s. \"Recovered\" is the first moment after the second "
             f"replica joined from which a {WINDOW_S:.0f} s window has 90% of requests within "
             f"{SLO_S:g} s.", "",
             "## Same trigger: the second replica starts and joins when the real one did", "",
             "| run | what | TTFT p50 (s) | p99 (s) | worst window (s) | late | recovered at (s) |",
             "|---|---|---|---|---|---|---|"]
    for real in reals:
        r, s = shape(measured(real), real.added), shape(same[real.tag], real.added)
        lines += [f"| `{real.tag}` | real | {r.p50:.2f} | {r.p99:.1f} | {r.worst:.1f} | "
                  f"{r.late:.0%} | {show(r.recovered)} |",
                  f"| | simulated | {s.p50:.2f} | {s.p99:.1f} | {s.worst:.1f} | {s.late:.0%} | "
                  f"{show(s.recovered)} |",
                  f"| | error | {err(s.p50, r.p50):+.0%} | {err(s.p99, r.p99):+.0%} | "
                  f"{err(s.worst, r.worst):+.0%} | {(s.late - r.late) * 100:+.0f} points | "
                  + ("" if r.recovered is None or s.recovered is None
                     else f"{s.recovered - r.recovered:+.0f} s") + " |"]
    lines += ["", "## Own rule: the simulator decides when to scale out", "",
              "| run | rule fired, real (s) | simulated (s) | joined, real (s) | simulated (s) | "
              "late, real | simulated |", "|---|---|---|---|---|---|---|"]
    for real in reals:
        points, fired = own[real.tag]
        joined = None if fired is None else fired + (real.added - real.trigger)
        r = shape(measured(real), real.added)
        s = shape(points, joined if joined is not None else math.inf)
        lines.append(f"| `{real.tag}` | {real.trigger:.0f} | {show(fired)} | {real.added:.0f} | "
                     f"{show(joined)} | {r.late:.0%} | {s.late:.0%} |")
    return "\n".join(lines) + "\n"


def figure(reals: Sequence[Real], same: dict[str, Points], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": MUTED})
    out.mkdir(parents=True, exist_ok=True)
    shown = list(reals)[:4]
    height = 3.0 * len(shown) + 1.9
    fig, axes = plt.subplots(len(shown), 1, figsize=(12.5, height), squeeze=False, sharex=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=1 - 1.45 / height, bottom=0.75 / height,
                        hspace=0.32)
    for ax, real in zip(axes.flat, shown):
        ax.axvspan(real.trigger, real.added, color=GRID, linewidth=0, zorder=0)
        for points, colour, z in ((measured(real), INK, 2), (same[real.tag], BLUE, 3)):
            ax.scatter([x for x, _ in points], [y for _, y in points], s=5, color=colour,
                       alpha=0.55, linewidths=0, zorder=z)
        ax.axhline(SLO_S, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        ax.set_yticks([t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lo <= t <= hi])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.set_title(f"{NAMES.get(real.cond, real.cond)} ({real.tag}): replica 1 started at "
                     f"{real.trigger:.0f} s, joined at {real.added:.0f} s", fontsize=12,
                     color=INK, loc="left")
        ax.set_ylabel("TTFT (s)")
    axes.flat[-1].set_xlabel("Seconds since the load started (when each request was sent)")
    handles = [Line2D([], [], marker="o", linestyle="", color=INK, label="measured"),
               Line2D([], [], marker="o", linestyle="", color=BLUE, label="simulated"),
               Line2D([], [], color=MUTED, linestyle=(0, (4, 3)), label=f"{SLO_S:g} s target"),
               Line2D([], [], color=GRID, linewidth=8, label="replica 1 starting")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.07, 1 - 0.78 / height),
               ncol=4, frameon=False, fontsize=11.5, handletextpad=0.8)
    fig.text(0.08, 1 - 0.42 / height, "The autoscaling simulator against the real scale-out",
             fontsize=19, fontweight="bold")
    fig.text(0.08, 1 - 0.72 / height, "Every request of each real run, and the same requests "
             "replayed in the simulator with the second replica joining at the same moment.",
             fontsize=11.5, color=MUTED)
    fig.savefig(out / "fleet_validation.png", dpi=180)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--runs", type=Path, default=RESULTS / "autoscale_gpu")
    p.add_argument("--out", type=Path, default=RESULTS)
    a = p.parse_args(argv)
    reals = load(a.runs)
    if not reals:
        raise SystemExit(f"no complete scale-out runs in {a.runs}")
    same: dict[str, Points] = {}
    own: dict[str, tuple[Points, float | None]] = {}
    for real in reals:
        startup = real.added - real.trigger
        same[real.tag] = replay(real, At(real.trigger), startup, tick_s=0.5)
        rule = DemoRule(real.qhi)
        own[real.tag] = (replay(real, rule, startup, tick_s=POLL_S), rule.fired_at)
    text = report(reals, same, own)
    (a.out / "fleet_validation.md").write_text(text)
    print(text)
    figure(reals, same, a.out / "figures")


if __name__ == "__main__":
    main()
