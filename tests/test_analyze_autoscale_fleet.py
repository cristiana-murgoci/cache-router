"""analyze_autoscale_real on a fleet: three pool machines, several scale-outs and
scale-ins, a start AWS refused, a 503, and fixed fleets of four and two; then a
folder with variants of the rules, a repeat and a fixed fleet of three, for the
table and the figure of cost against lateness; then what a scale-in can cost
(answers cut off, a removal given up), runs that did not finish, and where the
figure's labels and lines go."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from experiments import analyze_autoscale_real as a
from experiments import controller

T0 = 5000.0  # control_start, wall clock
POOL = {"i-1": "vllm-1", "i-2": "vllm-2", "i-3": "vllm-3"}
INSTANCE = {rep: inst for inst, rep in POOL.items()}
REFUSED = "InsufficientInstanceCapacity: no capacity in us-east-1a"
UNDONE = "the start was accepted, then the machine went back to stopped"


def ec2(t: float, rep: str, to: str, frm: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "ec2_state", "instance": INSTANCE[rep], "replica": rep,
            "to": to, "from": frm}


def decide(t: float, action: str, rep: str, load: float | None = None) -> dict[str, Any]:
    ev = {"t": T0 + t, "event": "decision", "action": action, "replica": rep,
          "instance": INSTANCE[rep]}
    return ev if load is None else {**ev, "load": load}


def serve(t: float, rep: str, after: float, names: list[int]) -> list[dict[str, Any]]:
    return [{"t": T0 + t, "event": "endpoints", "names": [f"vllm-{k}" for k in names]},
            {"t": T0 + t, "event": "added", "replica": rep, "instance": INSTANCE[rep],
             "after_s": after}]


def stop(t: float, rep: str, why: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "stop", "replica": rep, "instance": INSTANCE[rep], "why": why}


def removed(t: float, rep: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "removed", "replica": rep, "instance": INSTANCE[rep]}


def drain(t: float, rep: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "drain", "replica": rep, "load": 0.0}


def drained(t: float, rep: str, waited: float, empty: bool) -> dict[str, Any]:
    return {"t": T0 + t, "event": "drained", "replica": rep, "empty": empty, "waited_s": waited}


def no_capacity(t: float, rep: str, message: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "boot", "replica": rep, "instance": INSTANCE[rep],
            "step": "no_capacity", "message": message}


def head(rule: dict[str, Any], startup_s: float = 255.0) -> list[dict[str, Any]]:
    return [{"t": T0 - 300, "event": "config", "fixed": ["vllm-0"], "pool": POOL, "rule": rule,
             "fleet": {"tick_s": 15.0, "max_replicas": 4, "startup_s": startup_s}},
            *(ec2(-299 + k, rep, "stopped", "unknown") for k, rep in enumerate(POOL.values())),
            {"t": T0 - 290, "event": "endpoints", "names": ["vllm-0"]}]


def tail(running: list[str], end: float) -> list[dict[str, Any]]:
    """Shutdown at 1200 s: every machine still running is stopped."""
    ev: list[dict[str, Any]] = [
        {"t": T0 + 1200, "event": "shutdown", "fatal": None},
        {"t": T0 + 1200.5, "event": "stop_all", "failed": []},
        {"t": T0 + 1201, "event": "endpoints", "names": ["vllm-0"]}]
    for rep in running:
        ev += [ec2(1203, rep, "stopping", "running"), ec2(1230, rep, "stopped", "stopping")]
    return ev + [{"t": T0 + end, "event": "end"}]


def autoscaled(rule: str) -> list[dict[str, Any]]:
    """Window 0 to 1200 s. vllm-1 serves from 160 s; vllm-2's first start request
    is refused, it serves from 330 s and is scaled in at 900 s; vllm-3's first
    start is undone by AWS, then refused, and given up at 300 s; its second
    start serves from 600 s and is scaled in at 700 s; its third is scaled in
    while still starting. vllm-3's drain empties it in 59.5 s; vllm-2's ends
    after 49.6 s with requests still on it."""
    ev = head({"name": rule, "queue_hi": 5.0, "util_lo": 0.3, "stable_in_s": 300.0})
    ev += [{"t": T0, "event": "control_start", "replicas": ["vllm-0"]},
           {"t": T0 + 15, "event": "tick", "view": {}, "action": "none"},
           decide(60, "start", "vllm-1"),
           {"t": T0 + 60.1, "event": "tick", "action": "start vllm-1",
            "view": {"arrival_rate": 4.0, "waiting_per_active": 6.0}},
           ec2(65, "vllm-1", "pending", "stopped"), ec2(70, "vllm-1", "running", "pending"),
           *serve(160, "vllm-1", 100.0, [0, 1]),
           decide(200, "start", "vllm-2"), no_capacity(201, "vllm-2", REFUSED),
           ec2(228, "vllm-2", "pending", "stopped"), ec2(230, "vllm-2", "running", "pending"),
           decide(240, "start", "vllm-3"),
           ec2(245, "vllm-3", "pending", "stopped"), ec2(251, "vllm-3", "stopped", "pending"),
           no_capacity(252, "vllm-3", UNDONE), no_capacity(290, "vllm-3", REFUSED),
           {"t": T0 + 299, "event": "boot_done", "replica": "vllm-3", "error": "no capacity"},
           stop(300, "vllm-3", "start failed: no capacity after 2 tries"), removed(301, "vllm-3"),
           *serve(330, "vllm-2", 130.0, [0, 1, 2]),
           decide(500, "start", "vllm-3"),
           ec2(505, "vllm-3", "pending", "stopped"), ec2(510, "vllm-3", "running", "pending"),
           *serve(600, "vllm-3", 100.0, [0, 1, 2, 3]),
           decide(700, "remove", "vllm-3", load=2.0),
           {"t": T0 + 700, "event": "endpoints", "names": ["vllm-0", "vllm-1", "vllm-2"]},
           drain(700.5, "vllm-3"), drained(760, "vllm-3", 59.5, True),
           stop(760, "vllm-3", "scale in"), ec2(761, "vllm-3", "stopping", "running"),
           ec2(800, "vllm-3", "stopped", "stopping"), removed(800, "vllm-3"),
           decide(800.5, "start", "vllm-3"),
           ec2(805, "vllm-3", "pending", "stopped"), ec2(815, "vllm-3", "running", "pending"),
           decide(820, "remove", "vllm-3", load=0.0),
           stop(820.2, "vllm-3", "scale in while starting"),
           ec2(821, "vllm-3", "stopping", "running"), ec2(850, "vllm-3", "stopped", "stopping"),
           removed(850, "vllm-3"),
           decide(900, "remove", "vllm-2", load=3.0),
           {"t": T0 + 900, "event": "endpoints", "names": ["vllm-0", "vllm-1"]},
           drain(900.4, "vllm-2"), drained(950, "vllm-2", 49.6, False),
           stop(950, "vllm-2", "scale in"), ec2(951, "vllm-2", "stopping", "running"),
           ec2(980, "vllm-2", "stopped", "stopping"), removed(980, "vllm-2"),
           *tail(["vllm-1"], end=1235)]
    return ev


def fixed(n: int) -> list[dict[str, Any]]:
    """A fixed fleet of n: n - 1 pool machines started before control began."""
    reps = list(POOL.values())[:n - 1]
    ev = head({"name": "static", "n": n})
    ev.append({"t": T0 - 280, "event": "initial", "replicas": n})
    for k, rep in enumerate(reps):
        ev += [decide(-270, "start", rep), ec2(-260, rep, "running", "stopped"),
               *serve(-130 + k, rep, 140.0 + k, list(range(k + 2)))]
    ev += [{"t": T0, "event": "control_start", "replicas": ["vllm-0", *reps]},
           *tail(reps, end=1240)]
    return ev


# Arrival second, status, TTFT. Late while a scale-out is under way: 100 s (vllm-1
# starting) and the 503 at 250 s (vllm-2 and vllm-3 starting); late otherwise: 650 s,
# and the failed request (HTTP 500) at 1100 s.
REQUESTS = [(10.0, "200", "0.3"), (100.0, "200", "1.5"), (250.0, "503", ""),
            (400.0, "200", "0.4"), (650.0, "200", "2.5"), (810.0, "200", "0.2"),
            (1000.0, "200", "0.6"), (1100.0, "500", "")]


def write_run(folder: Path, name: str, events: list[dict[str, Any]], recorded: float,
              requests: Sequence[tuple[Any, ...]] = REQUESTS) -> None:
    """A run's log, its .done and its request file. A request is (arrival second, status,
    TTFT), and may go on with how long it took in all (default 1 s) and the prompt
    tokens the server reported at its end (default 3000)."""
    events = sorted(events, key=lambda e: float(e["t"]))
    events.append({"t": events[-1]["t"], "event": "summary", "gpu_hours_window": recorded})
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (folder / f"{name}.done").write_text("")
    with (folder / f"scale_{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rid", "app", "scheduled", "status", "ttft_s", "total_s", "prompt_tokens",
                    "cached_tokens"])
        for i, (at, status, t, *more) in enumerate(requests):
            total = more[0] if more else 1.0
            tokens = more[1] if len(more) > 1 else 3000
            w.writerow([i, 0, at, status, t, total, tokens, 0])


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    runs = tmp_path / "autoscale_fleet"
    runs.mkdir()
    (runs / "arrivals.json").write_text(json.dumps(
        {"trace": "t.csv", "window_start_utc": "2024-05-14 11:00", "hours": 3.0,
         "requests_in_window": 80, "keep_probability": 0.1, "seed": 1, "requests_kept": 8,
         "raw_peak_rps_5min": 1.0, "target_peak_rps_5min": 0.1, "kept_peak_rps_5min": 0.1,
         "kept_mean_rps": 0.01}))
    write_run(runs, "threshold_stock_1", autoscaled("threshold"), recorded=0.95)
    write_run(runs, "threshold_best_1", autoscaled("threshold"), recorded=0.95)
    write_run(runs, "predictive_stock_1", autoscaled("predictive"), recorded=0.95)
    write_run(runs, "static4_best_1", fixed(4), recorded=1.4)
    write_run(runs, "static2_best_1", fixed(2), recorded=0.7)
    (runs / "broken_first_try").mkdir()
    return runs


def test_gpu_hours_count_every_pool_machine_inside_the_window(folder: Path) -> None:
    run = a.load_run(folder, "threshold_stock_1")
    assert run.window_s == 1200.0 and run.fixed == 1 and run.machines == 3
    # vllm-1 70 to 1200 (shutdown); vllm-2 230 to 951; vllm-3 510 to 761 and 815 to 821.
    assert run.pool_window == {"i-1": 1130.0, "i-2": 721.0, "i-3": 257.0}
    assert run.pool_window_s == 2108.0
    assert run.pool_total_s == 2111.0  # vllm-1 was seen stopping at 1203 s
    assert run.gpu_h == pytest.approx((1200 + 2108) / 3600)
    assert run.recorded_gpu_h == 0.95 and run.end_after_s == 35.0


def test_every_scale_out_with_its_machine_refusals_and_end(folder: Path) -> None:
    run = a.load_run(folder, "threshold_stock_1")
    assert run.initial == []
    got = [(o.replica, o.decided_s, o.serving_s, o.to_serving_s, o.refusals, o.undone,
            o.ended_s) for o in run.outs]
    assert got == [("vllm-1", 60.0, 160.0, 100.0, 0, 0, 160.0),
                   ("vllm-2", 200.0, 330.0, 130.0, 1, 0, 330.0),
                   ("vllm-3", 240.0, None, None, 2, 1, 300.0),  # given up
                   ("vllm-3", 500.0, 600.0, 100.0, 0, 0, 600.0),
                   ("vllm-3", 800.5, None, None, 0, 0, pytest.approx(820.2))]
    assert run.to_serving == [100.0, 130.0, 100.0]
    assert (run.ins, run.ins_starting) == (3, 1)


def test_replicas_in_service_over_the_window(folder: Path) -> None:
    run = a.load_run(folder, "threshold_stock_1")
    # 1 until 160 s, 2 until 330, 3 until 600, 4 until 700, 3 until 900, 2 until 1200.
    assert a.time_in_service(run) == {1: 160.0, 2: 470.0, 3: 470.0, 4: 100.0}
    assert a.serving_h(run) == pytest.approx((160 + 2 * 470 + 3 * 470 + 4 * 100) / 3600)
    static = a.load_run(folder, "static4_best_1")
    assert a.time_in_service(static) == {4: 1200.0}


def test_late_requests_while_a_scale_out_was_under_way(folder: Path) -> None:
    run = a.load_run(folder, "threshold_stock_1")
    q = run.req
    assert (q.n, q.over, q.within, q.rejected, q.errors) == (8, 2, 4, 1, 1)
    assert a.late_while_starting(run) == (2, 2)
    # 60-160, 200-330 (holds 240-300), 500-600, 800.5-820.2
    assert a.union_s(a.start_spans(run)) == pytest.approx(100 + 130 + 100 + 19.7)


def test_fixed_fleets_start_before_control_and_count_all_four_machines(folder: Path) -> None:
    four = a.load_run(folder, "static4_best_1")
    assert four.outs == [] and four.ins == 0 and len(four.initial) == 3
    assert [o.to_serving_s for o in four.initial] == [140.0, 141.0, 142.0]
    assert four.gpu_h == pytest.approx(4 * 1200 / 3600)
    two = a.load_run(folder, "static2_best_1")
    assert two.gpu_h == pytest.approx(2 * 1200 / 3600) and len(two.initial) == 1
    assert [r.name for r in a.load_runs(folder)] == [
        "static2_best_1", "static4_best_1", "threshold_stock_1", "threshold_best_1",
        "predictive_stock_1"]


def test_figure_path_follows_the_run_folder() -> None:
    assert a.figure_path(a.RUNS) == a.FIGURE
    assert a.figure_path(a.ROOT / "results" / "autoscale_fleet") == (
        a.ROOT / "paper" / "figures" / "autoscale_fleet.pdf")


def test_summary_of_the_fleet(folder: Path, tmp_path: Path) -> None:
    drawn: list[tuple[list[str], Path]] = []

    def draw(shown: Any, path: Path) -> Path:
        drawn.append(([r.name for r in shown], path))
        return path

    fig = tmp_path / "fleet.pdf"
    a.main(["--dir", str(folder), "--figure", str(fig)], draw=draw)
    assert drawn == [(["threshold_stock_1", "threshold_best_1"], fig)]
    text = (folder / "summary.md").read_text()
    assert text.startswith("# Real autoscaling of up to 4 replicas over 3.0 hours")
    assert "- Window: 2024-05-14 11:00 UTC, 3.0 hours." in text
    assert "each pool machine (vllm-1, vllm-2, vllm-3)" in text
    assert "| Fixed, 4 | best | 1 | 1.333 |" in text
    assert "| `threshold_stock_1` | 1130.0 (1 start) | 721.0 (1 start) | 257.0 (3 starts) " \
           "| 2108.0 |" in text
    assert "| `static4_best_1` | 1200.0 (1 start) | 1200.0 (1 start) | 1200.0 (1 start) " \
           "| 3600.0 |" in text
    assert "| `threshold_stock_1` | vllm-3 | 4.0 | -- | -- | 2 (1) | stopped at 5.0 min " \
           "before it served |" in text
    assert "| `threshold_stock_1` | 2.42 | 4 | 2.7 | 7.8 | 7.8 | 1.7 | 0.919 | 0.808 | " \
           "0.111 |" in text
    assert "| `threshold_stock_1` | 5 | 5.8 | 2 | 2 | 4 |" in text
    assert "Threshold & stock & 0.92 & 50.0\\% & 2.50 & 5 & 3 \\\\" in text
    assert "Starts before control began (the fixed fleets): " in text
    assert "came 35 to 40 s after `shutdown`" in text
    assert "Scale-ins: 9 in all, 3 of them of a replica still starting" in text
    assert "AWS had no capacity for a start 3 time(s) (2 refused, 1 accepted and then " \
           "undone)" in text
    assert "the start of vllm-3 decided at minute 4.0 never served; it was stopped at " \
           "minute 5.0." in text
    assert "`broken_first_try/`: not one of the runs; not read." in text
    assert f"- Figure ({fig}): `threshold_stock_1` and `threshold_best_1`." in text
    # The 1-hour wording and tables stay out.
    assert "replica 1" not in text and "When the late requests arrived" not in text


def test_the_run_folder_is_given_once(folder: Path) -> None:
    with pytest.raises(SystemExit):
        a.main([str(folder), "--dir", str(folder / "other")], draw=lambda s, p: p)


def test_the_fleet_figure_is_drawn(folder: Path, tmp_path: Path) -> None:
    runs = a.pick(a.load_runs(folder))
    path = a.figure(runs, tmp_path / "out" / "autoscale_fleet.pdf")
    assert path.stat().st_size > 1000


# ---------------------------------------------------------------- scale-ins

def test_every_scale_in_with_its_drain_and_how_long_the_machine_took_to_stop(
        folder: Path) -> None:
    run = a.load_run(folder, "threshold_stock_1")
    assert len(run.removals) == run.ins == 3
    served, starting, timed_out = run.removals
    assert served == a.Removal("vllm-3", 700.0, 100.0, load=2.0, drain_s=59.5, empty=True,
                               stop_s=760.0, left_running_s=761.0, removed_s=800.0,
                               why="scale in")
    # still starting: no drain, and its machine is stopped at once
    assert (starting.replica, starting.decided_s, starting.served_s) == ("vllm-3", 820.0, None)
    assert (starting.drain_s, starting.empty) == (None, None)
    assert starting.stop_s == pytest.approx(820.2)
    assert (starting.left_running_s, starting.removed_s) == (821.0, 850.0)
    assert (timed_out.replica, timed_out.served_s, timed_out.empty) == ("vllm-2", 570.0, False)
    assert a.load_run(folder, "static4_best_1").removals == ()


def test_requests_that_arrive_during_a_scale_in_are_counted_by_what_became_of_them() -> None:
    req = a.Requests([10.0, 20.0, 30.0, 40.0, 50.0], [0.3, 1.5, None, None, 0.2], 1, 1,
                     ["200", "200", "503", "500", "200"])
    assert a.requests_between(req, 10.0, 50.0) == (4, 1, 1, 1)  # 50 s is outside
    assert a.requests_between(req, 45.0, 60.0) == (1, 0, 0, 0)
    assert a.requests_between(req, 60.0, 90.0) == (0, 0, 0, 0)


def test_the_fleet_summary_lists_every_scale_in(folder: Path, tmp_path: Path) -> None:
    a.main(["--dir", str(folder), "--figure", str(tmp_path / "f.pdf")], draw=lambda s, p: p,
           curve=lambda s, p: p)
    text = (folder / "summary.md").read_text()
    assert "## Every scale-in" in text
    # these logs are from before the controller counted what still reached a replica: --
    assert "| `threshold_stock_1` | vllm-3 | 11.7 | 1.7 | 2 | 59.5 | yes | -- | 61.0 | 100.0 " \
           "| 0 | 0 | 0 / 0 | 0 / 0 |  |" in text
    assert "| `threshold_stock_1` | vllm-3 | 13.7 | -- | 0 | -- | -- | -- | 1.0 | 30.0 | 0 | 0 " \
           "| 0 / 0 | 0 / 0 | still starting |" in text
    assert "| `threshold_stock_1` | vllm-2 | 15.0 | 9.5 | 3 | 49.6 | no | -- | 51.0 | 80.0 | 0 " \
           "| 0 | 0 / 0 | 0 / 0 |  |" in text


# ---------------------------------------------------------------- variants of the rules

THRESHOLD = {"name": "threshold", "queue_hi": 5.0, "util_lo": 0.3, "cooldown_out_s": 60.0,
             "stable_in_s": 300.0, "step": 1}
PREDICTIVE = {"name": "predictive", "per_replica_rps": 3.5, "headroom": 1.2, "window_ticks": 8,
              "scale_in_delay_s": 300.0}


def one_scale_out(rule: dict[str, Any], up: float, down: float | None,
                  startup_s: float = 255.0) -> list[dict[str, Any]]:
    """Window 0 to 1200 s. vllm-1 is started at 60 s (its machine runs from 70 s) and
    serves from `up`. With `down` it is removed then: drained in 29.5 s, its machine out
    of `running` 31 s and stopped 40 s after the decision. A removal decided in the last
    30 s is cut short by the shutdown."""
    ev = head(rule, startup_s)
    ev += [{"t": T0, "event": "control_start", "replicas": ["vllm-0"]},
           decide(60, "start", "vllm-1"),
           ec2(65, "vllm-1", "pending", "stopped"), ec2(70, "vllm-1", "running", "pending"),
           *serve(up, "vllm-1", up - 60, [0, 1])]
    if down is None:
        return ev + tail(["vllm-1"], end=1235)
    ev += [decide(down, "remove", "vllm-1", load=1.0),
           {"t": T0 + down, "event": "endpoints", "names": ["vllm-0"]},
           drain(down + 0.5, "vllm-1")]
    if down + 30 > 1200:
        return ev + tail(["vllm-1"], end=1235)
    ev += [drained(down + 30, "vllm-1", 29.5, True), stop(down + 30, "vllm-1", "scale in"),
           ec2(down + 31, "vllm-1", "stopping", "running"),
           ec2(down + 40, "vllm-1", "stopped", "stopping"), removed(down + 40, "vllm-1")]
    return ev + tail([], end=1205)


def requests(late: int, refused: int = 0, n: int = 20) -> list[tuple[float, str, str]]:
    """n requests a minute apart, from 30 s: the first `late` wait 2 s for a first token,
    the next `refused` get HTTP 503, the others wait 0.3 s."""
    return [(30.0 + 60 * i, "503" if late <= i < late + refused else "200",
             "2.0" if i < late else "" if i < late + refused else "0.3") for i in range(n)]


@pytest.fixture
def variants(tmp_path: Path) -> Path:
    """A fleet folder with variants of both rules, a repeat, scale-ins and a fixed fleet
    of three."""
    runs = tmp_path / "autoscale_big"
    runs.mkdir()
    q2 = {**THRESHOLD, "queue_hi": 2.0}
    h10, h14 = {**PREDICTIVE, "headroom": 1.0}, {**PREDICTIVE, "headroom": 1.4}
    during = requests(6)
    during[15] = (930.0, "503", "")  # refused while threshold_stock_1 removes vllm-1
    for name, events, reqs in [
            ("static3_best_1", fixed(3), requests(0)),
            ("threshold_stock_1", one_scale_out(THRESHOLD, 300, 900), during),
            ("threshold_best_1", one_scale_out(THRESHOLD, 160, 840), requests(3)),
            ("threshold-q2_stock_1", one_scale_out(q2, 250, None), requests(4)),
            ("threshold-q2_best_1", one_scale_out(q2, 130, 1100), requests(2)),
            ("predictive_stock_1", one_scale_out(PREDICTIVE, 280, 1000, 450.0), requests(3, 1)),
            ("predictive-h1.0_stock_1", one_scale_out(h10, 320, 800, 450.0), requests(5)),
            ("predictive-h1.0_stock_2", one_scale_out(h10, 340, 700, 440.0), requests(7)),
            ("predictive-h1.4_stock_1", one_scale_out(h14, 200, None, 450.0), requests(1)),
            ("predictive-h1.0_best_1", one_scale_out(h10, 170, 800, 150.0), requests(2)),
            ("predictive-h1.4+d120_best_1",
             one_scale_out({**h14, "scale_in_delay_s": 120.0}, 120, 1190, 150.0), requests(0))]:
        write_run(runs, name, events, recorded=0.6, requests=reqs)
    return runs


def test_a_run_name_carries_its_variant_and_the_log_its_settings(variants: Path) -> None:
    run = a.load_run(variants, "predictive-h1.4+d120_best_1")
    assert (run.rule, run.variant, run.start, run.repeat) == ("predictive", "h1.4+d120", "best", 1)
    assert run.settings["headroom"] == 1.4 and run.settings["scale_in_delay_s"] == 120.0
    assert run.settings["startup_s"] == 150.0
    plain = a.load_run(variants, "threshold_stock_1")
    assert (plain.rule, plain.variant, plain.settings["queue_hi"]) == ("threshold", "", 5.0)
    assert a.variant_settings("predictive", "h1.4+d120+r3") == {
        "headroom": 1.4, "scale_in_delay_s": 120.0, "per_replica_rps": 3.0}
    assert a.variant_settings("threshold", "q2+d120+c30") == {
        "queue_hi": 2.0, "stable_in_s": 120.0, "cooldown_out_s": 30.0}
    assert a.variant_settings("threshold", "") == {}


@pytest.mark.parametrize(("rule", "variant", "flags"), [
    ("predictive", "h1.0+d120+r3", "--headroom 1.0 --scale-in-delay 120 --per-replica-rps 3"),
    ("threshold", "q2+d120+c30", "--queue-hi 2 --stable-in 120 --cooldown-out 30")])
def test_a_variant_names_its_settings_as_the_controller_logs_them(
        rule: str, variant: str, flags: str) -> None:
    """`flags` is what the driver gives the controller for the variant (variant_args in
    gpu_night.sh); the rule the controller builds from them is what its `config` event
    logs, and where the analysis looks the variant's settings up."""
    args = controller._parser().parse_args(
        ["--rule", rule, "--per-replica-rps", "3.5", *flags.split()])
    controller._fill_defaults(args)
    scaler = controller.build_scaler(args)
    assert dataclasses.is_dataclass(scaler) and not isinstance(scaler, type)
    logged = dataclasses.asdict(scaler)
    want = a.variant_settings(rule, variant)
    assert len(want) == 3 and {k: logged[k] for k in want} == want


@pytest.mark.parametrize("name", [
    "predictive-_best_1", "predictive-h_best_1", "predictive-H1_best_1", "threshold-q2+_stock_1",
    "threshold-q2++d120_stock_1", "threshold-q2_d120_stock_1", "threshold-q1.2.3_best_1",
    "predictive-h1.0_warm_1", "predictive-h1.0_best"])
def test_a_name_with_a_malformed_variant_is_not_a_run(name: str) -> None:
    assert a.NAME.match(name) is None


def test_variants_sort_after_the_plain_rule_setting_by_setting() -> None:
    names = ["h1.4", "h1.0+d120", "", "h1.0", "h1.0+d60"]
    assert sorted(names, key=a.variant_order) == ["", "h1.0", "h1.0+d60", "h1.0+d120", "h1.4"]


def test_repeats_are_grouped_by_rule_variant_and_start(variants: Path) -> None:
    runs = a.load_runs(variants)
    assert [[r.name for r in g] for g in a.groups(runs)] == [
        ["static3_best_1"],
        ["threshold_stock_1"], ["threshold-q2_stock_1"],
        ["threshold_best_1"], ["threshold-q2_best_1"],
        ["predictive_stock_1"], ["predictive-h1.0_stock_1", "predictive-h1.0_stock_2"],
        ["predictive-h1.4_stock_1"],
        ["predictive-h1.0_best_1"], ["predictive-h1.4+d120_best_1"]]
    assert a.is_fleet(runs)


def test_the_window_figure_shows_one_setting_with_both_starts(variants: Path) -> None:
    runs = a.load_runs(variants)
    assert [r.name for r in a.pick(runs)] == ["threshold_stock_1", "threshold_best_1"]
    # without the plain rule's best run, the first variant that ran with both starts
    fewer = [r for r in runs if r.name != "threshold_best_1"]
    assert [r.name for r in a.pick(fewer)] == ["threshold-q2_stock_1", "threshold-q2_best_1"]
    # the plain predictive rule ran with the stock start only: h1.0 ran with both
    assert [r.name for r in a.pick(runs, rule="predictive")] == [
        "predictive-h1.0_stock_1", "predictive-h1.0_best_1"]
    assert a.pick([]) == []


def summary_of(folder: Path, tmp_path: Path, *more: str) -> tuple[str, list[Path]]:
    """The summary main() writes, with both figures recorded instead of drawn."""
    curves: list[Path] = []

    def curve(runs: Any, path: Path) -> Path:
        a.frontier_points(runs)  # refuses as the real figure does
        curves.append(path)
        return path

    a.main(["--dir", str(folder), "--figure", str(tmp_path / "figs" / "window.pdf"), *more],
           draw=lambda s, p: p, curve=curve)
    return (folder / "summary.md").read_text(), curves


def test_cost_against_lateness_has_one_row_per_rule_variant_and_start(
        variants: Path, tmp_path: Path) -> None:
    text, curves = summary_of(variants, tmp_path)
    assert curves == [tmp_path / "figs" / "autoscale_big_frontier.pdf"]  # next to the other
    rows = [x for x in a_section(text, "## Cost against lateness") if x.startswith("| ")][2:]
    assert len(rows) == 10
    assert rows[0] == "| Fixed, 3 | -- | best | 1 | 1.000 | 0.00 | 100.00 | 0.00 | 0.30 | 0 " \
                      "| 0 | n 3 |"
    # 6 late and 1 refused of 20; vllm-1's machine ran from 70 s to 931 s
    assert rows[1] == "| Threshold | -- | stock | 1 | 0.573 | 30.00 | 65.00 | 35.00 | 2.00 " \
                      "| 1 | 1 | queue_hi 5 |"
    assert rows[2] == "| Threshold | q2 | stock | 1 | 0.647 | 20.00 | 80.00 | 20.00 | 2.00 " \
                      "| 1 | 0 | queue_hi 2 |"
    # the mean of the two repeats, and each in brackets; their look-aheads differ
    assert rows[6] == "| Predictive | h1.0 | stock | 1, 2 | 0.531 (0.545, 0.517) " \
                      "| 30.00 (25.00, 35.00) | 70.00 (75.00, 65.00) | 30.00 (25.00, 35.00) " \
                      "| 2.00 (2.00, 2.00) | 1 (1, 1) | 1 (1, 1) " \
                      "| headroom 1, scale_in_delay_s 300, startup_s 450 / 440 |"
    assert rows[9] == "| Predictive | h1.4+d120 | best | 1 | 0.647 | 0.00 | 100.00 | 0.00 " \
                      "| 0.30 | 1 | 1 | headroom 1.4, scale_in_delay_s 120, startup_s 150 |"
    # the other tables name the variant with the rule
    assert "| Predictive, h1.0 | stock | 1, 2 | 0.531 (0.545, 0.517) |" in text
    assert "Predictive, h1.4+d120 & best & 0.65 & 100.0\\% & 0.30 & 1 & 1 \\\\" in text
    assert f"- Figure of cost against lateness ({curves[0]}): " in text
    assert "its name says" not in text  # every name agrees with its log


def test_scale_ins_of_the_variants_with_the_requests_that_arrived_meanwhile(
        variants: Path, tmp_path: Path) -> None:
    text, _ = summary_of(variants, tmp_path)
    # the request refused at 930 s arrived while vllm-1 was removed (900 to 940 s)
    # (it got no first token, and was under way then: the 1 before the last slash)
    assert "| `threshold_stock_1` | vllm-1 | 15.0 | 10.0 | 1 | 29.5 | yes | -- | 31.0 | 40.0 " \
           "| 1 | 0 | 1 / 0 | 1 / 0 |  |" in text
    # decided 10 s before the shutdown, which stopped the machine itself 13 s later
    assert "| `predictive-h1.4+d120_best_1` | vllm-1 | 19.8 | 17.8 | 1 | -- | -- | -- | 13.0 " \
           "| -- | 0 | 0 | 0 / 0 | 0 / 0 | not stopped when the window ended |" in text
    assert "Scale-ins: 8 in all, 0 of them of a replica still starting" in text


def test_a_name_that_disagrees_with_its_log_is_noted(variants: Path, tmp_path: Path) -> None:
    write_run(variants, "predictive-h1.6_best_1", one_scale_out(PREDICTIVE, 150, None, 150.0),
              recorded=0.6, requests=requests(0))
    text, _ = summary_of(variants, tmp_path)
    assert "- `predictive-h1.6_best_1`: its name says headroom 1.6, but the controller's " \
           "`config` event has 1.2." in text


def test_a_variant_run_without_its_done_file_is_listed_and_not_read(
        variants: Path, tmp_path: Path) -> None:
    (variants / "predictive-h1.4_stock_1.done").unlink()
    assert a.unfinished(variants) == ["predictive-h1.4_stock_1"]
    assert "predictive-h1.4_stock_1" not in [r.name for r in a.load_runs(variants)]
    text, _ = summary_of(variants, tmp_path)
    assert "- `predictive-h1.4_stock_1`: not finished (no `predictive-h1.4_stock_1.done`); " \
           "not read." in text


def a_section(text: str, heading: str) -> list[str]:
    lines = text.splitlines()
    start = lines.index(heading)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
               len(lines))
    return lines[start:end]


# ---------------------------------------------------------------- cost against lateness: the figure

def test_frontier_points_are_the_mean_of_the_repeats_with_direct_labels(variants: Path) -> None:
    pts = {(p.rule, p.variant, p.start): p for p in a.frontier_points(a.load_runs(variants))}
    assert len(pts) == 10
    p = pts["predictive", "h1.0", "stock"]
    assert p.gpu_h == pytest.approx((1961 / 3600, 1861 / 3600))
    assert p.missed == (25.0, 35.0) and p.x == pytest.approx(1911 / 3600) and p.y == 30.0
    assert (p.kind, p.headroom, p.label) == ("predictive", 1.0, "h1.0")
    # the plain rules are named by their own values of what their variants change
    assert pts["predictive", "", "stock"].label == "h1.2+d300"
    assert pts["threshold", "", "best"].label == "q5"
    assert pts["threshold", "q2", "best"].label == "q2"
    fixed3 = pts["static3", "", "best"]
    assert (fixed3.kind, fixed3.label, fixed3.y) == ("fixed", "3 fixed", 0.0)
    # late or failed: 3 late and 1 refused of 20
    assert pts["predictive", "", "stock"].y == 20.0


def test_the_frontier_figure_is_drawn(variants: Path, tmp_path: Path) -> None:
    path = a.frontier(a.load_runs(variants), tmp_path / "out" / "frontier.pdf")
    assert path.stat().st_size > 1000


def test_the_frontier_is_refused_when_a_start_has_a_single_point(
        folder: Path, variants: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # the first folder: threshold with both starts, predictive with the stock start only
    with pytest.raises(a.NoCurve, match="the best start has one point only \\(Threshold\\)"):
        a.frontier(a.load_runs(folder), tmp_path / "no.pdf")
    assert not (tmp_path / "no.pdf").exists()
    only_fixed = [r for r in a.load_runs(variants) if r.rule.startswith("static")]
    with pytest.raises(a.NoCurve, match="no finished run of the threshold or the predictive"):
        a.frontier_points(only_fixed)
    # one start alone is a curve
    stock = [r for r in a.load_runs(variants) if r.start == "stock"]
    assert len(a.frontier_points(stock)) == 5
    # main says why and still writes the summary, without the figure's note
    text, curves = summary_of(folder, tmp_path)
    assert curves == [] and "Figure of cost against lateness" not in text
    assert "## Cost against lateness" in text
    assert "figure of cost against lateness not drawn: the best start has one point only" \
           in capsys.readouterr().err


def test_the_frontier_path_follows_the_run_folder_and_the_other_figure(tmp_path: Path) -> None:
    results = a.ROOT / "results"
    assert a.frontier_path(results / "autoscale_fleet") == a.FIGURES / "autoscale_frontier.pdf"
    assert a.frontier_path(results / "autoscale_big") == a.FIGURES / "autoscale_big_frontier.pdf"
    assert a.frontier_path(results / "autoscale_big", tmp_path / "x.pdf") == (
        tmp_path / "autoscale_big_frontier.pdf")


def test_the_frontier_path_can_be_given(variants: Path, tmp_path: Path) -> None:
    _, curves = summary_of(variants, tmp_path, "--frontier", str(tmp_path / "curve.pdf"))
    assert curves == [tmp_path / "curve.pdf"]


def test_a_folder_without_variants_keeps_its_labels_and_gains_the_fleet_tables(
        folder: Path, tmp_path: Path) -> None:
    runs = a.load_runs(folder)
    assert {r.variant for r in runs} == {""}
    assert [(g[0].rule, g[0].start) for g in a.groups(runs)] == [
        ("static2", "best"), ("static4", "best"), ("threshold", "stock"), ("threshold", "best"),
        ("predictive", "stock")]
    text, _ = summary_of(folder, tmp_path)
    assert "| Threshold | stock | 1 | 0.919 |" in text  # "Per rule and start", as before
    assert "| Threshold | -- | stock | 1 | 0.919 | 25.00 | 50.00 | 50.00 | 2.50 | 5 | 3 | -- |" \
           in text
    assert "| Fixed, 4 | -- | best | 1 | 1.333 |" in text and "Threshold, " not in text


# ---------------------------------------------------------------- what a scale-in can cost

def test_an_answer_without_the_servers_last_chunk_is_cut_off(tmp_path: Path) -> None:
    rows = [(10.0, "200", "0.3"), (20.0, "200", "0.4", 5.0, 0), (30.0, "200", "1.5", 9.0, 0),
            (40.0, "503", "", 0.1, 0), (50.0, "-1", "", 2.0, 0)]
    write_run(tmp_path, "threshold_best_1", one_scale_out(THRESHOLD, 160, None), 0.6, rows)
    req = a.read_requests(tmp_path / "scale_threshold_best_1.csv")
    assert req.cut == [False, True, True, False, False] and req.cut_off == 2
    assert req.ended == [11.0, 25.0, 39.0, 40.1, 52.0]
    # the first token of the answer cut off at 25 s came in time: it is still not `within`
    assert (req.over, req.within, req.missed) == (1, 1, 4)
    assert [req.bad(i) for i in range(5)] == [False, True, True, True, True]
    # a server that sends no token counts at all: nothing can be told, nothing is cut off
    plain = [(at, status, t, 1.0, 0) for at, status, t, *_ in rows]
    write_run(tmp_path, "threshold_best_2", one_scale_out(THRESHOLD, 160, None), 0.6, plain)
    silent = a.read_requests(tmp_path / "scale_threshold_best_2.csv")
    assert silent.cut_off == 0 and (silent.over, silent.within) == (1, 2)


def test_requests_under_way_during_a_span_are_counted_whenever_they_arrived() -> None:
    req = a.Requests([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [0.3, 0.4, None, None, 0.2, 0.5],
                     0, 2, ["200", "200", "-1", "-1", "200", "200"],
                     cut=[False, True, False, False, True, False],
                     ended=[11.0, 45.0, 44.0, None, 51.0, 61.0])
    # 20 s was cut off at 45 s and 30 s failed at 44 s: both were under way from 42 to 48 s
    assert a.under_way_between(req, 42.0, 48.0) == (1, 1)
    # with no end on record, a request counts where it arrived (40 s)
    assert a.under_way_between(req, 35.0, 42.0) == (2, 1)
    assert a.under_way_between(req, 46.0, 55.0) == (0, 1)  # the one cut off at 51 s
    assert a.under_way_between(req, 52.0, 70.0) == (0, 0)  # 60 s was answered in full


def cut_short(variants: Path) -> None:
    """threshold-d60_best_1: vllm-1 is removed at 600 s with requests still on it. Its
    drain ends without it being empty, and when its machine leaves `running` at 631 s
    two answers under way are cut off and a third request gets no first token."""
    events = one_scale_out({**THRESHOLD, "stable_in_s": 60.0}, 160, 600)
    for e in events:
        if e["event"] == "drained":
            e.update(empty=False, arrived=2, last_arrival_s=12.5)
    rows: list[tuple[Any, ...]] = [
        *requests(2), (590.0, "200", "0.4", 41.0, 0), (595.0, "200", "0.5", 36.0, 0),
        (598.0, "-1", "", 33.0, 0), (610.0, "200", "0.3")]
    write_run(variants, "threshold-d60_best_1", events, recorded=0.6, requests=rows)


def test_requests_a_scale_in_cut_off_show_in_its_row_and_count_as_failed(
        variants: Path, tmp_path: Path) -> None:
    cut_short(variants)
    run = a.load_run(variants, "threshold-d60_best_1")
    (gone,) = run.removals
    assert (gone.empty, gone.arrived, gone.last_arrival_s) == (False, 2, 12.5)
    assert run.req.cut_off == 2 and run.req.missed == 5  # 2 late, 2 cut off, 1 failed
    assert run.missed_pct == pytest.approx(100 * 5 / 24)
    text, _ = summary_of(variants, tmp_path)
    # arrived meanwhile: 610 and 630 s, both answered; the three it held arrived before
    assert "| `threshold-d60_best_1` | vllm-1 | 10.0 | 7.3 | 1 | 29.5 | no " \
           "| 2 (last after 12.5 s) | 31.0 | 40.0 | 2 | 0 | 0 / 0 | 1 / 2 |  |" in text
    per_run = a_section(text, "## Per run")
    assert "| no first token (503 / other) | cut off | scale-outs |" in per_run[4]
    assert "| 2 (8.33%) | 79.17% | 0 / 1 | 2 | 1 | 1 | 100.0 | 0 | 15 |" in "\n".join(per_run)
    assert "| Threshold | d60 | best | 1 | 0.489 | 8.33 | 79.17 | 20.83 | 2.00 | 1 | 1 " \
           "| queue_hi 5, stable_in_s 60 |" in text
    assert "- `threshold-d60_best_1`: 2 answer(s) were cut off after their first token." in text
    pts = {(p.rule, p.variant, p.start): p for p in a.frontier_points(a.load_runs(variants))}
    assert pts["threshold", "d60", "best"].y == pytest.approx(100 * 5 / 24)


def test_a_removal_that_was_given_up_is_listed_as_kept_in_service(
        variants: Path, tmp_path: Path) -> None:
    events = one_scale_out({**THRESHOLD, "cooldown_out_s": 30.0}, 160, 700)
    events += [decide(500, "remove", "vllm-1", load=1.0),
               {"t": T0 + 620, "event": "kept", "replica": "vllm-1", "instance": "i-1",
                "why": "llm-d's endpoints file could not be written", "waited_s": 120.0}]
    for e in events:
        if e["event"] == "drained":
            e.update(arrived=0, last_arrival_s=None)
    write_run(variants, "threshold-c30_best_1", events, recorded=0.6, requests=requests(0))
    run = a.load_run(variants, "threshold-c30_best_1")
    given_up, done = run.removals
    # a removal that was given up is no scale-in: the replica went on serving
    assert (run.ins, run.given_up) == (1, 1) and (given_up.kept, done.kept) == (True, False)
    assert (given_up.decided_s, given_up.kept_s, given_up.removed_s) == (500.0, 620.0, None)
    assert (given_up.served_s, done.served_s) == (340.0, 540.0)  # it served on in between
    text, _ = summary_of(variants, tmp_path)
    # meanwhile is the two minutes until it was given up: the requests of 510 and 570 s
    assert "| `threshold-c30_best_1` | vllm-1 | 8.3 | 5.7 | 1 | -- | -- | -- | -- | -- | 2 | 0 " \
           "| 0 / 0 | 0 / 0 | given up: llm-d's endpoints file could not be written; kept in " \
           "service |" in text
    assert "| `threshold-c30_best_1` | vllm-1 | 11.7 | 9.0 | 1 | 29.5 | yes | 0 | 31.0 | 40.0 " \
           "| 0 | 0 | 0 / 0 | 0 / 0 |  |" in text
    assert "- `threshold-c30_best_1`: 1 removal was given up (llm-d's endpoints file could " \
           "not be written); the replica stayed in service, and the rule decided again. Not " \
           "counted among its 1 scale-in(s)." in text
    # nor in the tables, nor in the row for the paper
    row = next(x for x in a_section(text, "## Cost against lateness")
               if x.startswith("| Threshold | c30 | best |"))
    assert row.split(" | ")[9:11] == ["1", "1"]  # scale-outs, scale-ins
    latex = next(x for x in text.splitlines() if x.startswith("Threshold, c30 & best & "))
    assert latex.endswith(" & 1 & 1 \\\\")  # one scale-out, one scale-in


def test_a_removal_given_up_at_the_time_limit_or_not_read_says_so(
        variants: Path, tmp_path: Path) -> None:
    """The two other ends of a drain: requests still reached the replica at the time
    limit (kept), and its metrics could not be read (empty unknown)."""
    events = one_scale_out({**THRESHOLD, "cooldown_out_s": 30.0}, 160, 1000)
    for e in events:
        if e["event"] == "drained":
            e.update(empty=None, arrived=2, last_arrival_s=4.0)
    events += [decide(300, "remove", "vllm-1", load=1.0), drain(300.5, "vllm-1"),
               {**drained(900, "vllm-1", 600.0, False), "arrived": 41, "last_arrival_s": 598.2},
               {"t": T0 + 900, "event": "kept", "replica": "vllm-1", "instance": "i-1",
                "why": "requests were still being sent to it", "waited_s": 600.0}]
    events.sort(key=lambda e: e["t"])
    write_run(variants, "threshold-c30_best_1", events, recorded=0.6, requests=requests(0))
    run = a.load_run(variants, "threshold-c30_best_1")
    given_up, done = run.removals
    assert (run.ins, run.given_up) == (1, 1)
    assert (given_up.kept_why, given_up.arrived, given_up.empty) == (
        "requests were still being sent to it", 41, False)
    assert done.empty is None and done.why == "scale in"
    text, _ = summary_of(variants, tmp_path)
    rows = [x for x in a_section(text, "## Every scale-in")
            if x.startswith("| `threshold-c30_best_1` |")]
    assert rows[0].endswith("| given up: requests were still being sent to it; kept in service |")
    assert "| 600.0 | no | 41 (last after 598.2 s) |" in rows[0]
    assert rows[1].endswith("| its metrics could not be read: not known whether it was empty |")
    assert "| 29.5 | -- | 2 (last after 4.0 s) |" in rows[1]


def test_with_one_pool_machine_a_removal_given_up_is_noted_too(tmp_path: Path) -> None:
    """The one-hour layout has no table of scale-ins: its notes must not say that no run
    scaled in, for a reason that is not the real one, when a removal was tried."""
    events = [e for e in one_scale_out(THRESHOLD, 160, None)
              if e.get("replica") in (None, "vllm-1")]
    for e in events:
        if e["event"] == "config":
            e["pool"] = {"i-1": "vllm-1"}
    write_run(tmp_path, "threshold_best_1", events, recorded=0.6, requests=requests(0))
    runs = a.load_runs(tmp_path)
    assert not a.is_fleet(runs) and "- No run scaled in." in a.summary_md(tmp_path, runs)
    events += [decide(500, "remove", "vllm-1", load=1.0),
               {"t": T0 + 620, "event": "kept", "replica": "vllm-1", "instance": "i-1",
                "why": "llm-d's endpoints file could not be written", "waited_s": 120.0}]
    write_run(tmp_path, "threshold_best_1", events, recorded=0.6, requests=requests(0))
    runs = a.load_runs(tmp_path)
    assert not a.is_fleet(runs) and (runs[0].ins, runs[0].given_up) == (0, 1)
    text = a.summary_md(tmp_path, runs)
    assert "No run scaled in" not in text and "## Every scale-in" not in text
    assert "- `threshold_best_1`: 1 removal was given up (llm-d's endpoints file could not be " \
           "written); the replica stayed in service, and the rule decided again. Not counted " \
           "among its 0 scale-in(s)." in text


# ---------------------------------------------------------------- runs that are not used

def test_a_run_that_ended_before_its_load_and_earlier_attempts_are_listed(
        variants: Path, tmp_path: Path) -> None:
    log = (variants / "threshold_best_1.jsonl").read_text()
    (variants / "threshold-c30_best_1.jsonl").write_text(log)  # no request file, no .done
    (variants / "threshold_best_1.jsonl.attempt_221530").write_text(log)
    (variants / "scale_threshold_best_1.csv.attempt_221530").write_text("")
    (variants / "boot_threshold_best_1.attempt_221530").mkdir()
    (variants / "notes.jsonl.attempt_1").write_text("")  # not a run's name: not listed
    assert a.unfinished(variants) == ["threshold-c30_best_1"]
    assert a.earlier_attempts(variants) == [
        ("threshold_best_1.jsonl.attempt_221530", "threshold_best_1")]
    assert "threshold-c30_best_1" not in [r.name for r in a.load_runs(variants)]
    text, _ = summary_of(variants, tmp_path)
    assert "- `threshold-c30_best_1`: not finished (no `threshold-c30_best_1.done`, and no " \
           "request file `scale_threshold-c30_best_1.csv`); not read." in text
    assert "- `threshold_best_1.jsonl.attempt_221530` (and the other files with that ending): " \
           "an earlier attempt at `threshold_best_1`, set aside when the driver ran it again; " \
           "not read." in text
    assert "Used: " in text and "`threshold-c30_best_1`," not in text.split("Not used")[0]


def test_repeats_that_ran_with_different_settings_are_shown_and_noted(
        variants: Path, tmp_path: Path) -> None:
    # as SCALE_RPS=3.0 in the session of the second repeat would give
    slower = {**PREDICTIVE, "per_replica_rps": 3.0}
    write_run(variants, "predictive_stock_2", one_scale_out(slower, 280, 1000, 450.0),
              recorded=0.6, requests=requests(3))
    runs = a.load_runs(variants)
    plain = next(g for g in a.groups(runs) if g[0].name == "predictive_stock_1")
    assert [r.name for r in plain] == ["predictive_stock_1", "predictive_stock_2"]
    assert a.differing(plain) == ["per_replica_rps"]
    assert a.differing(next(g for g in a.groups(runs) if g[0].name == "threshold_stock_1")) == []
    text, _ = summary_of(variants, tmp_path)
    row = next(x for x in a_section(text, "## Cost against lateness")
               if x.startswith("| Predictive | -- | stock | 1, 2 |"))
    assert row.endswith("| headroom 1.2, scale_in_delay_s 300, startup_s 450, "
                        "per_replica_rps 3.5 / 3 |")
    assert "- `predictive_stock_1`, `predictive_stock_2`: averaged as repeats, but they did " \
           "not run with the same settings: per_replica_rps 3.5 / 3." in text
    # the look-ahead of the two h1.0 repeats differs too (it was measured, not given)
    assert "- `predictive-h1.0_stock_1`, `predictive-h1.0_stock_2`: averaged as repeats, but " \
           "they did not run with the same settings: startup_s 450 / 440." in text


# ---------------------------------------------------------------- the figure's lines and labels

def test_a_line_joins_only_points_that_differ_in_headroom_alone(variants: Path) -> None:
    def lines(runs: Sequence[a.Run]) -> list[list[str]]:
        return [[f"{p.label} {p.start}" for p in line]
                for line in a.frontier_lines(a.frontier_points(runs))]

    # stock: h1.0, the plain rule (h1.2) and h1.4. best: h1.0 and h1.4+d120 differ in the
    # scale-in delay as well, so no line joins them
    assert lines(a.load_runs(variants)) == [["h1.0 stock", "h1.2+d300 stock", "h1.4 stock"]]
    d120 = {**PREDICTIVE, "headroom": 1.0, "scale_in_delay_s": 120.0}
    write_run(variants, "predictive-h1.0+d120_best_1", one_scale_out(d120, 170, 700, 150.0),
              recorded=0.6, requests=requests(4))
    write_run(variants, "predictive-r3.0_stock_1",
              one_scale_out({**PREDICTIVE, "per_replica_rps": 3.0}, 260, 900, 450.0),
              recorded=0.6, requests=requests(2))
    runs = a.load_runs(variants)
    # the two with d120 make their own line; r3.0 has the plain rule's headroom and is on none
    assert lines(runs) == [["h1.0 stock", "h1.2+r3.5+d300 stock", "h1.4 stock"],
                           ["h1.0+d120 best", "h1.4+d120 best"]]
    fig = a.draw_frontier(runs)
    try:
        drawn = [len(line.get_xydata()) for line in fig.axes[0].lines
                 if len(line.get_xydata()) > 1]
    finally:
        close(fig)
    assert drawn == [3, 2]


def test_points_with_different_look_aheads_are_not_joined_and_the_summary_says_so(
        variants: Path, tmp_path: Path) -> None:
    """Without SCALE_LEAD_BEST the driver gives each predictive run the mean start time of
    the threshold runs finished so far: a sweep of headroom then changes the look-ahead
    too, and a line through its points would not read as headroom alone."""
    write_run(variants, "predictive-h1.4_best_1",
              one_scale_out({**PREDICTIVE, "headroom": 1.4}, 150, 900, 236.0),
              recorded=0.6, requests=requests(1))
    runs = a.load_runs(variants)
    best = [[p.label for p in line] for line in a.frontier_lines(a.frontier_points(runs))
            if line[0].start == "best"]
    assert best == []  # h1.0 looked ahead by 150 s, h1.4 by 236 s
    text, _ = summary_of(variants, tmp_path)
    assert "Those of the best start did not all look ahead by the same time (startup_s " \
           "150 / 236): points with different look-aheads are not joined." in text
    assert "Those of the stock start" not in text
    # the same look-ahead: joined
    write_run(variants, "predictive-h1.4_best_1",
              one_scale_out({**PREDICTIVE, "headroom": 1.4}, 150, 900, 150.0),
              recorded=0.6, requests=requests(1))
    lines = a.frontier_lines(a.frontier_points(a.load_runs(variants)))
    assert [[p.label for p in line] for line in lines if line[0].start == "best"] == [
        ["h1.0", "h1.4"]]


Box = tuple[float, float, float, float]


def close(fig: Any) -> None:
    import matplotlib.pyplot as plt

    plt.close(fig)


def crosses(p: tuple[float, float], q: tuple[float, float], box: Box) -> bool:
    """Does the segment p-q pass through the box?"""
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for step, room in ((-dx, p[0] - box[0]), (dx, box[2] - p[0]),
                       (-dy, p[1] - box[1]), (dy, box[3] - p[1])):
        if step == 0:
            if room < 0:
                return False
        elif step < 0:
            t0 = max(t0, room / step)
        else:
            t1 = min(t1, room / step)
    return t0 < t1


def label_clashes(fig: Any) -> list[str]:
    """Measured on the drawn figure: every label whose box meets a joined line, a mean
    marker (5.5 points wide), another label, or the edge of the axes."""
    ax = fig.axes[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    half = 2.75 * fig.dpi / 72
    pieces: list[tuple[tuple[float, float], tuple[float, float]]] = []
    markers: list[Box] = []
    for line in ax.lines:
        on_page = [(float(x), float(y)) for x, y in ax.transData.transform(line.get_xydata())]
        pieces += list(zip(on_page, on_page[1:]))
        if len(on_page) == 1:
            (x, y), = on_page
            markers.append((x - half, y - half, x + half, y + half))
    boxes: list[tuple[str, Box]] = []
    for t in ax.texts:
        e = t.get_window_extent(renderer)
        boxes.append((t.get_text(), (e.x0, e.y0, e.x1, e.y1)))
    frame = ax.get_window_extent()

    def meet(b: Box, c: Box) -> bool:
        return b[0] < c[2] and c[0] < b[2] and b[1] < c[3] and c[1] < b[3]

    out = []
    for i, (text, b) in enumerate(boxes):
        if any(crosses(p, q, b) for p, q in pieces):
            out.append(f"{text}: under a line")
        if any(meet(b, m) for m in markers):
            out.append(f"{text}: on a marker")
        out += [f"{text}: on the label {other}" for other, c in boxes[i + 1:] if meet(b, c)]
        if not (frame.x0 <= b[0] and b[2] <= frame.x1 and frame.y0 <= b[1] and b[3] <= frame.y1):
            out.append(f"{text}: outside the axes")
    return out


def test_no_label_of_the_frontier_meets_a_line_a_marker_or_another_label(
        variants: Path) -> None:
    runs = a.load_runs(variants)
    fig = a.draw_frontier(runs)
    try:
        assert len(fig.axes) == 1  # one y-axis
        texts = sorted(t.get_text() for t in fig.axes[0].texts)
        assert texts == sorted(p.label for p in a.frontier_points(runs)) and len(texts) == 10
        assert label_clashes(fig) == []
    finally:
        close(fig)


def example(shift: float = 0.0) -> list[a.Point]:
    """The run list the documentation gives (three fixed fleets; each rule at two
    settings with both starts), at plausible places. To the right of the stock h1.0 is
    its own line, and above it two other points. `shift` moves the stock runs sideways."""
    P = a.Point
    return [P("static2", "", "best", (4.0,), (30.0,), "2 fixed"),
            P("static3", "", "best", (6.0,), (6.0,), "3 fixed"),
            P("static4", "", "best", (8.0,), (0.3,), "4 fixed"),
            P("threshold", "", "stock", (5.1 + shift,), (9.0,), "q5"),
            P("threshold", "q2", "stock", (5.55 + shift,), (6.0,), "q2"),
            P("threshold", "", "best", (4.9,), (4.0,), "q5"),
            P("threshold", "q2", "best", (5.3,), (2.2,), "q2"),
            P("predictive", "h1.0", "stock", (5.35 + shift,), (5.0,), "h1.0", 1.0),
            P("predictive", "h1.4", "stock", (6.7 + shift,), (1.2,), "h1.4", 1.4),
            P("predictive", "h1.0", "best", (5.1,), (2.5,), "h1.0", 1.0),
            P("predictive", "h1.4", "best", (6.3,), (0.5,), "h1.4", 1.4)]


@pytest.mark.parametrize("shift", [0.0, 0.1, -0.1, 0.25])
def test_labels_stay_clear_in_the_documented_run_list(
        shift: float, monkeypatch: pytest.MonkeyPatch) -> None:
    pts = example(shift)
    monkeypatch.setattr(a, "frontier_points", lambda runs: pts)
    fig = a.draw_frontier([])
    try:
        assert len(fig.axes[0].texts) == 11 and label_clashes(fig) == []
    finally:
        close(fig)


def test_a_label_takes_the_place_that_costs_least_when_none_is_free(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Three points in a row, almost touching, between two lines: the middle label has
    no free place in any ring. It must not land on a marker or a label; a line is the
    lesser evil."""
    P = a.Point
    pts = [P("predictive", "h1.0", "stock", (5.00,), (2.0,), "h1.0", 1.0),
           P("predictive", "h1.2", "stock", (5.01,), (2.0,), "h1.2", 1.2),
           P("predictive", "h1.4", "stock", (5.02,), (2.0,), "h1.4", 1.4),
           P("threshold", "", "stock", (4.0,), (20.0,), "q5"),
           P("threshold", "q2", "stock", (6.0,), (0.2,), "q2")]
    monkeypatch.setattr(a, "frontier_points", lambda runs: pts)
    fig = a.draw_frontier([])
    try:
        bad = [c for c in label_clashes(fig) if not c.endswith("under a line")]
        assert bad == [] and len(fig.axes[0].texts) == 5
    finally:
        close(fig)


def test_the_piece_of_a_line_inside_a_box_is_measured() -> None:
    box = (0.0, 0.0, 10.0, 4.0)
    assert a._inside((-5.0, 2.0), (15.0, 2.0), box) == 10.0  # straight through
    assert a._inside((2.0, 2.0), (6.0, 2.0), box) == 4.0  # all inside
    assert a._inside((-5.0, 5.0), (15.0, 5.0), box) == 0.0  # above it
    assert a._inside((5.0, -3.0), (5.0, 1.0), box) == 1.0  # ends inside
    assert a._inside((0.0, 0.0), (10.0, 4.0), box) == pytest.approx(math.hypot(10, 4))
    assert a._inside((12.0, 0.0), (12.0, 4.0), box) == 0.0  # beside it, parallel to its side
    assert a._gap(5.0, 2.0, box) == 0.0 and a._gap(13.0, 8.0, box) == 5.0
