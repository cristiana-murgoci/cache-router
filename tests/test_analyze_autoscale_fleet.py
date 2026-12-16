"""analyze_autoscale_real on a fleet: three pool machines, several scale-outs and
scale-ins, a start AWS refused, a 503, and fixed fleets of four and two."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from experiments import analyze_autoscale_real as a

T0 = 5000.0  # control_start, wall clock
POOL = {"i-1": "vllm-1", "i-2": "vllm-2", "i-3": "vllm-3"}
INSTANCE = {rep: inst for inst, rep in POOL.items()}
REFUSED = "InsufficientInstanceCapacity: no capacity in us-east-1a"
UNDONE = "the start was accepted, then the machine went back to stopped"


def ec2(t: float, rep: str, to: str, frm: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "ec2_state", "instance": INSTANCE[rep], "replica": rep,
            "to": to, "from": frm}


def decide(t: float, action: str, rep: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "decision", "action": action, "replica": rep,
            "instance": INSTANCE[rep]}


def serve(t: float, rep: str, after: float, names: list[int]) -> list[dict[str, Any]]:
    return [{"t": T0 + t, "event": "endpoints", "names": [f"vllm-{k}" for k in names]},
            {"t": T0 + t, "event": "added", "replica": rep, "instance": INSTANCE[rep],
             "after_s": after}]


def stop(t: float, rep: str, why: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "stop", "replica": rep, "instance": INSTANCE[rep], "why": why}


def removed(t: float, rep: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "removed", "replica": rep, "instance": INSTANCE[rep]}


def no_capacity(t: float, rep: str, message: str) -> dict[str, Any]:
    return {"t": T0 + t, "event": "boot", "replica": rep, "instance": INSTANCE[rep],
            "step": "no_capacity", "message": message}


def head(rule: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"t": T0 - 300, "event": "config", "fixed": ["vllm-0"], "pool": POOL, "rule": rule,
             "fleet": {"tick_s": 15.0, "max_replicas": 4, "startup_s": 255.0}},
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
    while still starting."""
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
           decide(700, "remove", "vllm-3"),
           {"t": T0 + 700, "event": "endpoints", "names": ["vllm-0", "vllm-1", "vllm-2"]},
           stop(760, "vllm-3", "scale in"), ec2(761, "vllm-3", "stopping", "running"),
           ec2(800, "vllm-3", "stopped", "stopping"), removed(800, "vllm-3"),
           decide(800.5, "start", "vllm-3"),
           ec2(805, "vllm-3", "pending", "stopped"), ec2(815, "vllm-3", "running", "pending"),
           decide(820, "remove", "vllm-3"), stop(820.2, "vllm-3", "scale in while starting"),
           ec2(821, "vllm-3", "stopping", "running"), ec2(850, "vllm-3", "stopped", "stopping"),
           removed(850, "vllm-3"),
           decide(900, "remove", "vllm-2"),
           {"t": T0 + 900, "event": "endpoints", "names": ["vllm-0", "vllm-1"]},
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


def write_run(folder: Path, name: str, events: list[dict[str, Any]], recorded: float) -> None:
    events = sorted(events, key=lambda e: float(e["t"]))
    events.append({"t": events[-1]["t"], "event": "summary", "gpu_hours_window": recorded})
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (folder / f"{name}.done").write_text("")
    with (folder / f"scale_{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rid", "app", "scheduled", "status", "ttft_s", "total_s", "prompt_tokens",
                    "cached_tokens"])
        for i, (at, status, t) in enumerate(REQUESTS):
            w.writerow([i, 0, at, status, t, 1.0, 3000, 0])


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
