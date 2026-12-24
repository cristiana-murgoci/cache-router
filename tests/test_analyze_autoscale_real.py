"""analyze_autoscale_real: GPU-hours over the same window, scale-outs and late requests."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from experiments import analyze_autoscale_real as a
from experiments.loadgen import percentile

T0 = 1000.0  # control_start, wall clock


def write_run(folder: Path, name: str, *, scale_out: bool, refusals: int = 0,
              ttft: list[tuple[float, str, str]], recorded: float = 0.0) -> None:
    """A controller log and a request CSV, shaped like the real ones. The window
    is 300 s; replica 1 (when started) runs from T0+40 to past the shutdown."""
    ev: list[dict[str, Any]] = [
        {"t": T0 - 2, "event": "config", "fixed": ["vllm-0"],
         "rule": {"name": "threshold", "queue_hi": 5.0, "stable_in_s": 300.0},
         "fleet": {"tick_s": 15.0, "startup_s": 255.0}},
        {"t": T0 - 1, "event": "ec2_state", "instance": "i-1", "to": "stopped", "from": "unknown"},
        {"t": T0 - 0.5, "event": "endpoints", "names": ["vllm-0"]},
        {"t": T0, "event": "control_start", "replicas": ["vllm-0"]},
        {"t": T0 + 15, "event": "tick", "view": {}, "action": "none"},
    ]
    if scale_out:
        ev += [{"t": T0 + 30, "event": "decision", "action": "start", "replica": "vllm-1"},
               {"t": T0 + 30.1, "event": "tick", "action": "start vllm-1",
                "view": {"arrival_rate": 5.0, "waiting_per_active": 6.0}}]
        ev += [{"t": T0 + 31 + k, "event": "boot", "replica": "vllm-1", "step": "no_capacity"}
               for k in range(refusals)]
        ev += [{"t": T0 + 40, "event": "ec2_state", "instance": "i-1", "to": "running",
                "from": "stopped"},
               {"t": T0 + 130, "event": "endpoints", "names": ["vllm-0", "vllm-1"]},
               {"t": T0 + 130, "event": "added", "replica": "vllm-1", "after_s": 100.0}]
    else:
        ev.append({"t": T0 + 30, "event": "tick", "view": {}, "action": "none"})
    ev += [{"t": T0 + 300, "event": "shutdown"},
           {"t": T0 + 303, "event": "ec2_state", "instance": "i-1", "to": "stopping",
            "from": "running"} if scale_out else {"t": T0 + 300.1, "event": "stop_all"},
           {"t": T0 + 600 if scale_out else T0 + 300.2, "event": "end"},
           {"t": T0 + 600, "event": "summary", "gpu_hours_window": recorded}]
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
    (folder / f"{name}.done").write_text("")
    with (folder / f"scale_{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rid", "app", "scheduled", "status", "ttft_s", "total_s", "prompt_tokens",
                    "cached_tokens"])
        for i, (at, status, t) in enumerate(ttft):
            w.writerow([i, 0, at, status, t, 1.0, 3000, 0])


# Arrival second, status, TTFT: two late while replica 1 starts (30 to 130 s),
# one 503 after it serves.
REQUESTS = [(10.0, "200", "0.5"), (40.0, "200", "2.0"), (80.0, "200", "1.5"),
            (140.0, "200", "0.4"), (150.0, "503", ""), (200.0, "200", "0.3")]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "arrivals.json").write_text(json.dumps(
        {"trace": "t.csv", "window_start_utc": "2024-05-14 13:00", "hours": 1.0,
         "requests_in_window": 60, "keep_probability": 0.1, "seed": 1, "requests_kept": 6,
         "raw_peak_rps_5min": 1.0, "target_peak_rps_5min": 0.1, "kept_peak_rps_5min": 0.1,
         "kept_mean_rps": 0.02}))
    write_run(tmp_path, "threshold_stock_1", scale_out=True, refusals=1, ttft=REQUESTS,
              recorded=0.3)
    write_run(tmp_path, "threshold_stock_2", scale_out=True, ttft=REQUESTS[:4])
    write_run(tmp_path, "threshold_best_1", scale_out=True, ttft=REQUESTS[:4])
    write_run(tmp_path, "static1_stock_1", scale_out=False, ttft=REQUESTS[:2])
    broken = tmp_path / "broken_something"
    broken.mkdir()
    write_run(broken, "threshold_best_2", scale_out=False, ttft=REQUESTS[:1])
    (tmp_path / "boot_threshold_stock_1").mkdir()
    return tmp_path


def test_gpu_hours_end_at_shutdown_and_count_replica_one_inside_the_window(folder: Path) -> None:
    run = a.load_run(folder, "threshold_stock_1")
    assert run.window_s == 300.0 and run.fixed == 1
    assert run.pool_window_s == 260.0  # running from 40 s, clipped at the shutdown (300 s)
    assert run.pool_total_s == 263.0  # EC2 saw it stopping at 303 s
    assert run.gpu_h == pytest.approx((300 + 260) / 3600)
    assert run.recorded_gpu_h == 0.3  # the controller's own record, kept apart


def test_scale_out_pairs_the_decision_with_added_and_counts_refusals(folder: Path) -> None:
    run = a.load_run(folder, "threshold_stock_1")
    assert run.initial == [] and run.ins == 0
    (out,) = run.outs
    assert (out.decided_s, out.serving_s, out.to_serving_s, out.refusals) == (30.0, 130.0,
                                                                              100.0, 1)
    assert run.views == [{"arrival_rate": 5.0, "waiting_per_active": 6.0}]
    assert run.poll_s == 15.0 and run.ticks == [pytest.approx(15.1)]


def test_late_requests_are_counted_over_all_requests_and_by_phase(folder: Path) -> None:
    run = a.load_run(folder, "threshold_stock_1")
    q = run.req
    assert (q.n, q.over, q.within, q.rejected, q.errors) == (6, 2, 3, 1, 0)
    assert percentile(q.answered, 50) == 0.5 and percentile(q.answered, 99) == 2.0
    assert a.late_by_phase(run) == (0, 2, 1)
    static = a.load_run(folder, "static1_stock_1")
    assert static.outs == [] and a.late_by_phase(static) is None
    assert static.pool_total_s == 0.0 and static.gpu_h == pytest.approx(300 / 3600)


def test_only_top_level_runs_are_read_and_other_folders_are_listed(folder: Path) -> None:
    runs = a.load_runs(folder)
    assert [r.name for r in runs] == ["static1_stock_1", "threshold_stock_1",
                                      "threshold_stock_2", "threshold_best_1"]
    assert a.other_attempts(folder) == [("broken_something", "not one of the runs; not read")]


def test_summary_shows_the_mean_and_each_repeat(folder: Path, tmp_path: Path) -> None:
    drawn: list[list[str]] = []

    def draw(shown: Any, path: Path) -> Path:
        drawn.append([r.name for r in shown])
        return path

    a.main([str(folder)], draw=draw, out=tmp_path / "fig.pdf")
    assert drawn == [["threshold_stock_1", "threshold_best_1"]]
    text = (folder / "summary.md").read_text()
    # Threshold stock: 2 late of 6, and 2 late of 4 -> 41.67% on average.
    assert "| Threshold | stock | 1, 2 |" in text and "41.67 (33.33, 50.00)" in text
    assert "`broken_something/`: not one of the runs; not read." in text
    assert "Threshold & stock & 0.16 & 50.0\\% & 2.00 & 1 \\\\" in text
    assert "undid it 1 time(s)" in text


def test_the_figure_is_drawn(folder: Path, tmp_path: Path) -> None:
    runs = a.pick(a.load_runs(folder))
    path = a.figure(runs, tmp_path / "out" / "autoscale_real.pdf")
    assert path.stat().st_size > 1000


# sha1 of results/autoscale_1h/summary.md as published in the course report
PUBLISHED_1H = "4226aab9ca8a5adc2d7fc0bdeae25f47268bf3fb"


def test_the_stored_one_hour_summary_is_rebuilt_unchanged() -> None:
    """The real 1-hour runs are published: nothing may change a byte of their summary.
    Compared with the published text's checksum, not with the file in the checkout, which
    every run of the analysis writes again."""
    if not (a.RUNS / "summary.md").exists():
        pytest.skip("results/autoscale_1h is not in this checkout")
    runs = a.load_runs(a.RUNS)
    assert {r.variant for r in runs} == {""} and not a.is_fleet(runs)
    built = a.summary_md(a.RUNS, runs, a.pick(runs), a.FIGURE)
    assert hashlib.sha1(built.encode()).hexdigest() == PUBLISHED_1H
