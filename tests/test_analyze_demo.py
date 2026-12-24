"""analyze_demo: the scale-out numbers per run and per condition, from small made-up runs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from experiments import analyze_demo as a
from experiments.polls import EXACT_LINE

LOG = """vllm_env: venv=/home/ubuntu/vllm-env
(APIServer pid=1) INFO 12-15 04:17:34 [startup.py:38] version 0.34.0
(EngineCore pid=2) INFO 12-15 04:17:40 [core.py:153] Initializing a V1 LLM engine (v0.34.0)
(EngineCore pid=2) INFO 12-15 04:17:50 [model_runner.py:441] Model loading took 17.57 GiB
(EngineCore pid=2) INFO 12-15 04:18:00 [gpu_worker.py:795] Available KV cache memory: 24 GiB
(EngineCore pid=2) INFO 12-15 04:18:10 [model_runner.py:1216] Graph capturing finished in 7 secs
(APIServer pid=1) INFO 12-15 04:18:12 [entry.py:139] Starting vLLM server
INFO:     Application startup complete.
"""
LOG_SPAN = 38.0  # 04:17:34 to 04:18:12


def write_run(folder: Path, tag: str, ttfts: list[tuple[float, float]], *, startup: float = 100.0,
              trigger: float = 10.0, boot: bool = True, log_name: str | None = None,
              waiting: tuple[int, ...] = (0, 3, 9), failed: int = 0,
              doubled: bool = False) -> None:
    """A run as autoscale_demo.sh saves it: `waiting` requests in the queue at each poll,
    and a rule that fires above 2. With doubled=True, as its earlier version saved it:
    every waiting request counted twice, the limit set on that count, and nothing in
    the files that says so."""
    twice = 2 if doubled else 1
    events = {"tag": tag, "trigger_s": trigger, "ready_s": trigger + startup,
              "added_s": trigger + startup + 0.1, "startup_s": startup, "served_r0": 1,
              "served_r1": 1, "boot": boot,
              "rule": {"RATE1": "1.5", "RATE2": "5", "SWITCH": "60", "NREQ": "9",
                       "QHI": str(2 * twice)}}
    if not doubled:
        events["waiting"] = "exact"
    (folder / f"events_{tag}.json").write_text(json.dumps(events))
    rows = ["rid,app,scheduled,status,ttft_s,total_s,prompt_tokens,cached_tokens"]
    rows += [f"{i},0,{t},200,{y},1.0,3004,0" for i, (t, y) in enumerate(ttfts)]
    rows += [f"{len(ttfts) + i},0,50.0,503,,0.0,0,0" for i in range(failed)]
    (folder / f"demo_{tag}.csv").write_text("\n".join(rows) + "\n")
    lines = [] if doubled else [EXACT_LINE]
    lines += ["t\twaiting_r0\trunning_r0\tevent"]
    lines += [f"{2 * i}\t{twice * w}\t1\t" for i, w in enumerate(waiting)]
    (folder / f"timeline_{tag}.tsv").write_text("\n".join(lines) + "\n")
    if boot:
        times = {"start_call": 1000.0, "running": 1010.0, "ssh": 1020.0, "vllm_started": 1021.5,
                 "ip": "10.0.0.1"}
        (folder / f"boot_{tag}.json").write_text(json.dumps(times))
    if log_name is not None:
        (folder / log_name.format(tag=tag)).write_text(LOG)


def test_boot_split_adds_up_to_the_decision_to_healthy_time(tmp_path: Path) -> None:
    write_run(tmp_path, "best_1", [(1.0, 0.5)], startup=100.0,
              log_name="vllm_demo_{tag}_1.log")
    (d,) = a.load(tmp_path)
    split = a.boot_split(d)
    assert split == (10.0, 10.0, 1.5, 78.5)
    assert sum(split) == d.startup
    # the log is found under its newer name; the machine's part is left out of the
    # stretch the log does not cover
    st = a.stages(d)
    assert st is not None
    assert st[0] == [78.5 - LOG_SPAN, 6.0, 10.0, 10.0, 10.0, 2.0]
    assert st[1] is False


def test_older_runs_without_a_boot_record_keep_the_old_layout(tmp_path: Path) -> None:
    write_run(tmp_path, "stock_1", [(1.0, 0.5)], startup=60.0, boot=False,
              log_name="vllm_r1_{tag}.log")
    (d,) = a.load(tmp_path)
    assert a.boot_split(d) is None and not d.booted
    st = a.stages(d)
    assert st is not None and st[0][0] == 60.0 - LOG_SPAN
    text = a.summary([d])
    assert "launch and imports" in text and "EC2 start" not in text
    assert "already running" in text


def test_the_older_log_name_wins_when_both_exist(tmp_path: Path) -> None:
    write_run(tmp_path, "stock_1", [(1.0, 0.5)], log_name="vllm_r1_{tag}.log")
    (tmp_path / "vllm_demo_stock_1_1.log").write_text("vllm_env: nothing stamped\n")
    (d,) = a.load(tmp_path)
    assert d.log == tmp_path / "vllm_r1_stock_1.log"


def test_slow_requests_split_at_the_moment_replica_1_joined(tmp_path: Path) -> None:
    # joined at 10 + 100 + 0.1 = 110.1 s
    points = [(5.0, 0.2), (50.0, 2.0), (100.0, 3.0), (110.0, 1.5), (111.0, 2.0), (200.0, 0.3)]
    write_run(tmp_path, "shipped_1", points, failed=1)
    (d,) = a.load(tmp_path)
    assert a.joined(d) == pytest.approx(110.1)
    assert a.slow_split(d) == ((3, 4), (1, 2))
    m = a.metrics(d)
    assert m["slow"] == pytest.approx(4 / 6)  # failed requests are not in the share
    assert (m["slow_before"], m["slow_after"]) == (0.75, 0.5)
    assert m["failed"] == 1.0 and m["max_waiting"] == 9.0


def test_a_run_recorded_doubled_shows_its_real_queue_and_its_real_limit(tmp_path: Path) -> None:
    write_run(tmp_path, "stock_1", [(1.0, 0.5)], doubled=True)
    assert "\t18\t" in (tmp_path / "timeline_stock_1.tsv").read_text()  # 9 waiting, saved as 18
    (d,) = a.load(tmp_path)
    assert d.doubled and d.max_waiting == 9 and dict(d.rule)["QHI"] == "2"
    text = a.summary([d])
    assert "when more than 2 requests wait at two polls in a row" in text
    assert ("recorded doubled are shown corrected, and so is the rule's limit, which that "
            "script applied to the doubled count.") in text


def test_runs_of_the_fixed_script_are_shown_as_saved_next_to_older_ones(tmp_path: Path) -> None:
    write_run(tmp_path, "stock_1", [(1.0, 0.5)])
    (new,) = a.load(tmp_path)
    assert not new.doubled and new.max_waiting == 9 and dict(new.rule)["QHI"] == "2"
    assert "doubled" not in a.summary([new])  # nothing was corrected, so nothing to say
    write_run(tmp_path, "stock_2", [(1.0, 0.5)], doubled=True)
    demos = a.load(tmp_path)
    assert [d.max_waiting for d in demos] == [9, 9] and demos[0].rule == demos[1].rule
    text = a.summary(demos)
    # one rule for both, so the load and the rule are still described in full
    assert "when more than 2 requests wait at two polls in a row" in text
    assert "recorded doubled are shown corrected" in text


def test_the_simulator_gets_the_rule_with_its_limit_in_real_requests(tmp_path: Path) -> None:
    from experiments import validate_fleet

    write_run(tmp_path, "stock_1", [(1.0, 0.5)], doubled=True)  # saved as QHI 4
    write_run(tmp_path, "stock_2", [(1.0, 0.5)])  # saved as QHI 2, and exact
    write_run(tmp_path, "stock_3", [(1.0, 0.5)], doubled=True)
    events = json.loads((tmp_path / "events_stock_3.json").read_text())
    del events["rule"]  # a run from before the rule was saved: the script's 4, doubled count
    (tmp_path / "events_stock_3.json").write_text(json.dumps(events))
    assert [r.qhi for r in validate_fleet.load(tmp_path)] == [2.0, 2.0, 2.0]


def test_mean_and_sample_sd_per_condition_and_the_median_run(tmp_path: Path) -> None:
    for run, n_slow, startup in ((1, 1, 100.0), (2, 2, 104.0), (3, 3, 102.0)):
        points = [(float(i), 2.0 if i < n_slow else 0.1) for i in range(4)]
        write_run(tmp_path, f"stock_{run}", points, startup=startup)
    write_run(tmp_path, "best_1", [(1.0, 0.1)])
    demos = a.load(tmp_path)
    assert [d.tag for d in demos] == ["stock_1", "stock_2", "stock_3", "best_1"]
    stats = a.by_condition(demos)
    assert stats["stock"]["startup"] == (102.0, 2.0)
    assert stats["stock"]["slow"][0] == pytest.approx(0.5)
    assert math.isnan(stats["best"]["startup"][1])  # one run has no sd
    rep = a.representative(demos, "stock")
    assert rep is not None and rep.tag == "stock_2"
    assert a.pm(stats["stock"]["slow"], 1, 100, "%") == "50.0 ± 25.0%"


def test_main_reads_the_folder_given_and_writes_its_summary(tmp_path: Path) -> None:
    write_run(tmp_path, "best_1", [(1.0, 0.5), (80.0, 1.5)], log_name="vllm_demo_{tag}_1.log")
    write_run(tmp_path, "stock_1", [(1.0, 0.5), (80.0, 2.5)], log_name="vllm_demo_{tag}_1.log")
    a.main(["--dir", str(tmp_path)])
    text = (tmp_path / "summary.md").read_text()
    assert a.NAMES["best"] in text
    assert "EC2 start request → running" in text and "Mean ± sd per condition" in text
    assert "1.5 requests/s for 60 s, then 5 requests/s" in text
    assert not list(tmp_path.glob("*.png"))  # no figure unless asked for
