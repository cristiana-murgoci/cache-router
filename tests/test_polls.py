"""polls: waiting counts that the earlier poll scripts saved doubled are halved on read,
and the poll scripts now count only the metric itself."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from experiments.polls import EXACT_LINE, read_polls, waiting_limit

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "experiments" / "llmd"
TIMELINE = "t\twaiting_r0\trunning_r0\tevent\n"

# A /metrics page as vLLM 0.34 serves it: 7 requests wait (5 + 2 by reason), 3 run. The
# last line is made up, to show that the running count is matched by its whole name too.
PAGE = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen3.5-9B"} 3.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen3.5-9B"} 7.0
# TYPE vllm:num_requests_waiting_by_reason gauge
vllm:num_requests_waiting_by_reason{engine="0",model_name="Qwen/Qwen3.5-9B",reason="capacity"} 5.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="Qwen/Qwen3.5-9B",reason="deferred"} 2.0
vllm:num_requests_running_by_reason{engine="0",model_name="Qwen/Qwen3.5-9B",reason="x"} 3.0
"""


def test_a_file_without_the_marker_has_its_waiting_counts_halved(tmp_path: Path) -> None:
    path = tmp_path / "timeline_stock_1.tsv"
    path.write_text(TIMELINE + "0.0\t0\t1\t\n2.0\t6\t3\tscale-out\n4.0\t18\t5\t\n")
    before = path.read_bytes()
    polls = read_polls(path, waiting=1)
    assert polls.doubled
    assert [count for _, count in polls.rows] == [0.0, 3.0, 9.0]
    # the fields come back as they were written: only the count is corrected
    assert polls.rows[1][0] == ["2.0", "6", "3", "scale-out"]
    assert path.read_bytes() == before  # the file itself is never touched


def test_a_file_with_the_marker_is_read_as_it_is(tmp_path: Path) -> None:
    path = tmp_path / "timeline_stock_1.tsv"
    path.write_text(f"{EXACT_LINE}\n{TIMELINE}0.0\t0\t1\t\n2.0\t3\t3\tscale-out\n4.0\t9\t5\t\n")
    polls = read_polls(path, waiting=1)
    assert not polls.doubled
    assert [count for _, count in polls.rows] == [0.0, 3.0, 9.0]  # odd counts are fine here


def test_an_odd_count_in_a_file_without_the_marker_is_an_error_and_nothing_is_halved(
        tmp_path: Path) -> None:
    path = tmp_path / "queue_llmd_r5_s1_n1.tsv"
    path.write_text("100.5\treplica\t4\t2\n101.5\treplica\t7\t2\n")
    with pytest.raises(ValueError, match="waiting count of 7 .*nothing was halved"):
        read_polls(path, waiting=2)


def test_a_first_comment_line_that_is_not_the_marker_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "queue_llmd_r5_s1_n1.tsv"
    path.write_text("# waiting: doubled\n100.5\treplica\t4\t2\n")
    with pytest.raises(ValueError, match="cannot tell"):
        read_polls(path, waiting=2)


def test_a_queue_file_has_no_header_and_a_row_cut_short_is_left_out(tmp_path: Path) -> None:
    path = tmp_path / "queue_llmd_r5_s1_n1.tsv"
    path.write_text("100.5\treplica\t4\t2\n101.5\treplica\t12\t3\n102.5\treplica\t1")
    polls = read_polls(path, waiting=2)
    assert [(fields[0], count) for fields, count in polls.rows] == [("100.5", 2.0), ("101.5", 6.0)]
    path.write_text(f"{EXACT_LINE}\n100.5\treplica\t5\t2\n")
    assert read_polls(path, waiting=2) == ([(["100.5", "replica", "5", "2"], 5.0)], False)


def test_a_count_that_is_not_a_number_is_an_error_after_the_header_row(tmp_path: Path) -> None:
    path = tmp_path / "timeline_stock_1.tsv"
    path.write_text(TIMELINE + "0.0\t0\t1\t\n2.0\tmany\t3\t\n")
    with pytest.raises(ValueError, match="'many' is not a waiting count"):
        read_polls(path, waiting=1)


def test_the_limit_of_a_run_is_given_in_real_waiting_requests() -> None:
    rule = {"RATE1": "1.5", "SIGNAL": "waiting", "QHI": "4"}
    # the published runs: QHI 4 on a count that was twice the queue
    assert waiting_limit({"tag": "stock_1", "rule": rule}) == 2.0
    # a run of the fixed script says that its limit is exact
    assert waiting_limit({"tag": "stock_1", "waiting": "exact", "rule": {**rule, "QHI": "2"}}) == 2.0
    assert waiting_limit({"tag": "stock_1"}) is None  # saved before the rule was
    with pytest.raises(ValueError, match="no limit in real requests"):
        waiting_limit({"tag": "stock_1", "rule": {**rule, "SIGNAL": "inflight"}})
    exact_inflight = {"waiting": "exact", "rule": {**rule, "SIGNAL": "inflight"}}
    assert waiting_limit(exact_inflight) == 4.0


def awk_programs() -> dict[str, str]:
    """The awk program that reads the queue in each poll script, as awk gets it."""
    found = {}
    for name in ("routing_run.sh", "autoscale_demo.sh"):
        text = (SCRIPTS / name).read_text()
        (program,) = re.findall(r"awk[^'\n]*'([^']*num_requests_waiting[^']*)'", text)
        found[name] = program.replace("\\$", "$")  # autoscale_demo.sh sends it through ssh
    return found


def test_both_poll_scripts_count_a_waiting_request_once(tmp_path: Path) -> None:
    awk = shutil.which("awk")
    if awk is None:
        pytest.skip("no awk on this machine")
    page = tmp_path / "metrics.txt"
    page.write_text(PAGE)
    programs = awk_programs()
    out = subprocess.run([awk, "-v", "ip=replica", "-v", "t=1.5", programs["routing_run.sh"],
                          str(page)], capture_output=True, text=True, check=True).stdout
    assert out == "1.5\treplica\t7\t3\n"
    out = subprocess.run([awk, programs["autoscale_demo.sh"], str(page)],
                         capture_output=True, text=True, check=True).stdout
    assert out == "7 3\n"


def test_both_poll_scripts_mark_what_they_write_as_exact() -> None:
    routing = (SCRIPTS / "routing_run.sh").read_text()
    assert f"echo '{EXACT_LINE}' > $OUT/queue_$tag.tsv" in routing
    assert ">> $OUT/queue_$tag.tsv" in routing  # the samples go after the marker
    demo = (SCRIPTS / "autoscale_demo.sh").read_text()
    assert f'printf "{EXACT_LINE}\\nt\\twaiting_r0' in demo
    assert '"waiting": "exact"' in demo
    # the same real queue as the published runs: they used 4 on the doubled count
    assert "QHI=${QHI:-2}" in demo


def test_every_stored_queue_and_timeline_file_reads_without_an_odd_count() -> None:
    files = sorted((ROOT / "results").glob("*/queue_*.tsv"))
    files += sorted((ROOT / "results").glob("*/timeline_*.tsv"))
    if not files:
        pytest.skip("no stored runs in this checkout")
    for path in files:
        polls = read_polls(path, waiting=2 if path.name.startswith("queue_") else 1)
        assert polls.rows, path


def longest_queues(summary: str) -> dict[str, int]:
    """Per run, the "longest queue" cell of a scale-out summary's table of runs."""
    found: dict[str, int] = {}
    column: int | None = None  # None: not in a table; -1: in a table without that column
    for line in summary.splitlines():
        if not line.startswith("|"):
            column = None
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if column is None:
            per_run = cells[0] == "run" and "longest queue" in cells
            column = cells.index("longest queue") if per_run else -1
        elif column >= 0 and cells[0].startswith("`"):
            found[cells[0].strip("`")] = int(cells[column])
    return found


def test_every_stored_scale_out_summary_shows_the_longest_queue_that_really_waited() -> None:
    """Whichever version of the analysis wrote a stored summary, old layout or new: the
    longest queue it shows for a run is the one that run's stored timeline gives when
    read through read_polls. A summary written before the counts were corrected, and
    then left as it was, shows twice that."""
    from experiments import analyze_demo

    folders = sorted({path.parent for path in (ROOT / "results").glob("*/timeline_*.tsv")})
    folders = [folder for folder in folders if (folder / "summary.md").exists()]
    if not folders:
        pytest.skip("no stored scale-out runs in this checkout")
    for folder in folders:
        real = {d.tag: d.max_waiting for d in analyze_demo.load(folder)}
        assert real and longest_queues((folder / "summary.md").read_text()) == real, folder


def test_the_routing_summary_shows_real_queue_lengths_and_says_when_it_corrected_them(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments import analyze_routing as r
    from experiments.validate_sim import RealRun, Row, measured

    monkeypatch.setattr(r, "RUNS", tmp_path)
    rows = tuple(Row(i, 0, float(i), 200, 0.5, 3004, 1000, 1.0) for i in range(1, 11))
    run = RealRun("llmd_r5_s1_n1", "llmd", 5.0, 1, 1, 64, rows)
    # as the earlier script saved it: 2 and then 7 requests waiting, written as 4 and 14
    (tmp_path / "queue_llmd_r5_s1_n1.tsv").write_text("100.5\treplica\t4\t2\n101.5\treplica\t14\t4\n")
    assert r.queue(run.tag) == (4.5, 3.0, 7, True)
    text = r.summary([run], {run.tag: measured(run)})
    assert "| 4.5 | 7 | 3.0 |" in text and "recorded doubled are shown corrected." in text
    # the same queue from the fixed script: the same numbers, and no note
    (tmp_path / "queue_llmd_r5_s1_n1.tsv").write_text(
        f"{EXACT_LINE}\n100.5\treplica\t2\t2\n101.5\treplica\t7\t4\n")
    assert r.queue(run.tag) == (4.5, 3.0, 7, False)
    text = r.summary([run], {run.tag: measured(run)})
    assert "| 4.5 | 7 | 3.0 |" in text and "doubled" not in text
