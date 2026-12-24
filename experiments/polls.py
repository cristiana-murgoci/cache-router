"""The queue samples that the poll scripts saved, with the waiting count corrected on read.

experiments/llmd/routing_run.sh writes queue_<run>.tsv (time, replica, waiting,
running) and experiments/llmd/autoscale_demo.sh writes timeline_<run>.tsv (t,
waiting_r0, running_r0, event) and events_<run>.json (with the limit of its
scale-out rule).

An earlier version of both scripts added up every metric whose name starts with
vllm:num_requests_waiting. vLLM 0.34 has two: the total, and
vllm:num_requests_waiting_by_reason, whose two series (capacity, deferred) add up to
that total. So every waiting count those scripts saved is exactly twice the real one,
and the scale-out rule compared its limit with twice the real queue. The running
count has no second metric and was always right.

The files of those runs stay as they were recorded. The scripts now match the name
exactly and say so in what they write: EXACT_LINE as the first line of a queue or
timeline file, and "waiting": "exact" in an events file. The two functions here are
the only place that tells the two kinds apart, so every analysis shows real counts
whichever script recorded them.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

EXACT_LINE = "# waiting: exact"  # first line of a queue or timeline file with exact counts
COLUMNS = 4  # both kinds of file have four tab-separated columns
# For the summaries; a sentence without its full stop, so that an analysis can add to it.
NOTE = ("Waiting counts that an earlier version of the poll script recorded doubled are "
        "shown corrected")


class Polls(NamedTuple):
    rows: list[tuple[list[str], float]]  # per sample: its fields as written, requests waiting
    doubled: bool  # the file held doubled counts, and they were halved here


def read_polls(path: Path, waiting: int) -> Polls:
    """The samples of a queue or timeline file, with the number of waiting requests
    (column `waiting`, counted from 0) as it really was.

    A file that starts with EXACT_LINE is taken as it is. A file without it is from the
    earlier scripts, so its counts are halved. An odd count in such a file cannot be
    twice anything: the file is not what it is taken for, and that is an error
    (ValueError) rather than something to halve quietly. So is a first line that is a
    comment other than EXACT_LINE.

    Left out: rows that are not complete (a poller stopped in the middle of a line) and
    the row that names the columns of a timeline.
    """
    lines = path.read_text().splitlines()
    exact = bool(lines) and lines[0] == EXACT_LINE
    if lines and lines[0].startswith("#") and not exact:
        raise ValueError(f"{path}: the first line is {lines[0]!r}, not {EXACT_LINE!r}; "
                         "cannot tell whether its waiting counts are exact or doubled")
    rows: list[tuple[list[str], float]] = []
    for n, line in enumerate(lines[1:] if exact else lines):
        fields = line.split("\t")
        if len(fields) != COLUMNS:
            continue
        try:
            count = float(fields[waiting])
        except ValueError:
            if n == 0:  # the names of a timeline's columns
                continue
            raise ValueError(f"{path}: {fields[waiting]!r} is not a waiting count") from None
        if not exact:
            if count % 2:
                raise ValueError(f"{path}: a waiting count of {count:g} in a file without the "
                                 f"line {EXACT_LINE!r}. Such files hold doubled counts, which "
                                 "are all even, so this file is something else; nothing was "
                                 "halved")
            count /= 2
        rows.append((fields, count))
    return Polls(rows, bool(rows) and not exact)


def waiting_limit(events: Mapping[str, Any]) -> float | None:
    """The limit of a run's scale-out rule in real waiting requests, from its events file
    (the rule fires above the limit at two polls in a row), or None if the file names none.

    With "waiting": "exact" the saved limit (rule QHI) is the real one. Without it the
    script compared QHI with twice the real queue, so the real limit is half: the
    published runs say QHI 4 and fired when more than 2 requests waited. With SIGNAL
    inflight that script added the running requests to the doubled count, which no
    single limit describes: an error.
    """
    rule = events.get("rule") or {}
    if rule.get("QHI") is None:
        return None
    limit = float(rule["QHI"])
    if events.get("waiting") == "exact":
        return limit
    if rule.get("SIGNAL", "waiting") != "waiting":
        raise ValueError(f"run {events.get('tag')}: SIGNAL {rule['SIGNAL']} with doubled "
                         "waiting counts has no limit in real requests")
    return limit / 2
