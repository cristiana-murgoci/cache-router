"""Tests for experiments/traces.py on small made-up files in the Azure trace's format."""
from __future__ import annotations

import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from experiments import traces
from experiments.loadgen import LoadSpec, build


def write_trace(path: Path, start: datetime, per_minute: list[int], seed: int = 0) -> None:
    rng = random.Random(seed)
    rows = ["TIMESTAMP,ContextTokens,GeneratedTokens"]
    for m, n in enumerate(per_minute):
        for _ in range(n):
            t = start + timedelta(minutes=m, seconds=rng.random() * 60)
            rows.append(f"{t.strftime('%Y-%m-%d %H:%M:%S.%f')}+00:00,{rng.randint(10, 4000)},{rng.randint(1, 200)}")
    path.write_text("\n".join(rows) + "\n")


def test_parse_ts_fractions_and_zone() -> None:
    assert traces.parse_ts("2024-05-10 00:00:00.009930+00:00") == datetime(2024, 5, 10, 0, 0, 0, 9930)
    assert traces.parse_ts("2023-11-16 18:15:46.6805900") == datetime(2023, 11, 16, 18, 15, 46, 680590)
    assert traces.parse_ts("2024-05-10 01:02:03") == datetime(2024, 5, 10, 1, 2, 3)


def test_choose_window_prefers_weekday_swing(tmp_path: Path) -> None:
    # Saturday 11 May 2024 has the biggest swing, but windows must be on a weekday;
    # on Monday 13 May the swing is in the hour starting 14:00.
    sat = datetime(2024, 5, 11, 0, 0)
    per_minute = []
    for day in range(3):  # Sat, Sun, Mon
        for minute in range(24 * 60):
            h = minute // 60
            if day == 0 and h == 10:
                per_minute.append(1 if minute % 60 < 30 else 200)
            elif day == 2 and h == 14:
                per_minute.append(10 if minute % 60 < 30 else 60)
            else:
                per_minute.append(20)
    path = tmp_path / "trace.csv"
    write_trace(path, sat, per_minute)
    counts = traces.minute_counts(traces.timestamps(path))
    assert traces.choose_window(counts, hours=1) == datetime(2024, 5, 13, 14, 0)


def test_window_offsets_and_thinning(tmp_path: Path) -> None:
    start = datetime(2024, 5, 13, 9, 0)  # a Monday
    per_minute = [100] * 30 + [400] * 30 + [100] * 60  # two hours; busiest 5 min: 400/min
    path = tmp_path / "trace.csv"
    write_trace(path, start - timedelta(minutes=10), [5] * 10 + per_minute + [5] * 10)
    kept, meta = traces.azure(path, hours=2, peak=2.0, seed=3, start=start)
    assert meta["requests_in_window"] == sum(per_minute)
    assert meta["raw_peak_rps_5min"] == pytest.approx(400 / 60, abs=1e-3)
    assert meta["keep_probability"] == pytest.approx(2.0 / 6.667, rel=1e-3)
    assert kept == sorted(kept) and 0 <= kept[0] and kept[-1] < 2 * 3600
    # the shape is kept: the busy half hour stays about four times busier
    per_min = Counter(int(t // 60) for t in kept)
    busy = sum(per_min[m] for m in range(30, 60)) / 30
    quiet = sum(per_min[m] for m in range(60, 120)) / 60
    assert 3.0 < busy / quiet < 5.3
    assert float(meta["kept_peak_rps_5min"]) == pytest.approx(2.0, rel=0.2)  # type: ignore[arg-type]


def test_cli_writes_arrivals_for_loadgen(tmp_path: Path) -> None:
    start = datetime(2024, 5, 14, 12, 0)  # a Tuesday
    path = tmp_path / "trace.csv"
    write_trace(path, start, [30] * 60 + [90] * 60 + [30] * 60)
    out, meta = tmp_path / "arrivals.txt", tmp_path / "meta.json"
    traces.main(["azure", str(path), "--hours", "3", "--peak", "1", "--seed", "1",
                 "--start", "2024-05-14 12:00", "--out", str(out), "--meta", str(meta)])
    arrivals = tuple(float(x) for x in out.read_text().split())
    assert arrivals and meta.exists()
    requests = build(LoadSpec(prompt_words=20, arrivals=arrivals))
    assert [t for t, _, _ in requests] == list(arrivals)
