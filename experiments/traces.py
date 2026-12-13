"""Real arrival times from a production trace, for the real autoscaling runs.

Azure LLM inference trace 2024 (Stojkovic et al., "DynamoLLM", HPCA 2025),
licensed CC-BY: https://github.com/Azure/AzurePublicDataset, file
AzureLLMInferenceTrace_code_1week.csv (release "dataset-llm-2024", 692 MB).
Columns: TIMESTAMP (invocation time, UTC), ContextTokens, GeneratedTokens.

The trace's request rate is far above what two GPUs serve, so the runs keep
its real arrival times but only a random share of its requests ("thinning"):
every request in the window is kept with the same probability, chosen so that
the busiest 5 minutes of the window arrive at --peak requests/s. Thinning keeps
the shape of the load over time (the daily curve, bursts, quiet spells) and
scales its height. Time is not compressed. The request contents come from
experiments/loadgen.py as in every other run; the trace has no prompt text.

    # choose the window and write the arrival times (offsets in seconds)
    python3 -m experiments.traces azure AzureLLMInferenceTrace_code_1week.csv \
        --hours 3 --peak 6 --seed 1 --out arrivals.txt --meta arrivals.json
    # then: loadgen.py ... --arrivals arrivals.txt

The window, unless --start is given: among windows of --hours that start on
the hour on a weekday, the one whose 5-minute request rate varies the most
(largest ratio of its busiest to its quietest 5 minutes), ignoring windows
with a 5-minute rate below 10% of the week's mean (gaps in the data).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta
from pathlib import Path

MINUTE_FMT = "%Y-%m-%d %H:%M"


def parse_ts(text: str) -> datetime:
    """'2024-05-10 00:00:00.009930+00:00' (any number of fractional digits, zone ignored)."""
    base = datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
    frac = ""
    if len(text) > 19 and text[19] == ".":
        for ch in text[20:]:
            if not ch.isdigit():
                break
            frac += ch
    return base + timedelta(microseconds=int((frac + "000000")[:6])) if frac else base


def timestamps(path: Path) -> Iterator[str]:
    """The TIMESTAMP field of every row, as text."""
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        col = header.index("TIMESTAMP")
        for row in reader:
            if len(row) > col:
                yield row[col]


def minute_counts(stamps: Iterator[str]) -> Counter[str]:
    """Requests per minute, keyed 'YYYY-MM-DD HH:MM'."""
    return Counter(s[:16] for s in stamps)


def smoothed(per_minute: Sequence[int], width: int = 5) -> list[float]:
    """Mean requests per minute over each run of `width` minutes."""
    return [sum(per_minute[i:i + width]) / width for i in range(len(per_minute) - width + 1)]


def choose_window(counts: Counter[str], hours: float, floor_frac: float = 0.1) -> datetime:
    """Start of the weekday, on-the-hour window whose 5-minute rate varies the most."""
    keys = sorted(counts)
    first = datetime.strptime(keys[0], MINUTE_FMT)
    last = datetime.strptime(keys[-1], MINUTE_FMT)
    n = int((last - first).total_seconds() // 60) + 1
    series = [counts.get((first + timedelta(minutes=i)).strftime(MINUTE_FMT), 0) for i in range(n)]
    floor = floor_frac * sum(series) / n
    span = int(hours * 60)
    best: tuple[float, datetime] | None = None
    start = first.replace(minute=0) + (timedelta(hours=1) if first.minute else timedelta(0))
    while start + timedelta(minutes=span) <= last + timedelta(minutes=1):
        if start.weekday() < 5:
            i = int((start - first).total_seconds() // 60)
            s = smoothed(series[i:i + span])
            if s and min(s) >= floor and min(s) > 0:
                score = max(s) / min(s)
                if best is None or score > best[0]:
                    best = (score, start)
        start += timedelta(hours=1)
    if best is None:
        raise ValueError("no window without gaps")
    return best[1]


def window_offsets(stamps: Iterator[str], start: datetime, hours: float) -> list[float]:
    """Seconds after `start` of every request in [start, start + hours)."""
    lo = start.strftime("%Y-%m-%d %H:%M:%S")
    end = start + timedelta(hours=hours)
    hi = end.strftime("%Y-%m-%d %H:%M:%S")
    out = []
    for s in stamps:
        if lo <= s[:19] < hi:
            out.append((parse_ts(s) - start).total_seconds())
    return sorted(out)


def peak_rate(offsets: Sequence[float], duration_s: float, width_s: float = 300.0) -> float:
    """Highest mean arrival rate (requests/s) over `width_s` seconds, in steps of 60 s."""
    per_min = Counter(int(t // 60) for t in offsets)
    minutes = [per_min.get(i, 0) for i in range(int(duration_s // 60))]
    w = int(width_s // 60)
    return max(smoothed(minutes, w), default=0.0) / 60.0


def thin(offsets: Sequence[float], keep: float, seed: int) -> list[float]:
    """Keep each arrival with probability `keep`."""
    rng = random.Random(seed)
    return [t for t in offsets if rng.random() < keep]


def azure(path: Path, hours: float, peak: float, seed: int,
          start: datetime | None = None) -> tuple[list[float], dict[str, object]]:
    """Thinned real arrival times for one window, and a description of what was done."""
    if start is None:
        start = choose_window(minute_counts(timestamps(path)), hours)
    raw = window_offsets(timestamps(path), start, hours)
    duration = hours * 3600.0
    raw_peak = peak_rate(raw, duration)
    keep = min(1.0, peak / raw_peak) if raw_peak > 0 else 1.0
    kept = thin(raw, keep, seed)
    per_min = Counter(int(t // 60) for t in kept)
    meta: dict[str, object] = {
        "trace": path.name, "window_start_utc": start.strftime("%Y-%m-%d %H:%M"), "hours": hours,
        "requests_in_window": len(raw), "raw_peak_rps_5min": round(raw_peak, 3),
        "target_peak_rps_5min": peak, "keep_probability": keep, "seed": seed,
        "requests_kept": len(kept), "kept_peak_rps_5min": round(peak_rate(kept, duration), 3),
        "kept_mean_rps": round(len(kept) / duration, 3),
        "kept_per_minute": [per_min.get(i, 0) for i in range(int(duration // 60))],
    }
    return kept, meta


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("azure", help="arrival times from the Azure LLM inference trace 2024")
    a.add_argument("csv", type=Path)
    a.add_argument("--hours", type=float, default=3.0)
    a.add_argument("--peak", type=float, required=True, help="requests/s in the busiest 5 minutes")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--start", help="window start, 'YYYY-MM-DD HH:MM' UTC (default: chosen)")
    a.add_argument("--out", type=Path, required=True, help="arrival offsets, one per line")
    a.add_argument("--meta", type=Path, help="what was done, as JSON")
    args = p.parse_args(argv)
    start = datetime.strptime(args.start, MINUTE_FMT) if args.start else None
    kept, meta = azure(args.csv, args.hours, args.peak, args.seed, start)
    args.out.write_text("".join(f"{t:.3f}\n" for t in kept))
    if args.meta:
        args.meta.write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "kept_per_minute"}))


if __name__ == "__main__":
    main()
