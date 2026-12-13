"""What the engine probe measured: the length of every engine step.

    python3 -m experiments.analyze_probe [results/engine_probe/probe_replica1.json]

experiments/llmd/engine_probe.py keeps one small request decoding in the
background while it sends its test requests. vLLM gives a decoding request
one token per engine step, so the gaps between the background request's
tokens are the lengths of the steps. A step that also carries a chunk of
another request's prompt is longer, by the chunk's tokens times the cost of
one prompt token. This script reads those gaps and writes

    results/engine_probe/summary.md

with (1) the cost of a step: its fixed part, the part per decoding sequence
and the part per prompt token; (2) for each test request, the steps that ran
while it was being prefilled, with the number of prompt tokens each one
carried, estimated from its length.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "results" / "engine_probe" / "probe_replica1.json"


def gaps(stamps: Sequence[float]) -> list[tuple[float, float]]:
    """(end time, length) of every step seen through the background request's tokens."""
    return [(b, b - a) for a, b in zip(stamps, stamps[1:])]


def window(steps: Sequence[tuple[float, float]], start: float, end: float) -> list[float]:
    """Lengths of the steps that ended between a request's arrival and just after its
    first token (the step that produced it ends a moment before the client sees it)."""
    return [length for t, length in steps if start < t <= end + 0.004]


def fit_line(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    """Least-squares slope and intercept."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return slope, my - slope * mx


def analyse(doc: dict[str, Any]) -> str:
    traced = doc.get("traced") or []
    if not traced:
        return "The probe file has no traced experiments.\n"
    out = ["# Engine probe: how long each engine step takes", "",
           "Produced by `python3 -m experiments.analyze_probe` from the output of "
           "`experiments/llmd/engine_probe.py`, run on one idle replica (vLLM 0.34, Qwen3.5-9B, "
           "one L40S). One small request decodes in the background the whole time; the gap "
           "between two of its tokens is the length of one engine step.", ""]

    # 1. A step with nothing else in it, by number of decoding sequences.
    base: dict[int, float] = {}
    for t in traced:
        lengths = [g for _, g in gaps(t["background_token_t"])]
        if lengths:
            base.setdefault(t["background"], statistics.median(lengths))
    out += ["## A step that only decodes", "",
            "| sequences decoding | median step (ms) |", "|---|---|",
            *[f"| {n} | {base[n] * 1000:.1f} |" for n in sorted(base)], ""]
    per_seq, fixed = fit_line(list(base), [base[n] for n in base]) if len(base) > 1 else (0.0, 0.0)
    if len(base) > 1:
        out += [f"A line through these: {fixed * 1000:.1f} ms per step plus "
                f"{per_seq * 1000:.2f} ms per decoding sequence.", ""]

    # 2. The extra time a prefill adds, against the prompt tokens it had to compute.
    points: list[tuple[int, float]] = []
    for t in traced:
        if t["background"] != 1:
            continue
        steps = gaps(t["background_token_t"])
        for job in t["jobs"]:
            if len(job) != 1 or not job[0].get("token_t"):
                continue
            r = job[0]
            lengths = window(steps, r["sent_t"], r["token_t"][0])
            extra = sum(max(0.0, g - base[1]) for g in lengths)
            points.append((r["prompt_tokens"] - r["cached_tokens"], extra))
    per_token = 0.0
    if len(points) > 1:
        per_token, offset = fit_line([float(x) for x, _ in points], [y for _, y in points])
        out += ["## What a prompt token costs", "",
                "For every single request sent while one sequence decoded: the time its prefill "
                "added to the steps it ran in, against the prompt tokens it had to compute.", "",
                f"A line through these {len(points)} requests: {per_token * 1e6:.1f} microseconds "
                f"per prompt token ({1 / per_token:,.0f} tokens per second), plus "
                f"{offset * 1000:.1f} ms per request.", ""]

    # 3. The steps of each test request.
    out += ["## The steps each request ran in", "",
            "Step lengths in ms, in order, from the moment the request was sent to its first "
            "token. In brackets: the prompt tokens that step carried, estimated from its length "
            "(only for steps clearly longer than a decode step).", "",
            "| experiment | decoding in background | request | prompt tokens | cached | "
            "TTFT (ms) | steps |", "|---|---|---|---|---|---|---|"]
    for t in traced:
        steps = gaps(t["background_token_t"])
        b = base.get(t["background"], 0.0)
        for j, job in enumerate(t["jobs"]):
            for i, r in enumerate(job):
                if not r.get("token_t"):
                    continue
                lengths = window(steps, r["sent_t"], r["token_t"][0])
                shown = []
                for g in lengths:
                    tokens = (g - b) / per_token if per_token > 0 else 0.0
                    shown.append(f"{g * 1000:.0f} [{tokens:,.0f}]" if g > 1.5 * b and tokens > 50
                                 else f"{g * 1000:.0f}")
                name = f"{j + 1}" if len(job) == 1 else f"{j + 1}.{i + 1} of {len(job)} together"
                out.append(f"| {t['what']} | {t['background']} | {name} | {r['prompt_tokens']:,} | "
                           f"{r['cached_tokens']:,} | {r['ttft_s'] * 1000:.0f} | "
                           f"{', '.join(shown)} |")
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    path = Path(args[0]) if args else DEFAULT
    text = analyse(json.loads(path.read_text()))
    (path.parent / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
