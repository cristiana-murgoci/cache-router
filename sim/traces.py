"""Real request traces, converted to the simulator's `Request`.

Mooncake FAST'25 release (github.com/kvcache-ai/Mooncake, FAST25-release):
one JSON object per line with

    timestamp      arrival time in ms, relative to the start of the trace
    input_length   prompt tokens
    output_length  generated tokens
    hash_ids       remapped prefix-block hashes, one per 512 tokens of prompt

Two requests share a hash id exactly when they share the whole prompt up to
and including that block, which is the property the simulator's block chains
have, so the ids are used as the chain directly. Prompt text is not released.

The conversation and tool/agent traces are one hour sampled from a production
service that runs far larger machines than this project models, so a loader
option drops prompts longer than the modelled replica could hold.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from sim.workload import Request

MOONCAKE_BLOCK_TOKENS = 512


@dataclass(frozen=True)
class TraceStats:
    kept: int
    dropped_too_long: int
    span_s: float
    mean_prompt_tokens: float
    mean_output_tokens: float
    reusable_fraction: float  # prompt blocks already seen earlier in the trace


def parse_mooncake(lines: Iterable[str], *, max_prompt_tokens: int | None = None,
                   time_scale: float = 1.0, limit: int | None = None
                   ) -> tuple[list[Request], int]:
    """Requests in arrival order, and how many were dropped as too long.

    `time_scale` stretches (>1) or compresses (<1) the gaps between arrivals,
    which lowers or raises the request rate without touching the content.
    """
    if time_scale <= 0:
        raise ValueError("time_scale must be positive")
    out: list[Request] = []
    dropped = 0
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = int(row["input_length"])
        if max_prompt_tokens is not None and prompt > max_prompt_tokens:
            dropped += 1
            continue
        out.append(Request(
            rid=len(out),
            arrival=float(row["timestamp"]) / 1000.0 * time_scale,
            chain=tuple(int(h) for h in row["hash_ids"]),
            prompt_tokens=prompt,
            output_tokens=int(row["output_length"]),
            app=-1,  # the trace does not say which application a request is from
        ))
        if limit is not None and len(out) >= limit:
            break
    if any(a.arrival > b.arrival for a, b in zip(out, out[1:])):
        raise ValueError("trace is not sorted by arrival time")
    return out, dropped


def load_mooncake(path: Path, *, max_prompt_tokens: int | None = None,
                  time_scale: float = 1.0, limit: int | None = None
                  ) -> tuple[list[Request], int]:
    with path.open() as f:
        return parse_mooncake(f, max_prompt_tokens=max_prompt_tokens,
                              time_scale=time_scale, limit=limit)


def stats(trace: list[Request], dropped: int = 0) -> TraceStats:
    """Summary of a trace. `reusable_fraction` is the hit rate of one replica
    with an infinite cache, an upper bound for any router on this trace."""
    seen: set[int] = set()
    hit = total = 0
    for r in trace:
        for h in r.chain:
            if h not in seen:
                break
            hit += 1
        total += len(r.chain)
        seen.update(r.chain)
    n = max(len(trace), 1)
    return TraceStats(
        kept=len(trace),
        dropped_too_long=dropped,
        span_s=(trace[-1].arrival - trace[0].arrival) if trace else 0.0,
        mean_prompt_tokens=sum(r.prompt_tokens for r in trace) / n,
        mean_output_tokens=sum(r.output_tokens for r in trace) / n,
        reusable_fraction=hit / total if total else 0.0,
    )
