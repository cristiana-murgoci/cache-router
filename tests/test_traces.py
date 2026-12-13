"""Loading real traces into the simulator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim import policies as P
from sim.engine import SimConfig, simulate
from sim.metrics import summarize
from sim.traces import load_mooncake, parse_mooncake, stats

ROWS = [
    {"timestamp": 0, "input_length": 1500, "output_length": 10, "hash_ids": [1, 2, 3]},
    {"timestamp": 2000, "input_length": 1300, "output_length": 20, "hash_ids": [1, 2, 9]},
    {"timestamp": 2500, "input_length": 90000, "output_length": 5, "hash_ids": [7] * 176},
    {"timestamp": 4000, "input_length": 600, "output_length": 30, "hash_ids": [1, 8]},
]
LINES = [json.dumps(r) for r in ROWS]


def test_parse_mooncake_fields_filter_and_scaling() -> None:
    trace, dropped = parse_mooncake(LINES + ["", "  "])
    assert dropped == 0 and [r.rid for r in trace] == [0, 1, 2, 3]
    assert trace[1].arrival == 2.0 and trace[1].chain == (1, 2, 9)
    assert (trace[1].prompt_tokens, trace[1].output_tokens) == (1300, 20)

    trace, dropped = parse_mooncake(LINES, max_prompt_tokens=46_000, time_scale=2.0)
    assert dropped == 1 and [r.rid for r in trace] == [0, 1, 2]  # ids stay dense
    assert [r.arrival for r in trace] == [0.0, 4.0, 8.0]
    assert len(parse_mooncake(LINES, limit=2)[0]) == 2
    with pytest.raises(ValueError):
        parse_mooncake(LINES, time_scale=0)
    with pytest.raises(ValueError):
        parse_mooncake(reversed(LINES))


def test_stats_reusable_fraction_is_the_infinite_cache_hit_rate() -> None:
    trace, dropped = parse_mooncake(LINES, max_prompt_tokens=46_000)
    s = stats(trace, dropped)
    # Blocks: [1,2,3] new; [1,2,9] reuses 2; [1,8] reuses 1 -> 3 of 8.
    assert s.reusable_fraction == 3 / 8
    assert (s.kept, s.dropped_too_long, s.span_s) == (3, 1, 4.0)
    assert s.mean_prompt_tokens == (1500 + 1300 + 600) / 3
    assert stats([]).kept == 0


def test_loaded_trace_runs_through_the_simulator(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text("\n".join(LINES) + "\n")
    trace, _ = load_mooncake(f, max_prompt_tokens=46_000)
    cfg = SimConfig(n_replicas=2, cache_blocks=90)
    for name in ("least-loaded", "llm-d"):
        outs = simulate(trace, P.BASELINES[name], cfg)
        assert all(o.ttft is not None and not o.rejected for o in outs)
    outs = simulate(trace, P.prefix_aware(1.0), cfg)
    # The second request finds blocks 1 and 2 where the first one ran.
    assert outs[1].replica == outs[0].replica and outs[1].hit_blocks == 2
    assert summarize(outs, 2, warmup_frac=0.0).hit_rate == 3 / 8
