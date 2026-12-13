"""Compare vLLM's own scheduler log with the simulator's step engine.

experiments/llmd/sched_trace.py logs, inside vLLM, every request that reaches the
scheduler, every step the scheduler plans (which request gets how many tokens) and
the moment each step's results come back. This script takes such a log together
with the load generator's per-request file of the same run and answers three
questions:

1. Rule. Given the same requests in the same order, does sim/stepengine.py plan
   the same steps as vLLM? The simulator's planner is driven by the log's own
   events here, so its timing constants play no part.
2. Step time. How long does a real step take, against the simulator's formula?
3. Time to first token. How much of it is spent inside the engine (read from the
   log) and how much outside (what is left of the client's number), and what does
   the simulator say for each part on the same arrivals?

    python3 -m experiments.analyze_trace        # every results/engine_trace/*.jsonl.gz

Writes results/engine_trace/summary.md.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from experiments.autoscale import STEP
from experiments.validate_sim import (
    KV_BLOCK,
    KV_TOKENS,
    ROUTER_BLOCK,
    RealRun,
    make_policy,
    percentile,
    read_rows,
    to_trace,
)
from sim.cache import LRUBlockCache
from sim.engine import SimConfig, simulate_steps
from sim.stepengine import Batch, StepModel, StepReplica
from sim.workload import Request

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "results" / "engine_trace"
WARMUP = 0.1  # share of the requests left out of the latency numbers, as everywhere else

Event = dict[str, Any]


@dataclass(frozen=True)
class RealStep:
    planned: float  # when the scheduler planned it
    done: float  # when its results came back
    start: float  # when the GPU could start it: planned, or the previous step's end
    prefill: int  # prompt tokens computed in it
    chunks: int  # requests with a prefill chunk in it
    decoding: int  # sequences that decoded one token in it
    tokens: dict[int, int]  # request -> tokens it got in this step


@dataclass(frozen=True)
class RealRequest:
    rid: int
    added: float  # reached the scheduler
    first_planned: float  # first given budget
    first_token: float  # the step that finished its prefill came back
    cached: int  # prompt tokens it did not have to compute
    chunks: tuple[int, ...]  # its prefill chunks, in order
    decode_steps: int  # steps in which it decoded one token


@dataclass(frozen=True)
class Trace:
    name: str
    run: RealRun
    events: list[Event]  # the log, with request ids replaced by the load generator's
    steps: list[RealStep]
    requests: dict[int, RealRequest]
    unmatched: int  # requests in the log that the load generator's file does not explain


def read_log(path: Path) -> list[Event]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(path: Path) -> Trace:
    """Read one log and the load generator's file next to it (same name, .csv)."""
    name = path.name.removesuffix(".jsonl.gz")
    rows = read_rows(path.with_name(f"{name}.csv"))
    rate = float(name.rsplit("_r", 1)[1])
    run = RealRun(name, "llmd", rate, 1, 1, 64, rows)
    log = read_log(path)

    # The k-th request to reach the scheduler is the k-th one the client sent.
    sent = sorted((r for r in rows if r.status == 200), key=lambda r: r.scheduled)
    rid_of: dict[str, int] = {}
    unmatched = 0
    adds = [e for e in log if "add" in e]
    for e, row in zip(adds, sent):
        if e["prompt"] == row.prompt_tokens:
            rid_of[e["add"]] = row.rid
        else:
            unmatched += 1
    unmatched += abs(len(adds) - len(sent))

    events: list[Event] = []
    for e in log:
        if "add" in e:
            if e["add"] in rid_of:
                events.append({"t": e["t"], "add": rid_of[e["add"]]})
        elif "req" in e:
            events.append({"t": e["t"], "req": {rid_of[k]: v for k, v in e["req"].items()
                                                if k in rid_of}})
        elif e["out"]:  # an empty step has no plan in the log and did no work
            events.append({"t": e["t"], "out": e["out"]})

    steps: list[RealStep] = []
    pending: deque[Event] = deque()
    last_done = 0.0
    added: dict[int, float] = {}
    first_planned: dict[int, float] = {}
    first_token: dict[int, float] = {}
    cached: dict[int, int] = {}
    chunks: dict[int, list[int]] = {}
    decodes: dict[int, int] = {}
    for e in events:
        if "add" in e:
            added[e["add"]] = e["t"]
        elif "req" in e:
            pending.append(e)
            for rid, (n, after, prompt) in e["req"].items():
                if after <= prompt:  # a prefill chunk
                    first_planned.setdefault(rid, e["t"])
                    cached.setdefault(rid, after - n)
                    chunks.setdefault(rid, []).append(n)
                else:
                    decodes[rid] = decodes.get(rid, 0) + 1
        else:
            plan = pending.popleft()
            req = plan["req"]
            pre = {rid: n for rid, (n, after, prompt) in req.items() if after <= prompt}
            for rid, (n, after, prompt) in req.items():
                if after == prompt:  # the chunk that finishes the prompt gives the first token
                    first_token.setdefault(rid, e["t"])
            steps.append(RealStep(plan["t"], e["t"], max(plan["t"], last_done),
                                  sum(pre.values()), len(pre), len(req) - len(pre),
                                  {rid: v[0] for rid, v in req.items()}))
            last_done = e["t"]
    requests = {rid: RealRequest(rid, added[rid], first_planned[rid], first_token[rid],
                                 cached[rid], tuple(chunks[rid]), decodes.get(rid, 0))
                for rid in added if rid in first_token}
    return Trace(name, run, events, steps, requests, unmatched)


def sim_requests(trace: Trace) -> dict[int, Request]:
    """The run's requests as the simulator sees them, each with the number of output
    tokens the real one produced (a request can stop before its limit)."""
    out = {}
    for req in to_trace(trace.run):
        real = trace.requests.get(req.rid)
        if real is not None:
            out[req.rid] = replace(req, output_tokens=1 + real.decode_steps)
    return out


@dataclass(frozen=True)
class Rule:
    steps: int
    same_steps: int  # steps in which every request got the same number of tokens
    requests: int
    same_chunks: int  # requests whose prompt was cut into the same chunks
    same_cached: int  # requests that reused the same number of cached tokens
    examples: list[str]  # the first few requests that differ


def check_rule(trace: Trace, model: StepModel) -> Rule:
    """Drive the simulator's planner with the log's events and compare every step."""
    rep = StepReplica(model, LRUBlockCache(KV_TOKENS // ROUTER_BLOCK), ROUTER_BLOCK,
                      KV_BLOCK // ROUTER_BLOCK)
    reqs = sim_requests(trace)
    planned: deque[Batch | None] = deque()
    same_steps = n_steps = 0
    sim_chunks: dict[int, list[int]] = {}
    sim_cached: dict[int, int] = {}
    for e in trace.events:
        if "add" in e:
            if e["add"] in reqs:
                rep.submit(reqs[e["add"]])
        elif "req" in e:
            batch = rep.plan(e["t"])
            planned.append(batch)
            sim: dict[int, int] = {}
            for s, n in batch.items if batch else []:
                sim[s.req.rid] = n or 1
                if n:
                    sim_cached.setdefault(s.req.rid, s.done - n)
                    sim_chunks.setdefault(s.req.rid, []).append(n)
            real = {rid: v[0] for rid, v in e["req"].items() if rid in reqs}
            n_steps += 1
            same_steps += sim == real
        else:
            done = planned.popleft()
            if done is not None:
                rep.retire(done)
    same_chunks = same_cached = 0
    examples: list[str] = []
    for rid, real_req in sorted(trace.requests.items()):
        chunks_ok = tuple(sim_chunks.get(rid, ())) == real_req.chunks
        same_chunks += chunks_ok
        same_cached += sim_cached.get(rid) == real_req.cached
        if not chunks_ok and len(examples) < 5:
            examples.append(f"request {rid}: vLLM {list(real_req.chunks)} after "
                            f"{real_req.cached} cached, simulator {sim_chunks.get(rid)} after "
                            f"{sim_cached.get(rid)} cached")
    return Rule(n_steps, same_steps, len(trace.requests), same_chunks, same_cached, examples)


def least_squares(rows: Sequence[tuple[float, ...]], y: Sequence[float]) -> list[float]:
    """Ordinary least squares by the normal equations (a few unknowns, no numpy needed)."""
    k = len(rows[0])
    a = [[sum(r[i] * r[j] for r in rows) for j in range(k)] for i in range(k)]
    b = [sum(r[i] * v for r, v in zip(rows, y)) for i in range(k)]
    for i in range(k):  # Gauss-Jordan with partial pivoting
        p = max(range(i, k), key=lambda r: abs(a[r][i]))
        a[i], a[p], b[i], b[p] = a[p], a[i], b[p], b[i]
        for r in range(k):
            if r != i and a[i][i]:
                f = a[r][i] / a[i][i]
                a[r] = [x - f * z for x, z in zip(a[r], a[i])]
                b[r] -= f * b[i]
    return [b[i] / a[i][i] if a[i][i] else 0.0 for i in range(k)]


@dataclass(frozen=True)
class StepTimes:
    busy_real: float  # seconds the GPU spent in steps
    busy_model: float  # the simulator's formula over the same steps
    decode_real: float  # median decode-only step, seconds
    decode_model: float
    decode_seqs: float  # median sequences in those steps
    prefill_real: float  # seconds in steps with a prefill chunk
    prefill_model: float
    span: float  # first plan to last result, seconds


def step_times(trace: Trace, model: StepModel) -> StepTimes:
    steps = [s for s in trace.steps if s.done - s.start < 1.0]
    real = [s.done - s.start for s in steps]
    formula = [model.step_time(s.prefill, s.decoding) for s in steps]
    only = [(s, r, m) for s, r, m in zip(steps, real, formula) if s.chunks == 0]
    pre = [(r, m) for s, r, m in zip(steps, real, formula) if s.chunks]
    return StepTimes(sum(real), sum(formula),
                     statistics.median(r for _, r, _ in only),
                     statistics.median(m for _, _, m in only),
                     statistics.median(s.decoding for s, _, _ in only),
                     sum(r for r, _ in pre), sum(m for _, m in pre),
                     trace.steps[-1].done - trace.steps[0].planned)


@dataclass(frozen=True)
class Parts:
    """Median and 99th percentile, seconds, real against simulator."""

    name: str
    real: tuple[float, float]
    sim: tuple[float, float]


def p50_p99(xs: Sequence[float]) -> tuple[float, float]:
    return percentile(xs, 50), percentile(xs, 99)


def first_token_parts(trace: Trace, model: StepModel) -> list[Parts]:
    """Split the time to first token into engine and outside, real and simulated.

    The simulator is given the moments the requests reached the real scheduler, so
    its engine times can be compared with the log's one by one.
    """
    skip = int(WARMUP * len(trace.run.rows))
    rows = {r.rid: r for r in trace.run.rows if r.rid >= skip and r.ttft is not None
            and r.rid in trace.requests}
    t0 = min(r.added for r in trace.requests.values())
    reqs = [replace(q, arrival=trace.requests[q.rid].added - t0)
            for q in sim_requests(trace).values()]
    cfg = SimConfig(n_replicas=1, cache_blocks=KV_TOKENS // ROUTER_BLOCK, max_queue=10**9,
                    block_tokens=ROUTER_BLOCK, hit_group=KV_BLOCK // ROUTER_BLOCK, step=model)
    outcomes, _ = simulate_steps(sorted(reqs, key=lambda q: q.arrival), make_policy("llmd"),
                                 cfg, model)
    sim = {o.rid: o for o in outcomes}

    engine_real = [trace.requests[rid].first_token - trace.requests[rid].added for rid in rows]
    engine_sim = [o.ttft - o.overhead for rid in rows
                  if (o := sim[rid]).ttft is not None]
    wait_real = [trace.requests[rid].first_planned - trace.requests[rid].added for rid in rows]
    wait_sim = [o.start - o.arrival for rid in rows
                if (o := sim[rid]).start is not None]
    outside_real = [ttft - (trace.requests[rid].first_token - trace.requests[rid].added)
                    for rid, r in rows.items() if (ttft := r.ttft) is not None]
    client_real = [r.ttft for r in rows.values() if r.ttft is not None]
    client_sim = [o.ttft for rid in rows if (o := sim[rid]).ttft is not None]
    constant = (model.overhead_s, model.overhead_s)
    return [Parts("client's time to first token", p50_p99(client_real), p50_p99(client_sim)),
            Parts("inside the engine (reached scheduler to first token)",
                  p50_p99(engine_real), p50_p99(engine_sim)),
            Parts("- of which waiting to be planned", p50_p99(wait_real), p50_p99(wait_sim)),
            Parts("outside the engine (the rest)", p50_p99(outside_real), constant)]


def ms(x: float) -> str:
    return f"{x * 1000:.0f} ms" if x < 1 else f"{x:.2f} s"


def pct(a: int, b: int) -> str:
    return f"{a:,} of {b:,} ({100 * a / b:.1f}%)" if b else "none"


def report(traces: Sequence[Trace], model: StepModel) -> str:
    out = ["# vLLM's scheduler log against the simulator", "",
           "vLLM ran with a scheduler that logs every request it receives, every step it "
           "plans and when each step's results come back (experiments/llmd/sched_trace.py; "
           "scheduling itself is unchanged). One replica, the load generator sending "
           "straight to it, same workload as the one-replica validation runs. The rates in "
           "the headings are the load generator's settings; with this seed the requests "
           "arrive somewhat faster (480 and 600 requests in about 100 s).", ""]
    for t in traces:
        rule = check_rule(t, model)
        times = step_times(t, model)
        out += [f"## {t.run.rate:g} requests/s ({len(t.requests):,} requests, "
                f"{len(t.steps):,} engine steps)", ""]
        if t.unmatched:
            out += [f"{t.unmatched} requests in the log could not be matched to the load "
                    "generator's file and are left out.", ""]
        out += ["**Rule.** The simulator's planner, fed the log's events in order:", "",
                f"- steps planned identically (every request gets the same tokens): "
                f"{pct(rule.same_steps, rule.steps)}",
                f"- requests whose prompt is cut into the same chunks: "
                f"{pct(rule.same_chunks, rule.requests)}",
                f"- requests that reuse the same number of cached tokens: "
                f"{pct(rule.same_cached, rule.requests)}", ""]
        if rule.examples:
            out += ["First differences:", ""] + [f"- {x}" for x in rule.examples] + [""]
        out += ["**Step time.** A step's time is taken from when the GPU could start it "
                "(it was planned, or the previous step came back) to when its results came "
                "back.", "",
                "| | vLLM | simulator's formula |", "|---|---|---|",
                f"| GPU time in all steps | {times.busy_real:.1f} s | {times.busy_model:.1f} s "
                f"({100 * (times.busy_model / times.busy_real - 1):+.1f}%) |",
                f"| - in steps with a prefill chunk | {times.prefill_real:.1f} s | "
                f"{times.prefill_model:.1f} s "
                f"({100 * (times.prefill_model / times.prefill_real - 1):+.1f}%) |",
                f"| median decode-only step ({times.decode_seqs:.0f} sequences) | "
                f"{times.decode_real * 1000:.1f} ms | {times.decode_model * 1000:.1f} ms |",
                f"| share of the run the GPU was in a step | "
                f"{100 * times.busy_real / times.span:.0f}% | |", "",
                "**Time to first token** (after the warm-up tenth; the simulator is given "
                "the moments the requests reached the real scheduler):", "",
                "| | vLLM p50 | simulator p50 | vLLM p99 | simulator p99 |", "|---|---|---|---|---|"]
        for p in first_token_parts(t, model):
            out.append(f"| {p.name} | {ms(p.real[0])} | {ms(p.sim[0])} | {ms(p.real[1])} | "
                       f"{ms(p.sim[1])} |")
        out.append("")
    out += variants_report(traces, model), step_fit_report(traces, model), machines_report(traces)
    return "\n".join(out)


def machines_report(traces: Sequence[Trace]) -> str:
    """The same workload on the other machine (the one-replica validation runs)."""
    lines = []
    for t in traces:
        other = ROOT / "results" / "routing_gpu" / f"llmd_r{t.run.rate:g}_s1_n1.csv"
        if not other.exists():
            continue

        def numbers(rows: Sequence[Any]) -> tuple[float, float]:
            done = [r for r in rows if r.status == 200 and r.total is not None]
            ttfts = [r.ttft for r in done if r.ttft is not None]
            return max(r.scheduled + r.total for r in done), percentile(ttfts, 50)

        end_a, p50_a = numbers(read_rows(other))
        end_b, p50_b = numbers(t.run.rows)
        lines.append(f"| {t.run.rate:g} | {end_a:.1f} s | {end_b:.1f} s "
                     f"({100 * (end_b / end_a - 1):+.1f}%) | {p50_a:.2f} s | {p50_b:.2f} s "
                     f"({100 * (p50_b / p50_a - 1):+.0f}%) |")
    if not lines:
        return ""
    return "\n".join([
        "## The same workload on the other machine", "",
        "The one-replica validation runs sent exactly these requests to replica 0 (through "
        "the router); the logged runs sent them to replica 1. Once a replica is saturated, "
        "a few percent of speed become tens of percent of waiting, which bounds how closely "
        "any model can predict latency there.", "",
        "| req/s | all requests done, replica 0 | replica 1 (logged) | TTFT p50, replica 0 | "
        "replica 1 (logged) |", "|---|---|---|---|---|", *lines, ""])


def variants_report(traces: Sequence[Trace], model: StepModel) -> str:
    """How much each cache rule matters: the same check with the rule changed."""
    variants = [
        ("as used: vLLM's pool size and layer groups", model),
        ("no block pool (keep everything until the whole KV cache is rewritten)",
         replace(model, kv_blocks=0, mamba_groups=0)),
        ("pool with 2 Mamba groups instead of 3", replace(model, mamba_groups=2)),
        ("pool with 4 Mamba groups instead of 3", replace(model, mamba_groups=4)),
        ("pool 10% smaller", replace(model, kv_blocks=int(model.kv_blocks * 0.9))),
    ]
    out = ["## Which cache rules the agreement depends on", "",
           "The pool size and the number of layer groups are not fitted: vLLM prints both "
           "when it starts. Changing either makes the planner disagree with the log, so the "
           "log confirms them.", "",
           "| planner | " + " | ".join(f"{t.run.rate:g} req/s: identical steps | same cached "
                                       "tokens" for t in traces) + " |",
           "|---|" + "---|---|" * len(traces)]
    for name, m in variants:
        cells = []
        for t in traces:
            r = check_rule(t, m)
            cells += [f"{100 * r.same_steps / r.steps:.1f}%",
                      f"{r.same_cached} of {r.requests}"]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out + [""])


def step_fit_report(traces: Sequence[Trace], model: StepModel) -> str:
    steps = [s for t in traces for s in t.steps if s.done - s.start < 1.0]
    base, per_token, per_seq = least_squares(
        [(1.0, float(s.prefill), float(s.decoding)) for s in steps],
        [s.done - s.start for s in steps])
    return "\n".join([
        "## Step time measured on the log", "",
        f"Least squares over the {len(steps):,} steps of all runs above: "
        f"{base * 1000:.1f} ms + {per_token * 1e6:.1f} us per prompt token ("
        f"{1 / per_token:,.0f} tokens/s) + {per_seq * 1000:.2f} ms per decoding sequence. "
        f"The simulator's constants, fitted to client latencies of other runs: "
        f"{model.step_base_s * 1000:.1f} ms + {model.prefill_s_per_token * 1e6:.1f} us ("
        f"{1 / model.prefill_s_per_token:,.0f} tokens/s) + "
        f"{model.decode_s_per_seq * 1000:.2f} ms.",
        ""])


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dir", type=Path, default=TRACES)
    a = p.parse_args(argv)
    traces = [load(path) for path in sorted(a.dir.glob("*.jsonl.gz"))]
    if not traces:
        raise SystemExit(f"no logs in {a.dir}")
    text = report(traces, STEP)
    (a.dir / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
