"""Does the simulator predict what the real two-GPU testbed measured?

    python3 -m experiments.validate_sim            # compare, write the table and figures
    python3 -m experiments.validate_sim --fit      # also refit the engine model's constants

Every real run is replayed request by request: the same arrival times, the
same applications and the same prompt lengths, read from the load generator's
CSV. The simulator then predicts each request's time to first token (TTFT),
how long it took to generate its output, and whether it reused cached prompt
tokens, and the predictions are compared with what the client and vLLM
measured.

Real runs come from
    results/llmd_run1.csv                 the first testbed run (2 replicas, 16 output tokens)
    results/routing_gpu/results.jsonl     one line per run, written by
                                          experiments/llmd/routing_run.sh
    results/routing_gpu/<tag>.csv         the per-request rows of that run

Two models of a replica are compared:

* "one prefill at a time" (sim/engine.py with a CostModel): the simulator as
  it was, with the cost model that had been fitted to run 1 only.
* "engine steps" (sim/stepengine.py): vLLM's scheduler as it really works,
  with four timing constants fitted to the six one-replica runs
  (experiments/autoscale.py, STEP). Every two-replica run, and run 1, is held
  out: no constant was chosen from it.

In both, the replay uses 64-token blocks (what llm-d hashes) and lets a
replica reuse them only nine at a time (vLLM's 576-token KV blocks for this
model). Every request is assumed to generate exactly its max_tokens.

Writes results/sim_validation.md, results/figures/sim_validation.png and
results/figures/sim_validation_cdf.png.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from experiments.autoscale import COST, STEP
from router.blocks import chain_from_ids
from router.policy import LlmdWeighted, Policy
from sim.engine import CostModel, Outcome, SimConfig, simulate, simulate_steps
from sim.stepengine import StepModel
from sim.workload import Request

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ROUTER_BLOCK = 64  # tokens per block that llm-d hashes
KV_BLOCK = 576  # tokens per KV-cache block of Qwen3.5-9B in vLLM
KV_TOKENS = 649_638  # KV-cache size vLLM reported on one L40S
WARMUP = 0.1  # share of each run left out of the latency numbers, as in loadgen.py
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


@dataclass(frozen=True)
class Row:
    rid: int
    app: int
    scheduled: float
    status: int
    ttft: float | None
    prompt_tokens: int
    cached_tokens: int
    total: float | None = None  # send to last token


@dataclass(frozen=True)
class RealRun:
    tag: str
    arm: str  # "llmd" or "loadonly"
    rate: float
    seed: int
    replicas: int
    max_tokens: int
    rows: tuple[Row, ...]
    in_sample: bool = False  # True for the run the cost model was fitted to
    server_hits: int = 0  # vLLM's prefix-cache counters, all replicas, whole run
    server_queries: int = 0


@dataclass(frozen=True)
class Stats:
    n: int
    p50: float
    p90: float
    p99: float
    mean: float
    hit_rate: float  # cached prompt tokens / prompt tokens
    decode_p50: float = math.nan  # first token to last token
    same_hit: float = math.nan  # share of requests where simulator and vLLM agree on hit or miss


def read_rows(path: Path) -> tuple[Row, ...]:
    out = []
    with path.open() as f:
        for r in csv.DictReader(f):
            out.append(Row(int(r["rid"]), int(r["app"]), float(r["scheduled"]), int(r["status"]),
                           float(r["ttft_s"]) if r["ttft_s"] else None,
                           int(r["prompt_tokens"] or 0), int(r["cached_tokens"] or 0),
                           float(r["total_s"]) if r.get("total_s") else None))
    return tuple(out)


def load_runs(routing_dir: Path, run1: Path | None) -> list[RealRun]:
    runs: list[RealRun] = []
    if run1 is not None and run1.exists():
        # Server counters from results/llmd_run1_summary.md (they include one test request).
        runs.append(RealRun("run1", "llmd", 2.0, 1, 2, 16, read_rows(run1), in_sample=True,
                            server_hits=210_816, server_queries=721_335))
    index = routing_dir / "results.jsonl"
    seen: set[str] = set()
    for line in index.read_text().splitlines() if index.exists() else []:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        path = routing_dir / f"{d.get('tag')}.csv"
        if not isinstance(d.get("client"), dict) or not path.exists() or d["tag"] in seen:
            continue
        seen.add(d["tag"])
        reps = d.get("replicas") or []
        runs.append(RealRun(d["tag"], d["arm"], float(d["rate"]), int(d["seed"]),
                            int(d["replicas_n"]), int(d.get("max_tokens", 64)), read_rows(path),
                            server_hits=sum(int(r["hits"]) for r in reps),
                            server_queries=sum(int(r["queries"]) for r in reps)))
    return runs


def percentile(xs: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, as in experiments/loadgen.py."""
    if not xs:
        return math.nan
    s = sorted(xs)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def stats(ttfts: Sequence[float], cached: int, prompt: int,
          decodes: Sequence[float] = (), same_hit: float = math.nan) -> Stats:
    return Stats(len(ttfts), percentile(ttfts, 50), percentile(ttfts, 90), percentile(ttfts, 99),
                 statistics.fmean(ttfts) if ttfts else math.nan,
                 cached / prompt if prompt else math.nan,
                 statistics.median(decodes) if decodes else math.nan, same_hit)


def kept(run: RealRun) -> list[Row]:
    """Rows that count: after the warm-up, answered, with a first token."""
    skip = int(WARMUP * len(run.rows))
    return [r for r in run.rows if r.rid >= skip and r.status == 200 and r.ttft is not None]


def measured(run: RealRun) -> Stats:
    rows = kept(run)
    ttfts = [r.ttft for r in rows if r.ttft is not None]
    decodes = [r.total - r.ttft for r in rows if r.total is not None and r.ttft is not None]
    if any(r.cached_tokens for r in run.rows):  # vLLM reported cached tokens per request
        return stats(ttfts, sum(r.cached_tokens for r in rows),
                     sum(r.prompt_tokens for r in rows), decodes)
    return stats(ttfts, run.server_hits, run.server_queries, decodes)  # whole run, /metrics


def to_trace(run: RealRun, sharing: float = 0.5) -> list[Request]:
    known = [r.prompt_tokens for r in run.rows if r.prompt_tokens]
    typical = int(statistics.median(known)) if known else 3000
    out = []
    for r in run.rows:
        tokens = r.prompt_tokens or typical
        blocks = tokens // ROUTER_BLOCK
        shared = int(sharing * tokens) // ROUTER_BLOCK
        ids = [r.app * 1_000_000 + j for j in range(shared)]
        ids += [10**12 + r.rid * 10_000 + j for j in range(blocks - shared)]
        out.append(Request(r.rid, r.scheduled, tuple(chain_from_ids(ids)), tokens,
                           run.max_tokens, r.app))
    return out


def make_policy(arm: str):  # type: ignore[no-untyped-def]
    """llm-d's default weights, or the same scorer without the prefix term."""
    w_prefix = 3.0 if arm == "llmd" else 0.0

    def factory(c: SimConfig) -> Policy:
        return LlmdWeighted(c.max_queue, c.n_replicas, w_prefix=w_prefix, block_group=1,
                            lru_blocks=c.cache_blocks)
    return factory


Model = CostModel | StepModel


Steps = tuple[int, int]  # engine steps that gave some request a token; ... its first token


def replay(run: RealRun, model: Model, steps: dict[str, Steps] | None = None) -> list[Outcome]:
    """Replay `run`. With the step model and `steps`, also record its step counts there."""
    cfg = SimConfig(n_replicas=run.replicas, cache_blocks=KV_TOKENS // ROUTER_BLOCK,
                    max_queue=10**9, block_tokens=ROUTER_BLOCK,
                    hit_group=KV_BLOCK // ROUTER_BLOCK)
    if not isinstance(model, StepModel):
        return simulate(to_trace(run), make_policy(run.arm), replace(cfg, cost=model))
    outcomes, reps = simulate_steps(to_trace(run), make_policy(run.arm),
                                    replace(cfg, step=model), model)
    if steps is not None:
        steps[run.tag] = (sum(r.n_token_steps for r in reps), sum(r.n_first_steps for r in reps))
    return outcomes


def predicted(run: RealRun, outcomes: Sequence[Outcome]) -> Stats:
    """The simulator's numbers over the same requests the measurement covers."""
    by_rid = {o.rid: o for o in outcomes}
    rows = kept(run)
    ttfts = [o.ttft for r in rows if (o := by_rid[r.rid]).ttft is not None]
    per_request = any(r.cached_tokens for r in run.rows)
    scope = rows if per_request else list(run.rows)
    group = KV_BLOCK // ROUTER_BLOCK
    cached = sum((by_rid[r.rid].hit_blocks // group) * KV_BLOCK for r in scope)
    known = [r.prompt_tokens for r in run.rows if r.prompt_tokens]
    typical = int(statistics.median(known)) if known else 3000
    decodes = [o.finish - o.arrival - o.ttft + o.overhead for r in rows
               if (o := by_rid[r.rid]).ttft is not None and o.finish is not None]
    same = math.nan
    if per_request:
        same = statistics.fmean((r.cached_tokens > 0) == (by_rid[r.rid].hit_blocks >= group)
                                for r in run.rows)
    return stats([t for t in ttfts if t is not None], cached,
                 sum(r.prompt_tokens or typical for r in scope), decodes, same)


def score(run: RealRun, model: Model,
          steps: dict[str, Steps] | None = None) -> tuple[Stats, list[Outcome]]:
    outcomes = replay(run, model, steps)
    return predicted(run, outcomes), outcomes


def err(sim: float, real: float) -> float:
    return (sim - real) / real if real else math.nan


def fit(runs: Sequence[RealRun], start: StepModel, routing_dir: Path) -> StepModel:
    """Refit the engine model's four timing constants on `runs`.

    Nelder-Mead on the logarithms of the three step-time constants and the
    time outside the engine, minimising the mean absolute error of
    log(simulated/measured) over each run's TTFT p50, p90 and p99 and median
    decode time (measured by the client) and its mean queue + prefill time
    and mean decode time (vLLM's own counters).
    """
    import numpy as np
    from scipy.optimize import minimize  # type: ignore[import-untyped]

    real = {r.tag: measured(r) for r in runs}
    engine = {r.tag: e for r in runs if (e := engine_real(routing_dir, r.tag)) is not None}

    def model(x: Sequence[float]) -> StepModel:
        base, token, seq, over = (float(v) for v in np.exp(x))
        return replace(start, step_base_s=base, prefill_s_per_token=token,
                       decode_s_per_seq=seq, overhead_s=over, overhead_per_seq_s=0.0)

    def loss(x: Sequence[float]) -> float:
        total, n = 0.0, 0
        for run in runs:
            sim, outcomes = score(run, model(x))
            r = real[run.tag]
            pairs = [(sim.p50, r.p50), (sim.p90, r.p90), (sim.p99, r.p99),
                     (sim.decode_p50, r.decode_p50)]
            if run.tag in engine:
                e, m = engine[run.tag], engine_sim(outcomes)
                pairs += [(m[0] + m[1], e[0] + e[1]), (m[2], e[2])]
            for a, b in pairs:
                if a > 0 and b > 0:
                    total += abs(math.log(a / b))
                    n += 1
        return total / n if n else math.inf

    x0 = np.log([start.step_base_s, start.prefill_s_per_token, start.decode_s_per_seq,
                 max(start.overhead_s, 0.005)])
    best = minimize(loss, x0, method="Nelder-Mead",
                    options={"xatol": 0.01, "fatol": 0.0005, "maxfev": 500})
    return model(best.x)


Engine = tuple[float, float, float]  # mean seconds a request waited, prefilled, decoded


def engine_real(routing_dir: Path, tag: str) -> Engine | None:
    """vLLM's own counters for one run, all replicas together (saved from /metrics)."""
    total = dict.fromkeys(("request_queue_time_seconds_sum", "request_prefill_time_seconds_sum",
                           "request_decode_time_seconds_sum",
                           "request_prefill_time_seconds_count"), 0.0)
    for path in routing_dir.glob(f"metrics_{tag}_*.txt"):
        for line in path.read_text().splitlines():
            name = line.split("{", 1)[0].removeprefix("vllm:")
            if name in total:
                total[name] += float(line.rsplit(" ", 1)[1])
    n = total["request_prefill_time_seconds_count"]
    if n <= 0:
        return None
    return (total["request_queue_time_seconds_sum"] / n,
            total["request_prefill_time_seconds_sum"] / n,
            total["request_decode_time_seconds_sum"] / n)


def engine_sim(outcomes: Sequence[Outcome]) -> Engine:
    """The same three means in the simulator, over every request like vLLM's counters."""
    done = [o for o in outcomes
            if o.start is not None and o.ttft is not None and o.finish is not None]
    first = {o.rid: o.arrival + (o.ttft or 0.0) - o.overhead for o in done}
    return (statistics.fmean((o.start or 0.0) - (o.seen if o.seen is not None else o.arrival)
                             for o in done),
            statistics.fmean(first[o.rid] - (o.start or 0.0) for o in done),
            statistics.fmean((o.finish or 0.0) - first[o.rid] for o in done))


def engine_report(runs: Sequence[RealRun], real: dict[str, Engine], sim: dict[str, Engine],
                  fitted_on: set[str]) -> str:
    lines = ["## Inside the engine: vLLM's own counters against the simulator", "",
             "Mean seconds per request, over every request of the run. \"Waiting\" is the time "
             "from when the engine sees a request (when the step in progress returns) until "
             "its scheduler first gives it budget, \"prefill\" from then to the first token, "
             "\"decode\" from the first token to the last (vLLM's `request_queue_time`, "
             "`request_prefill_time` and `request_decode_time`).",
             "", "| run | setup | req/s | waiting real (s) | sim | prefill real (s) | sim | "
             "decode real (s) | sim |", "|" + "---|" * 9]
    for run in runs:
        if run.tag not in real:
            continue
        r, m = real[run.tag], sim[run.tag]
        mark = " (fitted)" if run.tag in fitted_on else ""
        lines.append(f"| `{run.tag}`{mark} | {label(run)} | {run.rate:g} | {r[0]:.3f} | "
                     f"{m[0]:.3f} | {r[1]:.3f} | {m[1]:.3f} | {r[2]:.2f} | {m[2]:.2f} |")
    return "\n".join(lines) + "\n"


def steps_real(routing_dir: Path, tag: str) -> Steps | None:
    """vLLM's count of engine steps for one run, all replicas together.

    vLLM records one "iteration" per step that produced a token, with the
    number of tokens in it: the prompt tokens it had to compute for requests
    that got their first token in that step, plus one per token generated.
    Steps with more than 1,024 tokens are therefore the ones that finished a
    prefill (these prompts are about 3,000 tokens; at most 256 sequences decode).
    """
    total = small = 0.0
    for path in routing_dir.glob(f"metrics_{tag}_*.txt"):
        for line in path.read_text().splitlines():
            if line.startswith("vllm:iteration_tokens_total_count"):
                total += float(line.rsplit(" ", 1)[1])
            elif line.startswith("vllm:iteration_tokens_total_bucket") and 'le="1024.0"' in line:
                small += float(line.rsplit(" ", 1)[1])
    return (int(total), int(total - small)) if total else None


def steps_report(runs: Sequence[RealRun], real: dict[str, Steps], sim: dict[str, Steps],
                 fitted_on: set[str]) -> str:
    lines = ["## Engine steps: vLLM's own count against the simulator", "",
             "vLLM counts every engine step that produced a token. \"Finishing a prefill\" are "
             "the steps in which some request got its first token. No constant was fitted to "
             "these counts: the timing constants were fitted to latencies only, so this checks "
             "that the simulated engine does the same amount of work in the same number of steps.",
             "", "| run | setup | req/s | steps real | sim | error | finishing a prefill real | "
             "sim |", "|" + "---|" * 8]
    errors = []
    for run in runs:
        if run.tag not in real or run.tag not in sim:
            continue
        r, m = real[run.tag], sim[run.tag]
        errors.append(abs(err(m[0], r[0])))
        mark = " (fitted)" if run.tag in fitted_on else ""
        lines.append(f"| `{run.tag}`{mark} | {label(run)} | {run.rate:g} | {r[0]:,} | {m[0]:,} | "
                     f"{err(m[0], r[0]):+.1%} | {r[1]:,} | {m[1]:,} |")
    if errors:
        lines += ["", f"Over these {len(errors)} runs the simulator's step count is off by "
                  f"{statistics.median(errors):.1%} at the median (worst {max(errors):.1%})."]
    return "\n".join(lines) + "\n"


def label(run: RealRun) -> str:
    if run.in_sample:
        return "2 replicas, llm-d"  # run 1: the first testbed run, 16 output tokens
    if run.replicas == 1:
        return "1 replica"  # with one replica the routing rule has nothing to choose
    return f"{run.replicas} replicas, {'llm-d' if run.arm == 'llmd' else 'load-only'}"


def report(runs: Sequence[RealRun], results: dict[str, tuple[Stats, Stats]], title: str,
           fitted_on: set[str]) -> str:
    """One table; runs in `fitted_on` are marked and left out of the error summary."""
    rows = []
    for run in runs:
        real, sim = results[run.tag]
        mark = " (fitted)" if run.tag in fitted_on else ""
        same = "" if math.isnan(sim.same_hit) else f"{sim.same_hit:.0%}"
        rows.append(f"| `{run.tag}`{mark} | {label(run)} | {run.rate:g} | {real.n} | "
                    f"{real.p50:.3f} | {sim.p50:.3f} | {err(sim.p50, real.p50):+.0%} | "
                    f"{real.p99:.3f} | {sim.p99:.3f} | {err(sim.p99, real.p99):+.0%} | "
                    f"{real.decode_p50:.2f} | {sim.decode_p50:.2f} | "
                    f"{real.hit_rate:.1%} | {sim.hit_rate:.1%} | {same} |")
    lines = [f"## {title}", "",
             "| run | setup | req/s | requests | TTFT p50 real (s) | sim | error | "
             "TTFT p99 real (s) | sim | error | decode p50 real (s) | sim | "
             "cached tokens real | sim | same hit or miss |",
             "|" + "---|" * 15, *rows, ""]
    held = [r for r in runs if r.tag not in fitted_on]
    if held:
        e50 = [abs(err(results[r.tag][1].p50, results[r.tag][0].p50)) for r in held]
        e99 = [abs(err(results[r.tag][1].p99, results[r.tag][0].p99)) for r in held]
        eh = [abs(results[r.tag][1].hit_rate - results[r.tag][0].hit_rate) for r in held]
        lines += [f"Over the {len(held)} runs this model was not fitted to: median absolute error "
                  f"{statistics.median(e50):.0%} for the p50 (worst {max(e50):.0%}), "
                  f"{statistics.median(e99):.0%} for the p99 (worst {max(e99):.0%}); cached-token "
                  f"share off by {statistics.median(eh) * 100:.1f} points at the median "
                  f"(worst {max(eh) * 100:.1f}).", ""]
    return "\n".join(lines)


Results = dict[str, tuple[Stats, Stats]]  # run tag -> (measured, simulated)


def figures(runs: Sequence[RealRun], old: Results, new: Results, fitted_old: set[str],
            fitted_new: set[str], outcomes: dict[str, list[Outcome]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": MUTED})
    out.mkdir(parents=True, exist_ok=True)
    plain = FuncFormatter(lambda v, _: f"{v:g}")

    # 1. Simulated against measured: the old model on the left, the engine model on the right.
    groups = {"1 replica": BLUE, "2 replicas, llm-d": ORANGE, "2 replicas, load-only": AQUA}
    values = [x for res in (old, new) for real, sim in res.values()
              for x in (real.p50, real.p99, sim.p50, sim.p99)]
    lo, hi = min(values) * 0.7, max(values) * 1.4
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.74, bottom=0.10, wspace=0.07)
    panels = (("One prefill at a time (the simulator before)", old, fitted_old),
              ("vLLM's engine steps (the simulator now)", new, fitted_new))
    for ax, (title, res, fitted) in zip(axes, panels):
        for run in runs:
            real, sim = res[run.tag]
            colour = groups.get(label(run), MUTED)
            for marker, x, y in (("o", real.p50, sim.p50), ("^", real.p99, sim.p99)):
                ax.scatter(x, y, s=64, marker=marker, zorder=3, linewidths=1.6, edgecolors=colour,
                           facecolors="white" if run.tag in fitted else colour)
        ax.plot([lo, hi], [lo, hi], color=INK, linewidth=1, zorder=1)
        ax.fill_between([lo, hi], [lo * 0.8, hi * 0.8], [lo * 1.2, hi * 1.2], color=GRID,
                        zorder=0, linewidth=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.xaxis.set_major_formatter(plain)
        ax.yaxis.set_major_formatter(plain)
        ax.set_title(title, fontsize=13.5, color=INK, loc="left", fontweight="bold")
        ax.set_xlabel("Measured on the testbed: time to first token (s)")
        ax.grid(True, color=GRID, which="major")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Simulated (s)")
    axes[1].text(hi * 0.9, lo * 1.25, "line: perfect agreement\nband: within 20%", ha="right",
                 va="bottom", color=MUTED, fontsize=11)
    handles = [Line2D([], [], marker="o", linestyle="", color=c, label=k)
               for k, c in groups.items() if any(label(r) == k for r in runs)]
    handles += [Line2D([], [], marker="o", linestyle="", color=INK, label="median"),
                Line2D([], [], marker="^", linestyle="", color=INK, label="99th percentile"),
                Line2D([], [], marker="o", linestyle="", markerfacecolor="white", color=INK,
                       label="hollow: run used to fit that model")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.875), ncol=6,
               frameon=False, fontsize=11.5, columnspacing=1.4, handletextpad=0.3)
    fig.text(0.075, 0.945, "The simulator against the real testbed", fontsize=20,
             fontweight="bold")
    fig.text(0.075, 0.898, "Every real run replayed request by request. One point per run and "
             "percentile; vLLM 0.34, Qwen3.5-9B, L40S GPUs.", fontsize=11.5, color=MUTED)
    fig.savefig(out / "sim_validation.png", dpi=200)
    plt.close(fig)

    # 2. Full TTFT distributions under the engine model, held-out runs first (at most 12).
    shown = ([r for r in runs if r.tag not in fitted_new] + [r for r in runs if r.tag in fitted_new])[:12]
    cols = min(3, len(shown))
    nrows = math.ceil(len(shown) / cols)
    height = 3.2 * nrows + 1.0
    fig, axes2 = plt.subplots(nrows, cols, figsize=(4.3 * cols, height), squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.98, top=1 - 0.5 / height, bottom=0.8 / height,
                        hspace=0.5, wspace=0.25)
    for ax, run in zip(axes2.flat, shown):
        real_t = sorted(r.ttft for r in kept(run) if r.ttft is not None)
        by_rid = {o.rid: o for o in outcomes[run.tag]}
        sim_t = sorted(t for r in kept(run) if (t := by_rid[r.rid].ttft) is not None)
        for xs, colour, name in ((real_t, INK, "measured"), (sim_t, BLUE, "simulated")):
            ax.plot(xs, [(i + 1) / len(xs) for i in range(len(xs))], color=colour, linewidth=2,
                    label=name)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=8))
        ax.xaxis.set_major_formatter(plain)
        ax.xaxis.set_minor_formatter(NullFormatter())
        note = " (fitted)" if run.tag in fitted_new else ""
        ax.set_title(f"{label(run)}, {run.rate:g} req/s, seed {run.seed}{note}", fontsize=11,
                     color=INK)
        ax.grid(True, color=GRID)
        ax.set_ylim(0, 1.02)
    for ax in axes2.flat[len(shown):]:
        ax.set_visible(False)
    axes2[0][0].legend(frameon=False, fontsize=10.5, loc="lower right")
    fig.supxlabel("Time to first token (s)", color=MUTED, fontsize=12)
    fig.supylabel("Share of requests", color=MUTED, fontsize=12)
    fig.savefig(out / "sim_validation_cdf.png", dpi=170)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--runs", type=Path, default=RESULTS / "routing_gpu",
                   help="directory with results.jsonl and one CSV per run")
    p.add_argument("--run1", type=Path, default=RESULTS / "llmd_run1.csv")
    p.add_argument("--out", type=Path, default=RESULTS)
    p.add_argument("--fit", action="store_true",
                   help="refit the engine model's timing constants on the one-replica runs")
    a = p.parse_args(argv)
    runs = load_runs(a.runs, a.run1)
    if not runs:
        raise SystemExit("no real runs found")
    runs.sort(key=lambda r: (r.in_sample, r.replicas, r.arm, r.rate, r.seed))
    real = {r.tag: measured(r) for r in runs}
    fitted_old = {r.tag for r in runs if r.in_sample}
    fitted_new = {r.tag for r in runs if r.replicas == 1 and not r.in_sample}

    step = STEP
    if a.fit:
        train = [r for r in runs if r.tag in fitted_new]
        if not train:
            raise SystemExit("--fit needs the one-replica runs")
        step = fit(train, STEP, a.runs)
        print(f"fitted: {step}\n")
    old: Results = {r.tag: (real[r.tag], score(r, COST)[0]) for r in runs}
    steps_sim: dict[str, Steps] = {}
    scored = {r.tag: score(r, step, steps_sim) for r in runs}
    steps = {r.tag: n for r in runs if (n := steps_real(a.runs, r.tag)) is not None}
    new: Results = {r.tag: (real[r.tag], scored[r.tag][0]) for r in runs}
    engine = {r.tag: e for r in runs if (e := engine_real(a.runs, r.tag)) is not None}

    text = ["# Simulator against the real testbed", "",
            "Produced by `python3 -m experiments.validate_sim`. Each real run is replayed with "
            "the same arrival times, applications and prompt lengths. TTFT and decode numbers "
            f"leave out the first {WARMUP:.0%} of each run. \"Decode\" is the time from the first "
            "token to the last. \"Same hit or miss\" is the share of requests for which the "
            "simulator and vLLM agree on whether cached prompt tokens were reused.", "",
            report(runs, new, "Engine-step model (sim/stepengine.py)", fitted_new),
            engine_report(runs, engine, {tag: engine_sim(outs)
                                         for tag, (_, outs) in scored.items()}, fitted_new),
            steps_report(runs, steps, steps_sim, fitted_new),
            f"Constants: one step costs {step.step_base_s * 1000:.1f} ms plus prompt tokens / "
            f"{1 / step.prefill_s_per_token:,.0f} per s plus {step.decode_s_per_seq * 1000:.2f} ms "
            f"per sequence decoding. Outside the engine a request spends "
            f"{step.overhead_s * 1000:.0f} ms. Scheduler: {step.token_budget:,} tokens per "
            f"step, at most {step.max_seqs} sequences, prefill chunks end on "
            f"{step.chunk_align}-token boundaries, a prefix is reused only from a kept "
            "checkpoint (so from the third request that shares it), a checkpoint can be reused "
            "once the step that computes it has returned, "
            + (f"cached blocks live in a pool of {step.kv_blocks:,} blocks (one attention and "
               f"{step.mamba_groups} Mamba layer groups) and the ones freed longest ago are "
               "overwritten first, " if step.kv_blocks else "")
            + "and "
            + ("the next step is planned while the current one runs."
               if step.plan_ahead else "each step is planned when the previous one ends.")
            + (" The router sees each replica's queue length and KV-cache usage as of that "
               "replica's last finished step, which is when vLLM publishes them."
               if step.metrics_per_step else "")
            + (" These constants were refitted in this run (--fit)." if a.fit else ""), "",
            "Only the four timing constants are fitted, and only to the one-replica runs. The "
            "scheduler rules are read from vLLM 0.34's source. The rule about what the router "
            "sees was added after a first comparison with the two-replica runs showed the "
            "simulator's tail was too short; it has no constant to fit. The block pool and the "
            "rule about when a checkpoint can be reused were added after comparing the "
            "simulator's planner with vLLM's own scheduler log on two further one-replica runs "
            "(results/engine_trace/summary.md); the pool's size and layer groups are printed by "
            "vLLM when it starts, and the constants were then fitted again.", "",
            report(runs, old, "One prefill at a time (sim/engine.py, cost model fitted to run 1)",
                   fitted_old),
            f"Constants: {COST.prefill_overhead_s * 1000:.0f} ms + prompt tokens / "
            f"{1 / COST.prefill_s_per_token:,.0f} per s per prefill, decode "
            f"{COST.decode_step_s * 1000:.0f} ms per token, +{COST.decode_interference:.0%} "
            "prefill time per request decoding.", ""]
    (a.out / "sim_validation.md").write_text("\n".join(text))
    print("\n".join(text))
    figures(runs, old, new, fitted_old, fitted_new,
            {tag: outs for tag, (_, outs) in scored.items()}, a.out / "figures")


if __name__ == "__main__":
    main()
