"""Autoscaling experiment: cost against latency, for three cold-start times.

    python3 -m experiments.autoscale            # run the sweep, write CSVs
    python3 -m experiments.autoscale --plot     # draw the figures from the CSVs
    python3 -m experiments.autoscale --engine step   # the same sweep on the engine model
                                                     # that was checked against the testbed
                                                     # (writes results/autoscale_step*.csv)

Every run replays the same time-varying workload through an autoscaled fleet
(sim/fleet.py) routed by llm-d's weighted scorer, and records what the fleet
cost (GPU-hours, launch to stop, startup included) and how well it served
(share of requests whose time to first token met the SLO; rejected requests
count as misses).

The cold-start times are the ones measured on an AWS g6e.xlarge (one L40S)
with vLLM 0.34 and Qwen3.5-9B. The first engine model uses the first
measurements (results/coldstart_summary.md):

    402 s  first start on a new machine (download + compile + start)
    255 s  model on disk, compile caches missing
     61 s  model on disk, compile caches shipped from another machine

The engine-step model uses the later, repeated measurements, in which the
model is always on the machine's disk and the machine has just booted
(results/coldstart2/summary.md, mean of 4 runs each):

    376 s  stock vLLM (no compile caches; weights read from the network disk)
    215 s  compile caches shipped from another machine
     78 s  shipped caches, model on the local NVMe disk, weights read in the
           background from the moment of launch

Workload: a compressed day of two hours. The arrival rate rises from 1.5 to
11.5 requests/s and back, with a 10-minute burst of +5 requests/s on the
way down; prompts are 2,880 tokens, of which 1,152 are a prefix shared within
one of 32 applications, and answers are 200 tokens. The latency target is a
first token within 1 s.

Two engine models can serve it. The first (one prefill at a time, COST) is
calibrated on one real llm-d run; for it the day's rate is multiplied by 2.4,
so that the peak needs most of the 14 replicas a fleet may have. The second
(vLLM's engine steps, STEP) is the one checked against the testbed
(results/sim_validation.md, results/engine_trace/summary.md); it gets the day
as written above, and rule settings spread around what a replica holds in it.
The startup times are measured in both cases.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from sim.engine import CostModel
from sim.fleet import (Autoscaler, FleetConfig, Predictive, Static, Threshold, simulate_fleet,
                       summarize_fleet)
from sim.stepengine import StepModel
from sim.workload import Request, SharedPrefixSpec, varying_trace

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
# Cost model calibrated on the real llm-d run (results/llmd_run1.csv: 240
# requests, ~3,000-token prompts, 2 L40S, vLLM 0.34, Qwen3.5-9B): cache-miss
# requests had TTFT ~0.266 s and requests that reused 1,152 cached tokens
# ~0.172 s, giving ~12,200 prefill tokens/s plus ~0.02 s fixed overhead;
# decode measured 0.024 s/token. KV cache from vLLM's log: 649,638 tokens,
# in this model's 576-token blocks.
COST = CostModel(prefill_overhead_s=0.020, prefill_s_per_token=1 / 12200,
                 cached_s_per_token=1 / 100_000, decode_step_s=0.024, decode_interference=0.02)
BLOCK_TOKENS = 576
CACHE_BLOCKS = 649_638 // BLOCK_TOKENS
# The step-by-step engine model (sim/stepengine.py) for the same setup. The
# scheduler limits are vLLM 0.34's defaults and its rules for models with
# Mamba layers. The block pool is what vLLM logged at start-up on the testbed:
# 1,263 blocks of 576 tokens in four layer groups, one of attention and three
# of Mamba state. The four timing constants were fitted to the six one-replica
# runs of 12 Dec 2026 (results/routing_gpu/llmd_r*_s1_n1.csv, 1 to 6 requests/s)
# by `python3 -m experiments.validate_sim --fit`, which also reports how well
# the model then predicts the two-replica runs it was not fitted to.
# experiments/analyze_trace.py checks the scheduling rules against vLLM's own
# step log and measures the step time there directly.
STEP = StepModel(token_budget=2048, max_seqs=256, chunk_align=BLOCK_TOKENS, checkpoints=True,
                 plan_ahead=True, metrics_per_step=True, kv_blocks=1263, mamba_groups=3,
                 step_base_s=0.0224, prefill_s_per_token=1 / 14_425, decode_s_per_seq=0.00038,
                 overhead_s=0.0110)
SLO_S = 1.0
# How much of the day's load each engine model is given. With the first model one
# replica holds the 1 s SLO up to about 3 requests/s. The engine-step model holds less on
# this workload (a fleet keeps 99% of requests under 1 s up to about 2 to 2.5 requests/s
# per replica), so it gets the day as described above, unscaled.
RATE_SCALES = {"fcfs": 2.4, "step": 1.0}
RATE_SCALE = RATE_SCALES["fcfs"]
DURATION_S = 7200.0
STARTUPS_BY_ENGINE = {"fcfs": (402.0, 255.0, 61.0), "step": (376.2, 215.5, 78.0)}
STARTUPS = STARTUPS_BY_ENGINE["fcfs"]
SEEDS = (1, 2, 3)
MAX_REPLICAS = 14


def rate(t: float, scale: float = RATE_SCALE) -> float:
    day = 1.5 + 10.0 * 0.5 * (1.0 - math.cos(2.0 * math.pi * t / DURATION_S))
    burst = 5.0 if 4600.0 <= t < 5200.0 else 0.0
    return scale * (day + burst)


RATE_MAX = RATE_SCALE * 16.6


def trace(seed: int, engine: str = "fcfs") -> list[Request]:
    spec = SharedPrefixSpec(prompt_tokens=2880, sharing=0.5, n_apps=32, zipf_s=1.1,
                            output_tokens=200, seed=seed, block_tokens=BLOCK_TOKENS)
    scale = RATE_SCALES[engine]
    return varying_trace(lambda t: rate(t, scale), DURATION_S, scale * 16.6, spec)


@dataclass(frozen=True)
class Job:
    policy: str  # static | threshold | predictive
    param: str  # human-readable setting
    startup_s: float
    seed: int
    static_n: int = 0
    queue_hi: float = 0.0
    stable_in_s: float = 0.0
    step: int = 1
    per_replica_rps: float = 0.0
    headroom: float = 0.0
    engine: str = "fcfs"  # fcfs = one prefill at a time (COST); step = vLLM's engine steps (STEP)
    util_lo: float = 0.3  # threshold rule: scale in below this share of time in prefill

    def scaler(self) -> Autoscaler:
        if self.policy == "static":
            return Static(self.static_n)
        if self.policy == "threshold":
            return Threshold(queue_hi=self.queue_hi, stable_in_s=self.stable_in_s, step=self.step,
                             util_lo=self.util_lo)
        return Predictive(per_replica_rps=self.per_replica_rps, headroom=self.headroom)


def jobs(seeds: Sequence[int] = SEEDS, engine: str = "fcfs") -> list[Job]:
    """The settings of each rule are spread around what one replica holds in that engine
    model: the rate the predictive rule plans with, and the share of time in prefill below
    which the threshold rule scales in (0.3 is about 60% of that load in the first model;
    0.1 and 0.2 are about 40% and 80% of it in the engine-step model)."""
    step_engine = engine == "step"
    out: list[Job] = []
    for seed in seeds:
        for n in (2, 3, 4, 5, 6, 8, 10) if step_engine else (4, 6, 8, 10, 12, 14):
            out.append(Job("static", f"n={n}", 0.0, seed, static_n=n))
        for startup in STARTUPS_BY_ENGINE[engine]:
            for q in (1.0, 2.0, 5.0):
                for stable in (120.0, 300.0, 600.0):
                    for step in (1, 2):
                        name = f"q>{q:g} in={stable:g}s step={step}"
                        for util in (0.1, 0.2) if step_engine else (0.3,):
                            out.append(Job("threshold", name + f" util<{util:g}" * step_engine,
                                           startup, seed, queue_hi=q, stable_in_s=stable,
                                           step=step, util_lo=util))
            for rps in (1.5, 2.0, 2.5) if step_engine else (2.4, 3.0, 3.6):
                for head in (1.0, 1.2, 1.5):
                    out.append(Job("predictive", f"rps={rps:g} head={head:g}", startup, seed,
                                   per_replica_rps=rps, headroom=head))
            # Planning with more than a replica holds, until the rule misses the target:
            # the rule also provisions for the recent peak and a trend, which adds margin.
            for rps in (3.0, 3.5, 4.0) if step_engine else ():
                out.append(Job("predictive", f"rps={rps:g} head=1", startup, seed,
                               per_replica_rps=rps, headroom=1.0))
    return [replace(j, engine=engine) for j in out]


def run(job: Job) -> dict[str, object]:
    static = job.policy == "static"
    cfg = FleetConfig(initial_replicas=job.static_n if static else 2, min_replicas=1,
                      max_replicas=MAX_REPLICAS,
                      startup_s=job.startup_s if not static else 0.0,
                      cache_blocks=CACHE_BLOCKS, cost=COST)
    if job.engine == "step":
        cfg = replace(cfg, step=STEP, block_tokens=BLOCK_TOKENS, max_queue=10**9)
    res = simulate_fleet(trace(job.seed, job.engine), job.scaler(), cfg)
    s = summarize_fleet(res, slo_s=SLO_S)
    # Also the share within twice the target, to tell a slow tail from real overload.
    loose = summarize_fleet(res, slo_s=2 * SLO_S).slo_attainment
    return {**asdict(job), **asdict(s), "within_2x_slo": loose}


def write(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for r in rows:
        groups.setdefault((r["policy"], r["param"], r["startup_s"]), []).append(r)
    out = []
    for (policy, param, startup), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        row: dict[str, object] = {"policy": policy, "param": param, "startup_s": startup,
                                  "n_seeds": len(rs)}
        for m in ("slo_attainment", "gpu_hours", "ttft_p99", "mean_replicas", "rejected",
                  "launches", "hit_rate", "within_2x_slo"):
            xs = [float(str(r[m])) for r in rs]
            row[f"{m}_mean"] = statistics.mean(xs)
            row[f"{m}_std"] = statistics.stdev(xs) if len(xs) > 1 else 0.0
        out.append(row)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--plot", action="store_true")
    p.add_argument("--engine", choices=("fcfs", "step"), default="fcfs")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    a = p.parse_args()
    if a.plot:
        from experiments.plot_autoscale import main as plot
        plot(a.engine)
        return
    js = jobs(a.seeds, a.engine)
    RESULTS.mkdir(exist_ok=True)
    name = "autoscale" if a.engine == "fcfs" else f"autoscale_{a.engine}"
    # Finished runs are saved as they come in, so an interrupted sweep picks up where it
    # stopped. The first line names the model; runs of another model are thrown away.
    partial = RESULTS / f"{name}_partial.jsonl"
    model = repr(STEP if a.engine == "step" else COST)
    done: dict[str, dict[str, object]] = {}
    if partial.exists():
        lines = partial.read_text().splitlines()
        if lines and json.loads(lines[0]) == model:
            for line in lines[1:]:
                key, row = json.loads(line)
                done[key] = row
    todo = [j for j in js if repr(j) not in done]
    if done:
        print(f"{len(js) - len(todo)} runs already done, {len(todo)} to go", flush=True)
    with partial.open("w") as f:
        f.write(json.dumps(model) + "\n")
        for key, row in done.items():
            f.write(json.dumps([key, row]) + "\n")
        f.flush()
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            results = ex.map(run, todo, chunksize=1 if a.engine == "step" else 4)
            for i, (job, row) in enumerate(zip(todo, results), 1):
                done[repr(job)] = row
                f.write(json.dumps([repr(job), row]) + "\n")
                f.flush()
                if i % 20 == 0 or i == len(todo):
                    print(f"{i} of {len(todo)} runs done", flush=True)
    rows = [done[repr(j)] for j in js]
    partial.unlink()
    write(RESULTS / f"{name}_raw.csv", rows)
    write(RESULTS / f"{name}.csv", aggregate(rows))
    print(f"{len(rows)} runs -> results/{name}_raw.csv, results/{name}.csv")


if __name__ == "__main__":
    main()
