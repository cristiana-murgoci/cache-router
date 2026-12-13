"""Focused paired autoscaling study using measured cold-start scenarios.

Writes immutable raw and aggregate CSVs to results/autoscale_focused/.
Run with: python3 -m experiments.autoscale_focused
"""

from __future__ import annotations

import csv
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from experiments.autoscale import DURATION_S, MAX_REPLICAS, RATE_MAX, SLO_S, trace
from sim.fleet import (
    Autoscaler,
    FleetConfig,
    Predictive,
    Static,
    Threshold,
    simulate_fleet,
    summarize_fleet,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "autoscale_focused"
STARTUPS = (402.0, 255.0, 61.0)
SEEDS = (11, 22, 33, 44, 55)


@dataclass(frozen=True)
class Job:
    policy: str
    setting: str
    startup_s: float
    seed: int
    value: float


def jobs() -> list[Job]:
    out: list[Job] = []
    # Static fleet controls establish the cost/performance frontier without
    # reacting to the changing demand curve.
    for n in (4, 8, 12):
        for seed in SEEDS:
            out.append(Job("static", f"replicas={n}", 0.0, seed, float(n)))
    for startup in STARTUPS:
        for q in (1.0, 2.0, 5.0):
            for seed in SEEDS:
                out.append(Job("threshold", f"queue>{q:g}", startup, seed, q))
        for headroom in (1.0, 1.2, 1.5):
            for seed in SEEDS:
                out.append(Job("predictive", f"headroom={headroom:g}", startup, seed,
                               headroom))
    return out


def run(job: Job) -> dict[str, object]:
    workload = trace(job.seed)
    if job.policy == "static":
        scaler: Autoscaler = Static(int(job.value))
        cfg = FleetConfig(initial_replicas=int(job.value), min_replicas=1,
                          max_replicas=MAX_REPLICAS, startup_s=0.0)
    elif job.policy == "threshold":
        scaler = Threshold(queue_hi=job.value, stable_in_s=300.0, step=2)
        cfg = FleetConfig(initial_replicas=2, min_replicas=1,
                          max_replicas=MAX_REPLICAS, startup_s=job.startup_s)
    else:
        scaler = Predictive(per_replica_rps=1.5, headroom=job.value)
        cfg = FleetConfig(initial_replicas=2, min_replicas=1,
                          max_replicas=MAX_REPLICAS, startup_s=job.startup_s)
    metrics = asdict(summarize_fleet(simulate_fleet(workload, scaler, cfg), slo_s=SLO_S))
    return {**asdict(job), **metrics}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    js = jobs()
    with ProcessPoolExecutor() as pool:
        raw = list(pool.map(run, js, chunksize=1))
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in raw:
        key: tuple[object, ...] = (row["policy"], row["setting"], row["startup_s"])
        grouped.setdefault(key, []).append(row)
    aggregate: list[dict[str, object]] = []
    metrics = ("slo_attainment", "gpu_hours", "ttft_p99", "mean_replicas",
               "rejected", "launches", "hit_rate")
    for key, rows in sorted(grouped.items(), key=lambda item: str(item[0])):
        item: dict[str, object] = dict(zip(("policy", "setting", "startup_s"), key))
        item["n_seeds"] = len(rows)
        for metric in metrics:
            values = [float(str(r[metric])) for r in rows]
            item[f"{metric}_mean"] = statistics.fmean(values)
            item[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        aggregate.append(item)
    write_csv(OUT / "raw.csv", raw)
    write_csv(OUT / "summary.csv", aggregate)
    with (OUT / "manifest.txt").open("w") as f:
        f.write("Paired seed-level autoscaling sweep; 5 seeds per configuration.\n")
        f.write(f"Duration_s={DURATION_S}; arrival_rate_max_rps={RATE_MAX}; slo_s={SLO_S}\n")
        f.write(f"Startups_s={STARTUPS}; seeds={SEEDS}; jobs={len(js)}\n")
        f.write("Workload: same seeded two-hour rising/falling curve and brief burst "
                "as experiments.autoscale; 2048-token prompts, 50% shared prefix.\n")
        f.write("Static controls use zero startup because their fleet is provisioned "
                "before measurement; reactive/predictive policies use measured startup.\n")
        f.write("Startup figures are hardware measurements; all fleet outcomes are "
                "simulator estimates with the uncalibrated CostModel.\n")
    print(f"Completed {len(js)} runs; results: {OUT}")


if __name__ == "__main__":
    main()
