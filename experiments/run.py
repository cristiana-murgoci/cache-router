"""Experiment harness: runs E1-E4 on the simulator and writes CSVs to results/.

    python3 -m experiments.run e1 [e2 e3 e4 | all]

For each experiment two files are written:
    results/<exp>_raw.csv   one row per (configuration, seed)
    results/<exp>.csv       mean and sample std over seeds per configuration
"""

from __future__ import annotations

import csv
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from sim import policies as P
from sim.engine import SimConfig, simulate
from sim.metrics import summarize
from sim.workload import SharedPrefixSpec, shared_prefix_trace

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEEDS = (1, 2, 3)
METRICS = ("hit_rate", "ttft_p50", "ttft_p99", "ttft_mean", "throughput",
           "imbalance", "rejected")


@dataclass(frozen=True)
class Job:
    exp: str
    policy: str  # "round-robin" | "least-loaded" | "consistent-hash" | "prefix-aware"
    alpha: float  # only used by prefix-aware
    n_replicas: int
    rate: float
    sharing: float
    zipf_s: float
    n_requests: int
    index_mode: str
    sync_interval_s: float
    seed: int

    def key(self) -> dict[str, str | int | float]:
        """Configuration columns (everything except the seed)."""
        return {
            "policy": self.policy,
            "alpha": self.alpha if self.policy == "prefix-aware" else "",
            "n_replicas": self.n_replicas,
            "rate": self.rate,
            "sharing": self.sharing,
            "zipf_s": self.zipf_s,
            "n_requests": self.n_requests,
            "index_mode": self.index_mode if self.policy == "prefix-aware" else "",
            "sync_interval_s": (self.sync_interval_s
                                if self.policy == "prefix-aware"
                                and self.index_mode == "tracked" else ""),
        }


def _factory(job: Job) -> P.Factory:
    if job.policy == "prefix-aware":
        return P.prefix_aware(job.alpha)
    return P.BASELINES[job.policy]


def run_job(job: Job) -> dict[str, str | int | float]:
    trace = shared_prefix_trace(SharedPrefixSpec(
        n_requests=job.n_requests, rate=job.rate, sharing=job.sharing,
        zipf_s=job.zipf_s, seed=job.seed))
    cfg = SimConfig(n_replicas=job.n_replicas, index_mode=job.index_mode,
                    sync_interval_s=job.sync_interval_s)
    s = summarize(simulate(trace, _factory(job), cfg), job.n_replicas).row()
    return {**job.key(), "seed": job.seed, **{m: s[m] for m in METRICS}}


def _job(exp: str, policy: str, seed: int, *, alpha: float = 1.0, n_replicas: int = 2,
         rate: float = 2.0, sharing: float = 0.5, zipf_s: float = 1.1,
         n_requests: int = 3000, index_mode: str = "tracked",
         sync_interval_s: float = 1.0) -> Job:
    return Job(exp, policy, alpha, n_replicas, rate, sharing, zipf_s, n_requests,
               index_mode, sync_interval_s, seed)


def e1() -> list[Job]:
    """Midterm figure: 2 replicas, sharing x policy, at two loads."""
    return [
        _job("e1", pol, seed, sharing=r, rate=rate)
        for rate in (2.0, 2.6)
        for r in (0.25, 0.5, 0.75)
        for pol in ("round-robin", "least-loaded", "consistent-hash", "prefix-aware")
        for seed in SEEDS
    ]


def e2() -> list[Job]:
    """Alpha sweep at 4 replicas."""
    return [
        _job("e2", "prefix-aware", seed, alpha=a, n_replicas=4, rate=4.8, zipf_s=1.3,
             n_requests=4000)
        for a in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0)
        for seed in SEEDS
    ] + [
        _job("e2", "least-loaded", seed, n_replicas=4, rate=4.8, zipf_s=1.3,
             n_requests=4000)
        for seed in SEEDS
    ]


def e3() -> list[Job]:
    """Replica scaling at constant per-replica load (1.2 req/s per replica)."""
    return [
        _job("e3", pol, seed, n_replicas=n, rate=1.2 * n, n_requests=1500 * n)
        for n in (1, 2, 4, 8)
        for pol in ("least-loaded", "prefix-aware")
        for seed in SEEDS
    ]


def e4() -> list[Job]:
    """Cost of index drift: oracle vs tracked at several sync intervals."""
    jobs = [_job("e4", "prefix-aware", seed, rate=2.6, index_mode="oracle")
            for seed in SEEDS]
    jobs += [
        _job("e4", "prefix-aware", seed, rate=2.6, sync_interval_s=dt)
        for dt in (0.1, 1.0, 5.0)
        for seed in SEEDS
    ]
    return jobs


def e5() -> list[Job]:
    """E1 again with llm-d's default weighted scheduler as the baseline."""
    return [
        _job("e5", pol, seed, sharing=r, rate=rate)
        for rate in (2.0, 2.6)
        for r in (0.25, 0.5, 0.75)
        for pol in ("least-loaded", "llm-d-static-index", "llm-d", "prefix-aware")
        for seed in SEEDS
    ]


EXPERIMENTS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5}


def _write(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(rows: list[dict[str, str | int | float]]) -> list[dict[str, str | int | float]]:
    groups: dict[tuple[object, ...], list[dict[str, str | int | float]]] = {}
    for row in rows:
        k = tuple(v for c, v in row.items() if c != "seed" and c not in METRICS)
        groups.setdefault(k, []).append(row)
    out: list[dict[str, str | int | float]] = []
    for members in groups.values():
        agg = {c: v for c, v in members[0].items() if c != "seed" and c not in METRICS}
        agg["n_seeds"] = len(members)
        for m in METRICS:
            xs = [float(r[m]) for r in members]
            agg[f"{m}_mean"] = statistics.fmean(xs)
            agg[f"{m}_std"] = statistics.stdev(xs) if len(xs) > 1 else 0.0
        out.append(agg)
    return out


def main(argv: list[str]) -> None:
    names = list(EXPERIMENTS) if argv in ([], ["all"]) else argv
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        for name in names:
            jobs = EXPERIMENTS[name]()
            rows = list(pool.map(run_job, jobs))  # order preserved: deterministic CSV
            _write(RESULTS / f"{name}_raw.csv", rows)
            _write(RESULTS / f"{name}.csv", aggregate(rows))
            print(f"{name}: {len(jobs)} runs -> results/{name}.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
