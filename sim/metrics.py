"""Summary metrics for one simulation run."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

from sim.engine import Outcome


@dataclass(frozen=True)
class Summary:
    n: int
    rejected: int
    hit_rate: float  # cached prompt blocks / prompt blocks, over served requests
    ttft_p50: float
    ttft_p99: float
    ttft_mean: float
    throughput: float  # served requests / second of makespan
    imbalance: float  # max replica request count / mean replica request count

    def row(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))
    return s[k]


def summarize(outcomes: Sequence[Outcome], n_replicas: int,
              warmup_frac: float = 0.1) -> Summary:
    """Metrics over served requests, skipping the first `warmup_frac` (cold caches)."""
    skip = int(len(outcomes) * warmup_frac)
    window = list(outcomes[skip:])
    served = [o for o in window if not o.rejected and o.ttft is not None]
    ttfts = [o.ttft for o in served if o.ttft is not None]
    hit = sum(o.hit_blocks for o in served) / max(1, sum(o.prompt_blocks for o in served))
    t0 = min((o.arrival for o in window), default=0.0)
    t1 = max((o.finish or 0.0 for o in served), default=0.0)
    counts = [0] * n_replicas
    for o in served:
        if o.replica is not None:
            counts[o.replica] += 1
    mean_c = sum(counts) / n_replicas if n_replicas else 0.0
    return Summary(
        n=len(window),
        rejected=sum(o.rejected for o in window),
        hit_rate=hit,
        ttft_p50=_pct(ttfts, 50),
        ttft_p99=_pct(ttfts, 99),
        ttft_mean=sum(ttfts) / len(ttfts) if ttfts else float("nan"),
        throughput=len(served) / (t1 - t0) if t1 > t0 else 0.0,
        imbalance=max(counts) / mean_c if mean_c else float("nan"),
    )
