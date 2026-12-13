"""Synthetic request traces.

Shared-prefix workload (the main one). Every prompt is
    [shared prefix of one "application" | unique tail]
where the shared prefix stands for a system prompt + tool definitions +
documents, and the tail is the user's turn. The sharing ratio r is the
fraction of prompt tokens in the shared prefix. Applications are drawn from a
Zipf distribution, so a few prefixes are hot and many are cold, which is what
makes the cache-vs-load trade-off non-trivial.

Arrivals are Poisson. Everything is generated from one seed, so a trace is
fully reproducible (the determinism invariant).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from router.blocks import BLOCK_SIZE, BlockHash, chain_from_ids


@dataclass(frozen=True)
class Request:
    rid: int
    arrival: float  # seconds
    chain: tuple[BlockHash, ...]  # full prompt blocks
    prompt_tokens: int
    output_tokens: int
    app: int  # which shared prefix (for analysis only; routers never see it)


@dataclass(frozen=True)
class SharedPrefixSpec:
    n_requests: int = 4000
    rate: float = 2.0  # requests / second, aggregate
    prompt_tokens: int = 4096
    sharing: float = 0.5  # fraction of the prompt that is a shared prefix
    n_apps: int = 32  # distinct shared prefixes
    zipf_s: float = 1.1  # popularity skew across apps
    output_tokens: int = 200
    seed: int = 0
    # Tokens per cache block. Only varying_trace reads it; shared_prefix_trace
    # keeps vLLM's default 16 so earlier experiments reproduce exactly.
    block_tokens: int = BLOCK_SIZE


def _zipf_weights(n: int, s: float) -> list[float]:
    w = [1.0 / (k ** s) for k in range(1, n + 1)]
    z = sum(w)
    return [x / z for x in w]


def shared_prefix_trace(spec: SharedPrefixSpec) -> list[Request]:
    rng = random.Random(spec.seed)
    total_blocks = spec.prompt_tokens // BLOCK_SIZE
    shared_blocks = int(round(spec.sharing * total_blocks))
    tail_blocks = total_blocks - shared_blocks
    weights = _zipf_weights(spec.n_apps, spec.zipf_s)
    apps = list(range(spec.n_apps))

    t = 0.0
    out: list[Request] = []
    for i in range(spec.n_requests):
        t += rng.expovariate(spec.rate)
        app = rng.choices(apps, weights)[0]
        # Content ids: shared blocks are identified by (app, position); tail
        # blocks are unique to the request. Offsets keep the id spaces apart.
        ids = [app * 1_000_000 + j for j in range(shared_blocks)]
        ids += [10**12 + i * 10_000 + j for j in range(tail_blocks)]
        out.append(
            Request(
                rid=i,
                arrival=t,
                chain=tuple(chain_from_ids(ids)),
                prompt_tokens=total_blocks * BLOCK_SIZE,
                output_tokens=spec.output_tokens,
                app=app,
            )
        )
    return out


def varying_trace(rate: Callable[[float], float], duration_s: float, rate_max: float,
                  spec: SharedPrefixSpec) -> list[Request]:
    """Shared-prefix requests whose arrival rate changes over time.

    Arrivals are a non-homogeneous Poisson process with intensity `rate(t)`
    for t in [0, duration_s), drawn by thinning a process of rate `rate_max`
    (which must bound `rate`). Prompt content follows `spec` exactly as in
    `shared_prefix_trace`; `spec.n_requests` and `spec.rate` are ignored.
    """
    if rate_max <= 0 or duration_s <= 0:
        raise ValueError("rate_max and duration_s must be positive")
    rng = random.Random(spec.seed)
    total_blocks = spec.prompt_tokens // spec.block_tokens
    shared_blocks = int(round(spec.sharing * total_blocks))
    tail_blocks = total_blocks - shared_blocks
    weights = _zipf_weights(spec.n_apps, spec.zipf_s)
    apps = list(range(spec.n_apps))
    out: list[Request] = []
    t = 0.0
    while True:
        t += rng.expovariate(rate_max)
        if t >= duration_s:
            return out
        lam = rate(t)
        if lam > rate_max * (1 + 1e-9):
            raise ValueError(f"rate({t:.1f}) = {lam} exceeds rate_max = {rate_max}")
        if rng.random() * rate_max > lam:
            continue
        i = len(out)
        app = rng.choices(apps, weights)[0]
        ids = [app * 1_000_000 + j for j in range(shared_blocks)]
        ids += [10**12 + i * 10_000 + j for j in range(tail_blocks)]
        out.append(Request(rid=i, arrival=t, chain=tuple(chain_from_ids(ids)),
                           prompt_tokens=total_blocks * spec.block_tokens,
                           output_tokens=spec.output_tokens, app=app))
