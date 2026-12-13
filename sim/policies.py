"""Named policy factories, so experiments can refer to policies by string."""

from __future__ import annotations

from collections.abc import Callable

from router.index import PrefixIndex
from router.policy import (ConsistentHash, LeastLoaded, LlmdWeighted, Policy, PrefixAware,
                           RoundRobin)
from sim.engine import SimConfig

Factory = Callable[[SimConfig], Policy]


def round_robin() -> Factory:
    return lambda c: RoundRobin(c.max_queue)


def least_loaded() -> Factory:
    return lambda c: LeastLoaded(c.max_queue)


def consistent_hash(key_blocks: int = 8) -> Factory:
    return lambda c: ConsistentHash(c.max_queue, c.n_replicas, key_blocks=key_blocks)


def prefix_aware(alpha: float) -> Factory:
    return lambda c: PrefixAware(c.max_queue, PrefixIndex(c.n_replicas, c.cache_blocks), alpha)


def llmd_weighted(autotune: bool = True, block_group: int = 4) -> Factory:
    """llm-d's default scheduler.

    With `autotune` (llm-d's default) the routing-history index is sized to the
    replica's real KV cache, as llm-d does from the pod's block-count metric.
    Without it the index keeps llm-d's static default of 31,250 64-token
    blocks, far more than a replica here can hold, so it goes on believing in
    prefixes the replica evicted long ago.

    `block_group` is how many of the trace's blocks make one llm-d block: 4
    for the synthetic workload's 16-token blocks, 1 for traces whose blocks
    are already 64 tokens or more.
    """
    if autotune:
        return lambda c: LlmdWeighted(c.max_queue, c.n_replicas, block_group=block_group,
                                      lru_blocks=c.cache_blocks)
    return lambda c: LlmdWeighted(c.max_queue, c.n_replicas, block_group=block_group)


BASELINES: dict[str, Factory] = {
    "round-robin": round_robin(),
    "least-loaded": least_loaded(),
    "consistent-hash": consistent_hash(),
    "llm-d": llmd_weighted(),
    "llm-d-static-index": llmd_weighted(autotune=False),
}
