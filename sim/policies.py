"""Named policy factories, so experiments can refer to policies by string."""

from __future__ import annotations

from collections.abc import Callable

from router.index import PrefixIndex
from router.policy import ConsistentHash, LeastLoaded, Policy, PrefixAware, RoundRobin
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


BASELINES: dict[str, Factory] = {
    "round-robin": round_robin(),
    "least-loaded": least_loaded(),
    "consistent-hash": consistent_hash(),
}
