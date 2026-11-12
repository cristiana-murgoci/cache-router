"""Unit tests for block chains, the LRU cache, the prefix index, policies and metrics."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from router.blocks import BLOCK_SIZE, chain, chain_from_ids
from router.index import PrefixIndex
from router.policy import (ConsistentHash, LeastLoaded, PrefixAware, ReplicaState,
                           RoundRobin, eligible)
from sim.cache import LRUBlockCache
from sim.engine import Outcome
from sim.metrics import summarize

tokens = st.lists(st.integers(0, 50_000), max_size=200)


def _states(*queues: int) -> list[ReplicaState]:
    return [ReplicaState(i, q) for i, q in enumerate(queues)]


# ---- blocks ---------------------------------------------------------------

@given(a=tokens, b=tokens)
def test_chain_shares_exactly_the_common_full_blocks(a: list[int], b: list[int]) -> None:
    ca, cb = chain(a), chain(b)
    common_tokens = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common_tokens += 1
    common_blocks = common_tokens // BLOCK_SIZE
    assert len(ca) == len(a) // BLOCK_SIZE
    assert ca[:common_blocks] == cb[:common_blocks]
    shared = 0
    for x, y in zip(ca, cb):
        if x != y:
            break
        shared += 1
    assert shared == min(common_blocks, len(ca), len(cb))


def test_chain_ignores_partial_block_and_is_position_dependent() -> None:
    assert chain(list(range(BLOCK_SIZE - 1))) == []
    assert chain(list(range(BLOCK_SIZE + 5))) == chain(list(range(BLOCK_SIZE)))
    # Same block content at a different position hashes differently (chained).
    block = list(range(BLOCK_SIZE))
    c = chain(block + block)
    assert c[0] != c[1]
    assert chain_from_ids([1, 2])[0] == chain_from_ids([1, 3])[0]
    assert chain_from_ids([1, 2])[1] != chain_from_ids([1, 3])[1]


# ---- cache ----------------------------------------------------------------

def test_cache_lru_eviction_and_match() -> None:
    cache = LRUBlockCache(4)
    a, b = chain_from_ids([1, 2, 3]), chain_from_ids([9, 8, 7])
    cache.store(a)
    assert cache.match(a) == 3 and cache.match(b) == 0
    cache.store(b)  # 6 blocks into capacity 4: the two oldest (a[0], a[1]) go
    assert len(cache) == 4
    assert cache.match(b) == 3
    assert cache.match(a) == 0  # a[2] survives but is unreachable without a[0]
    assert a[2] in cache and a[0] not in cache
    with pytest.raises(ValueError):
        LRUBlockCache(0)


def test_cache_touch_refreshes_recency() -> None:
    cache = LRUBlockCache(4)
    a, b, c = chain_from_ids([1, 2]), chain_from_ids([3, 4]), chain_from_ids([5, 6])
    cache.store(a)
    cache.store(b)
    cache.store(a)  # a is now the most recent
    cache.store(c)  # evicts b
    assert cache.match(a) == 2 and cache.match(b) == 0 and cache.match(c) == 2


# ---- index ----------------------------------------------------------------

def test_index_record_match_reconcile() -> None:
    idx = PrefixIndex(2, 8)
    a = chain_from_ids([1, 2, 3, 4])
    assert idx.match(a) == [0, 0]
    idx.record(1, a[:3])
    assert idx.match(a) == [0, 3]
    idx.reconcile(1, a[:1])  # replica reports it only holds the first block
    assert idx.match(a) == [0, 1]
    assert idx.claimed(1) == {a[0]} and idx.size(1) == 1
    idx.reconcile(1, [])
    assert idx.match(a) == [0, 0]
    with pytest.raises(ValueError):
        PrefixIndex(0, 8)


def test_index_respects_capacity() -> None:
    idx = PrefixIndex(1, 3)
    idx.record(0, chain_from_ids([1, 2, 3, 4, 5]))
    assert idx.size(0) == 3
    assert idx.match(chain_from_ids([1, 2, 3, 4, 5])) == [0]  # head evicted


# ---- policies -------------------------------------------------------------

def test_eligible_filters_unhealthy_and_full() -> None:
    states = [ReplicaState(0, 0, healthy=False), ReplicaState(1, 4), ReplicaState(2, 3)]
    assert [s.rid for s in eligible(states, 4)] == [2]


def test_round_robin_cycles_and_skips_full() -> None:
    rr = RoundRobin(max_queue=2)
    assert [rr.choose((), _states(0, 0, 0)) for _ in range(4)] == [0, 1, 2, 0]
    assert rr.choose((), _states(0, 2, 0)) == 2  # replica 1 is full
    assert rr.choose((), _states(2, 2, 2)) is None


def test_least_loaded_picks_shortest_queue_lowest_id() -> None:
    ll = LeastLoaded(max_queue=8)
    assert ll.choose((), _states(3, 1, 1)) == 1
    assert ll.choose((), _states(8, 8)) is None


def test_consistent_hash_is_sticky_and_falls_over() -> None:
    ch = ConsistentHash(max_queue=4, n_replicas=4)
    a = chain_from_ids(list(range(20)))
    b = chain_from_ids(list(range(8)) + [99] * 12)  # same first 8 blocks
    home = ch.choose(a, _states(0, 0, 0, 0))
    assert home is not None
    assert ch.choose(b, _states(3, 1, 2, 0)) == home  # ignores load
    full = [ReplicaState(i, 4 if i == home else 0) for i in range(4)]
    other = ch.choose(a, full)
    assert other is not None and other != home
    assert ch.choose(a, _states(4, 4, 4, 4)) is None
    assert ch.choose((), _states(0, 0, 0, 0)) is not None  # empty prompt is fine


def test_consistent_hash_spreads_keys() -> None:
    ch = ConsistentHash(max_queue=4, n_replicas=4)
    owners = {ch.choose(chain_from_ids([k]), _states(0, 0, 0, 0)) for k in range(200)}
    assert owners == {0, 1, 2, 3}


def test_prefix_aware_scores_and_tie_break() -> None:
    idx = PrefixIndex(3, 64)
    a = chain_from_ids([1, 2, 3, 4])
    pa = PrefixAware(max_queue=10, index=idx, alpha=1.0)
    assert pa.choose(a, _states(0, 0, 0)) == 0  # all tied: lowest id
    idx.record(2, a[:2])  # replica 2 holds half the prompt
    assert pa.scores(a, _states(0, 0, 0)) == {0: 0.0, 1: 0.0, 2: 0.5}
    assert pa.choose(a, _states(0, 0, 0)) == 2
    # H = 0.5 is worth 5 queue slots at alpha = 1 and max_queue = 10.
    assert pa.choose(a, _states(0, 0, 4)) == 2
    assert pa.choose(a, _states(0, 0, 5)) == 0  # exact tie goes to the lowest id
    assert pa.choose(a, _states(0, 0, 6)) == 0
    assert pa.choose(a, _states(10, 10, 10)) is None
    with pytest.raises(ValueError):
        PrefixAware(10, idx, alpha=-1.0)


def test_prefix_aware_alpha_extremes() -> None:
    idx = PrefixIndex(2, 64)
    a = chain_from_ids([1, 2, 3, 4])
    idx.record(1, a)
    chase = PrefixAware(max_queue=10, index=idx, alpha=0.0)
    assert chase.choose(a, _states(0, 9)) == 1  # ignores load entirely
    balance = PrefixAware(max_queue=10, index=idx, alpha=100.0)
    assert balance.choose(a, _states(0, 1)) == 0  # behaves like least-loaded


def test_prefix_aware_on_routed_updates_index() -> None:
    idx = PrefixIndex(2, 64)
    pa = PrefixAware(max_queue=4, index=idx, alpha=1.0)
    a = chain_from_ids([5, 6, 7])
    pa.on_routed(1, a)
    assert idx.match(a) == [0, 3]


def test_policy_rejects_bad_max_queue() -> None:
    with pytest.raises(ValueError):
        LeastLoaded(0)


# ---- metrics --------------------------------------------------------------

def test_summarize_basic() -> None:
    outs = [
        Outcome(rid=i, arrival=float(i), replica=i % 2, routed_at=float(i),
                start=float(i), ttft=1.0 + i, finish=float(i) + 5.0,
                prompt_blocks=10, hit_blocks=5)
        for i in range(10)
    ]
    outs.append(Outcome(rid=10, arrival=10.0, rejected=True, prompt_blocks=10))
    s = summarize(outs, n_replicas=2, warmup_frac=0.0)
    assert s.n == 11 and s.rejected == 1
    assert s.hit_rate == 0.5
    assert s.ttft_p50 == 5.0 and s.ttft_p99 == 10.0 and s.ttft_mean == 5.5
    assert s.imbalance == 1.0
    assert s.throughput == 10 / 14.0
    assert set(s.row()) >= {"hit_rate", "ttft_p99"}


def test_summarize_skips_warmup_and_handles_empty() -> None:
    outs = [Outcome(rid=i, arrival=float(i), replica=0, ttft=100.0 if i == 0 else 1.0,
                    finish=float(i) + 1, prompt_blocks=1) for i in range(10)]
    assert summarize(outs, 1, warmup_frac=0.1).ttft_p99 == 1.0
    empty = summarize([], 2)
    assert empty.n == 0 and math.isnan(empty.ttft_p50)
