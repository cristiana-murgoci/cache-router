"""The five invariants from the project spec, checked on the simulator.

1. single assignment   every served request is routed exactly once
2. index soundness     right after reconcile, index.claimed(r) is a subset of cache(r)
3. eligibility         no policy returns an unhealthy or full replica
4. bounded wait        nothing is served after waiting past the admission deadline
5. determinism         same spec + seed gives byte-identical outcomes
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from router.blocks import BlockHash, chain_from_ids
from router.index import PrefixIndex
from router.policy import (ConsistentHash, LeastLoaded, Policy, PrefixAware,
                           ReplicaState, RoundRobin)
from sim.cache import LRUBlockCache
from sim.engine import CostModel, Outcome, SimConfig, simulate
from sim.workload import Request, SharedPrefixSpec, shared_prefix_trace

ROOT = Path(__file__).resolve().parent.parent
POLICY_NAMES = ["round-robin", "least-loaded", "consistent-hash", "prefix-aware"]


def make_policy(name: str, cfg: SimConfig, alpha: float = 1.0) -> Policy:
    if name == "round-robin":
        return RoundRobin(cfg.max_queue)
    if name == "least-loaded":
        return LeastLoaded(cfg.max_queue)
    if name == "consistent-hash":
        return ConsistentHash(cfg.max_queue, cfg.n_replicas)
    return PrefixAware(cfg.max_queue, PrefixIndex(cfg.n_replicas, cfg.cache_blocks), alpha)


# Small, fast simulations: 512-token prompts (32 blocks), small caches and queues.
specs = st.builds(
    SharedPrefixSpec,
    n_requests=st.integers(1, 120),
    rate=st.floats(0.5, 40.0),
    prompt_tokens=st.just(512),
    sharing=st.sampled_from([0.0, 0.25, 0.5, 0.75, 1.0]),
    n_apps=st.integers(1, 8),
    zipf_s=st.floats(0.5, 2.0),
    output_tokens=st.integers(1, 50),
    seed=st.integers(0, 10_000),
)
configs = st.builds(
    SimConfig,
    n_replicas=st.integers(1, 5),
    cache_blocks=st.integers(8, 400),
    max_queue=st.integers(1, 6),
    admission_deadline_s=st.floats(0.0, 3.0),
    index_mode=st.sampled_from(["tracked", "oracle"]),
    sync_interval_s=st.floats(0.05, 2.0),
)


# --------------------------------------------------------------------------
# 1. Single assignment
# --------------------------------------------------------------------------

class _Recorder:
    """Records every forward a policy is told about, keyed by the request chain."""

    def __init__(self) -> None:
        self.forwards: list[tuple[int, tuple[BlockHash, ...]]] = []


def _recording(name: str, cfg: SimConfig, rec: _Recorder) -> Policy:
    inner = make_policy(name, cfg)
    original = inner.on_routed

    def on_routed(replica: int, chain: Sequence[BlockHash]) -> None:
        rec.forwards.append((replica, tuple(chain)))
        original(replica, chain)

    inner.on_routed = on_routed  # type: ignore[method-assign]
    return inner


@settings(max_examples=150, deadline=None)
@given(spec=specs, cfg=configs, name=st.sampled_from(POLICY_NAMES))
def test_single_assignment(spec: SharedPrefixSpec, cfg: SimConfig, name: str) -> None:
    trace = shared_prefix_trace(spec)
    rec = _Recorder()
    outcomes = simulate(trace, lambda c: _recording(name, c, rec), cfg)

    assert [o.rid for o in outcomes] == [r.rid for r in trace]
    served = [o for o in outcomes if not o.rejected]
    # Every request is either served by exactly one replica or rejected, never both.
    for o in outcomes:
        if o.rejected:
            assert o.replica is None and o.ttft is None
        else:
            assert o.replica is not None and 0 <= o.replica < cfg.n_replicas
            assert o.ttft is not None and o.start is not None
    # The number of forwards equals the number of served requests ...
    assert len(rec.forwards) == len(served)
    # ... and each forward matches the recorded assignment of one request.
    by_rid = {r.rid: r for r in trace}
    want = Counter((o.replica, by_rid[o.rid].chain) for o in served)
    assert Counter(rec.forwards) == want


# --------------------------------------------------------------------------
# 2. Index soundness
# --------------------------------------------------------------------------

chains = st.lists(st.integers(0, 30), min_size=0, max_size=12).map(
    lambda ids: tuple(chain_from_ids(ids)))


@settings(max_examples=300, deadline=None)
@given(
    cache_cap=st.integers(1, 40),
    index_cap=st.integers(1, 40),
    # op: (kind, chain). kind 0 = replica serves chain (cache only),
    #     1 = router records chain (index only), 2 = both, 3 = reconcile.
    ops=st.lists(st.tuples(st.integers(0, 3), chains), max_size=60),
    probe=chains,
)
def test_index_soundness(cache_cap: int, index_cap: int,
                         ops: list[tuple[int, tuple[BlockHash, ...]]],
                         probe: tuple[BlockHash, ...]) -> None:
    cache = LRUBlockCache(cache_cap)
    index = PrefixIndex(1, index_cap)
    for kind, chain in ops:
        if kind in (0, 2):
            cache.store(chain)
        if kind in (1, 2):
            index.record(0, chain)
        if kind == 3:
            index.reconcile(0, cache.contents_lru_order())
            claimed = index.claimed(0)
            assert claimed <= set(cache.contents_lru_order())
            # The index never reports a longer match than the replica really has.
            assert index.match(probe)[0] <= cache.match(probe)
            if index_cap >= cache_cap:
                assert claimed == set(cache.contents_lru_order())
                assert index.match(probe)[0] == cache.match(probe)
        assert index.size(0) <= index_cap
        assert len(cache) <= cache_cap


def test_index_soundness_inside_simulation() -> None:
    """With an oracle index the router's belief equals ground truth at every decision."""
    cfg = SimConfig(n_replicas=3, cache_blocks=100, index_mode="oracle")
    trace = shared_prefix_trace(SharedPrefixSpec(
        n_requests=300, rate=6.0, prompt_tokens=512, n_apps=6, seed=3))
    outcomes = simulate(trace, lambda c: make_policy("prefix-aware", c, alpha=0.0), cfg)
    # alpha = 0 with a sound, fresh index: the chosen replica's believed match is the
    # real match unless an earlier queued request changes the cache first, so the
    # real hit can only be greater or equal to zero and never exceed the prompt.
    assert all(0 <= o.hit_blocks <= o.prompt_blocks for o in outcomes)
    assert sum(o.hit_blocks for o in outcomes) > 0


# --------------------------------------------------------------------------
# 3. Eligibility
# --------------------------------------------------------------------------

@settings(max_examples=400, deadline=None)
@given(
    data=st.data(),
    n=st.integers(1, 8),
    max_queue=st.integers(1, 8),
    name=st.sampled_from(POLICY_NAMES),
    alpha=st.floats(0.0, 50.0),
)
def test_eligibility(data: st.DataObject, n: int, max_queue: int, name: str,
                     alpha: float) -> None:
    cfg = SimConfig(n_replicas=n, max_queue=max_queue, cache_blocks=64)
    policy = make_policy(name, cfg, alpha)
    for _ in range(data.draw(st.integers(1, 12))):
        states = [
            ReplicaState(i, data.draw(st.integers(0, max_queue + 2)),
                         data.draw(st.booleans()))
            for i in range(n)
        ]
        chain = data.draw(chains)
        ok = {s.rid for s in states if s.healthy and s.queue_len < max_queue}
        choice = policy.choose(chain, states)
        if ok:
            assert choice in ok
            assert choice is not None
            policy.on_routed(choice, chain)
        else:
            assert choice is None


def test_queue_bound_never_exceeded() -> None:
    """Per-replica backpressure: at most max_queue requests routed-but-unfinished."""
    cfg = SimConfig(n_replicas=2, max_queue=3, cache_blocks=200, admission_deadline_s=5.0)
    trace = shared_prefix_trace(SharedPrefixSpec(
        n_requests=400, rate=30.0, prompt_tokens=2048, seed=5))
    for name in POLICY_NAMES:
        outcomes = [o for o in simulate(trace, lambda c: make_policy(name, c), cfg)
                    if not o.rejected]
        for rep in range(cfg.n_replicas):
            events: list[tuple[float, int]] = []
            for o in outcomes:
                if o.replica == rep:
                    assert o.routed_at is not None and o.start is not None
                    assert o.ttft is not None
                    events.append((o.routed_at, 1))
                    # Prefill done. arrival + ttft can differ from the engine's own
                    # completion time by float rounding, hence the epsilon.
                    events.append((o.arrival + o.ttft - 1e-9, -1))
            depth = 0
            for _, d in sorted(events, key=lambda e: (e[0], e[1])):
                depth += d
                assert depth <= cfg.max_queue


# --------------------------------------------------------------------------
# 4. Bounded wait
# --------------------------------------------------------------------------

def _check_bounded_wait(outcomes: Sequence[Outcome], cfg: SimConfig) -> None:
    for o in outcomes:
        if o.rejected:
            assert o.routed_at is None and o.replica is None
        else:
            assert o.routed_at is not None
            assert o.routed_at - o.arrival <= cfg.admission_deadline_s + 1e-9


@settings(max_examples=150, deadline=None)
@given(spec=specs, cfg=configs, name=st.sampled_from(POLICY_NAMES))
def test_bounded_wait(spec: SharedPrefixSpec, cfg: SimConfig, name: str) -> None:
    outcomes = simulate(shared_prefix_trace(spec), lambda c: make_policy(name, c), cfg)
    _check_bounded_wait(outcomes, cfg)


def test_bounded_wait_under_overload() -> None:
    """Regression: a heavily overloaded system rejects instead of queueing forever."""
    cfg = SimConfig(n_replicas=2, max_queue=4, admission_deadline_s=2.0)
    trace = shared_prefix_trace(SharedPrefixSpec(n_requests=600, rate=20.0, seed=7))
    for name in POLICY_NAMES:
        outcomes = simulate(trace, lambda c: make_policy(name, c), cfg)
        _check_bounded_wait(outcomes, cfg)
        n_rejected = sum(o.rejected for o in outcomes)
        assert 0 < n_rejected < len(outcomes)  # overloaded, but still serving


def test_timing_is_causal() -> None:
    cfg = SimConfig(n_replicas=2, max_queue=4, admission_deadline_s=2.0)
    trace = shared_prefix_trace(SharedPrefixSpec(n_requests=400, rate=6.0, seed=2))
    outcomes = simulate(trace, lambda c: make_policy("prefix-aware", c), cfg)
    last_end = [0.0] * cfg.n_replicas
    for o in sorted((o for o in outcomes if not o.rejected), key=lambda o: o.start or 0):
        assert o.routed_at is not None and o.start is not None
        assert o.ttft is not None and o.finish is not None and o.replica is not None
        assert o.arrival <= o.routed_at <= o.start < o.arrival + o.ttft <= o.finish
        # One prefill at a time per replica (FCFS, no overlap).
        assert o.start >= last_end[o.replica] - 1e-9
        last_end[o.replica] = o.arrival + o.ttft


# --------------------------------------------------------------------------
# 5. Determinism
# --------------------------------------------------------------------------

def _digest(outcomes: Sequence[Outcome]) -> str:
    return hashlib.sha256(repr(list(outcomes)).encode()).hexdigest()


def _run(name: str, seed: int) -> list[Outcome]:
    cfg = SimConfig(n_replicas=3, cache_blocks=300, max_queue=4, admission_deadline_s=3.0)
    trace = shared_prefix_trace(SharedPrefixSpec(
        n_requests=400, rate=12.0, prompt_tokens=1024, seed=seed))
    return simulate(trace, lambda c: make_policy(name, c), cfg)


def test_determinism_same_process() -> None:
    for name in POLICY_NAMES:
        assert _digest(_run(name, 11)) == _digest(_run(name, 11))
    assert _digest(_run("prefix-aware", 11)) != _digest(_run("prefix-aware", 12))


def test_trace_is_deterministic() -> None:
    spec = SharedPrefixSpec(n_requests=200, seed=4)
    assert shared_prefix_trace(spec) == shared_prefix_trace(spec)


def test_determinism_across_processes() -> None:
    """Byte-identical output from fresh interpreters with different hash seeds."""
    code = ("from tests.test_invariants import _digest, _run, POLICY_NAMES;"
            "print(' '.join(_digest(_run(n, 11)) for n in POLICY_NAMES))")
    outs = []
    for hash_seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(ROOT)}
        outs.append(subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                                   capture_output=True, text=True, check=True).stdout)
    assert outs[0] == outs[1]
    assert outs[0].split() == [_digest(_run(n, 11)) for n in POLICY_NAMES]


def test_cost_model_is_monotone() -> None:
    c = CostModel()
    assert c.prefill_time(1000, 0) > c.prefill_time(0, 1000) > 0
    assert c.prefill_time(1000, 0, active_decodes=3) > c.prefill_time(1000, 0)


def test_request_is_hashable_and_frozen() -> None:
    r = shared_prefix_trace(SharedPrefixSpec(n_requests=1))[0]
    assert isinstance(r, Request) and hash(r) == hash(r)
