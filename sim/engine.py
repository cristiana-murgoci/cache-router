"""Discrete-event simulator of a router in front of N vLLM replicas.

Model (deliberately simple, every constant is a named parameter):

* Each replica runs prefills one at a time, FCFS. Prefill time is a fixed
  overhead plus a per-token cost for tokens NOT found in the replica's prefix
  cache, plus a much smaller per-token cost for cached tokens (attention still
  reads them).
* Decoding is continuously batched in vLLM and does not block the next
  prefill, so a finished prefill hands the request to a background decode
  batch that lasts output_tokens x decode step time. Every request currently
  decoding on the replica inflates the next prefill by `decode_interference`
  (prefill and decode share the GPU), which is how load from decodes feeds
  back into TTFT.
* TTFT = (prefill start - arrival) + prefill time.
* Routing happens on arrival. If no replica is eligible (all queues at the
  bound), the request enters a global FIFO admission queue; it is retried
  whenever a replica frees a slot, and rejected if it waits past its deadline.
* The router's prefix index is either refreshed from ground truth before every
  decision ("oracle") or tracks its own decisions and is reconciled with ground
  truth every `sync_interval` seconds ("tracked", the realistic mode).

Defaults approximate an 8B model in FP16 on one A10G (24 GB): ~5k prefill
tokens/s, ~25 ms per decode step at batch ~6, ~6 GB of KV cache = ~46k tokens.
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from router.policy import Policy, PrefixAware, ReplicaState
from sim.cache import LRUBlockCache
from sim.stepengine import StepModel, StepReplica
from sim.workload import Request


@dataclass(frozen=True)
class CostModel:
    prefill_overhead_s: float = 0.020
    prefill_s_per_token: float = 1 / 5000
    cached_s_per_token: float = 1 / 100_000
    decode_step_s: float = 0.025
    decode_interference: float = 0.02  # +2% prefill time per active decode

    def prefill_time(self, uncached: int, cached: int, active_decodes: int = 0) -> float:
        base = (self.prefill_overhead_s + uncached * self.prefill_s_per_token
                + cached * self.cached_s_per_token)
        return base * (1.0 + self.decode_interference * active_decodes)


@dataclass(frozen=True)
class SimConfig:
    n_replicas: int = 2
    cache_blocks: int = 2900  # ~46k tokens of KV per replica
    max_queue: int = 16
    admission_deadline_s: float = 30.0
    index_mode: str = "tracked"  # or "oracle"
    sync_interval_s: float = 1.0
    cost: CostModel = field(default_factory=CostModel)
    # Tokens in one block of a request's chain; 0 = prompt_tokens / blocks.
    block_tokens: int = 0
    # The replica reuses cached blocks only in whole groups of this many. vLLM's
    # KV blocks can be larger than the blocks a router hashes (576 tokens for
    # Qwen3.5-9B against llm-d's 64), so 9 router blocks make one KV block.
    hit_group: int = 1
    # If set, each replica runs vLLM's step-by-step engine (sim/stepengine.py)
    # instead of one prefill at a time, and `cost` is not used.
    step: StepModel | None = None


@dataclass
class Outcome:
    rid: int
    arrival: float
    replica: int | None = None
    routed_at: float | None = None
    start: float | None = None
    ttft: float | None = None
    finish: float | None = None
    prompt_blocks: int = 0
    hit_blocks: int = 0
    rejected: bool = False
    overhead: float = 0.0  # seconds of `ttft` spent outside the engine (step model only)
    seen: float | None = None  # when the engine first saw the request (step model only)


@dataclass
class _Replica:
    rid: int
    cache: LRUBlockCache
    waiting: deque[Request] = field(default_factory=deque)
    busy_until: float = 0.0
    in_service: bool = False
    busy_time: float = 0.0
    decoding: int = 0
    active_blocks: int = 0  # prompt blocks of requests in prefill or decoding

    @property
    def queue_len(self) -> int:
        return len(self.waiting) + (1 if self.in_service else 0)


# Event kinds, ordered so that at equal timestamps completions free capacity
# before new arrivals are routed.
_DONE, _DECODED, _SYNC, _ARRIVE = 0, 1, 2, 3


def simulate(
    trace: Sequence[Request],
    make_policy: Callable[[SimConfig], Policy],
    cfg: SimConfig,
) -> list[Outcome]:
    if cfg.step is not None:
        return simulate_steps(trace, make_policy, cfg, cfg.step)[0]
    policy = make_policy(cfg)
    reps = [_Replica(i, LRUBlockCache(cfg.cache_blocks)) for i in range(cfg.n_replicas)]
    out = {r.rid: Outcome(r.rid, r.arrival, prompt_blocks=len(r.chain)) for r in trace}
    seq = itertools.count()
    ev: list[tuple[float, int, int, object]] = []
    for r in trace:
        heapq.heappush(ev, (r.arrival, _ARRIVE, next(seq), r))
    if isinstance(policy, PrefixAware) and cfg.index_mode == "tracked":
        heapq.heappush(ev, (cfg.sync_interval_s, _SYNC, next(seq), None))
    admission: deque[Request] = deque()

    def states() -> list[ReplicaState]:
        return [ReplicaState(r.rid, r.queue_len,
                             kv_usage=min(1.0, r.active_blocks / cfg.cache_blocks))
                for r in reps]

    def refresh_index() -> None:
        if isinstance(policy, PrefixAware):
            for r in reps:
                policy.index.reconcile(r.rid, r.cache.contents_lru_order())

    def start_next(rep: _Replica, now: float) -> None:
        if rep.in_service or not rep.waiting:
            return
        req = rep.waiting.popleft()
        hit = rep.cache.match(req.chain)
        hit -= hit % cfg.hit_group
        tokens_per_block = cfg.block_tokens or req.prompt_tokens // max(len(req.chain), 1)
        cached_tok = min(hit * tokens_per_block, req.prompt_tokens)
        uncached_tok = req.prompt_tokens - cached_tok
        pf = cfg.cost.prefill_time(uncached_tok, cached_tok, rep.decoding)
        dec = req.output_tokens * cfg.cost.decode_step_s
        rep.cache.store(req.chain)
        rep.in_service = True
        rep.active_blocks += len(req.chain)
        rep.busy_until = now + pf
        rep.busy_time += pf
        o = out[req.rid]
        o.start, o.ttft, o.finish, o.hit_blocks = now, now - req.arrival + pf, now + pf + dec, hit
        heapq.heappush(ev, (now + pf, _DONE, next(seq), (rep, dec, len(req.chain))))

    def route(req: Request, now: float) -> bool:
        if cfg.index_mode == "oracle":
            refresh_index()
        rid = policy.choose(req.chain, states())
        if rid is None:
            return False
        rep = reps[rid]
        assert rep.queue_len < cfg.max_queue, "policy returned an ineligible replica"
        assert out[req.rid].replica is None, "request assigned twice"
        out[req.rid].replica, out[req.rid].routed_at = rid, now
        policy.on_routed(rid, req.chain)
        rep.waiting.append(req)
        start_next(rep, now)
        return True

    def drain_admission(now: float) -> None:
        while admission:
            head = admission[0]
            if now - head.arrival > cfg.admission_deadline_s:
                admission.popleft()
                out[head.rid].rejected = True
                continue
            if not route(head, now):
                return
            admission.popleft()

    while ev:
        now, kind, _, payload = heapq.heappop(ev)
        if kind == _ARRIVE:
            assert isinstance(payload, Request)
            if admission or not route(payload, now):
                admission.append(payload)
                drain_admission(now)
        elif kind == _DONE:  # prefill finished: start decoding, free the prefill slot
            assert isinstance(payload, tuple)
            rep, dec, blocks = payload
            assert isinstance(rep, _Replica) and isinstance(dec, float)
            assert isinstance(blocks, int)
            rep.in_service = False
            rep.decoding += 1
            heapq.heappush(ev, (now + dec, _DECODED, next(seq), (rep, blocks)))
            start_next(rep, now)
            drain_admission(now)
        elif kind == _DECODED:
            assert isinstance(payload, tuple)
            rep, blocks = payload
            assert isinstance(rep, _Replica) and isinstance(blocks, int)
            rep.decoding -= 1
            rep.active_blocks -= blocks
        else:  # _SYNC
            refresh_index()
            if any(e[1] != _SYNC for e in ev):
                heapq.heappush(ev, (now + cfg.sync_interval_s, _SYNC, next(seq), None))

    for req in admission:  # anything still waiting at the end of the trace
        out[req.rid].rejected = True
    return [out[r.rid] for r in trace]


_STEP = 0  # a replica's engine step ends (same rank as _DONE: capacity frees before arrivals)


def simulate_steps(
    trace: Sequence[Request],
    make_policy: Callable[[SimConfig], Policy],
    cfg: SimConfig,
    model: StepModel,
) -> tuple[list[Outcome], list[StepReplica]]:
    """The same router and admission queue, in front of step-by-step replicas.

    Also returns the replicas, whose counters say how many engine steps ran.

    The router sees what llm-d reads from vLLM: the number of requests the
    engine has not scheduled yet (num_requests_waiting) and the share of the
    KV cache held by running sequences.
    """
    policy = make_policy(cfg)
    block_tokens = cfg.block_tokens
    if block_tokens <= 0:
        raise ValueError("the step engine needs SimConfig.block_tokens")
    reps = [StepReplica(model, LRUBlockCache(cfg.cache_blocks), block_tokens, cfg.hit_group)
            for _ in range(cfg.n_replicas)]
    kv_tokens = cfg.cache_blocks * block_tokens
    out = {r.rid: Outcome(r.rid, r.arrival, prompt_blocks=len(r.chain)) for r in trace}
    seq = itertools.count()
    ev: list[tuple[float, int, int, object]] = []
    for r in trace:
        heapq.heappush(ev, (r.arrival, _ARRIVE, next(seq), r))
    if isinstance(policy, PrefixAware) and cfg.index_mode == "tracked":
        heapq.heappush(ev, (cfg.sync_interval_s, _SYNC, next(seq), None))
    admission: deque[Request] = deque()

    def states() -> list[ReplicaState]:
        return [ReplicaState(i, r.router_waiting,
                             kv_usage=min(1.0, r.router_tokens / kv_tokens))
                for i, r in enumerate(reps)]

    def refresh_index() -> None:
        if isinstance(policy, PrefixAware):
            for i, r in enumerate(reps):
                policy.index.reconcile(i, r.cache.contents_lru_order())

    def run(i: int, now: float) -> None:
        if reps[i].busy:
            return
        took = reps[i].begin_step(now)
        if took is not None:
            heapq.heappush(ev, (now + took, _STEP, next(seq), i))

    def route(req: Request, now: float) -> bool:
        if cfg.index_mode == "oracle":
            refresh_index()
        rid = policy.choose(req.chain, states())
        if rid is None:
            return False
        assert out[req.rid].replica is None, "request assigned twice"
        out[req.rid].replica, out[req.rid].routed_at = rid, now
        policy.on_routed(rid, req.chain)
        reps[rid].submit(req, now)
        run(rid, now)
        return True

    def drain_admission(now: float) -> None:
        while admission:
            head = admission[0]
            if now - head.arrival > cfg.admission_deadline_s:
                admission.popleft()
                out[head.rid].rejected = True
                continue
            if not route(head, now):
                return
            admission.popleft()

    while ev:
        now, kind, _, payload = heapq.heappop(ev)
        if kind == _ARRIVE:
            assert isinstance(payload, Request)
            if admission or not route(payload, now):
                admission.append(payload)
                drain_admission(now)
        elif kind == _STEP:
            assert isinstance(payload, int)
            first, finished = reps[payload].end_step()
            for s in first:
                o = out[s.req.rid]
                o.start, o.hit_blocks, o.seen = s.admitted, s.hit_blocks, s.seen
                o.overhead = model.overhead(len(reps[payload].running))
                o.ttft = now - s.req.arrival + o.overhead
            for s in finished:
                out[s.req.rid].finish = now
            run(payload, now)
            drain_admission(now)
        else:  # _SYNC
            refresh_index()
            if any(e[1] != _SYNC for e in ev):
                heapq.heappush(ev, (now + cfg.sync_interval_s, _SYNC, next(seq), None))

    for req in admission:
        out[req.rid].rejected = True
    return [out[r.rid] for r in trace], reps
