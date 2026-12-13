"""Discrete-event simulator of an autoscaled fleet of LLM replicas.

The fixed-fleet simulator (sim/engine.py) answers "which replica?". This one
also answers "how many?": an autoscaler watches the fleet every `tick_s`
seconds and adds or removes replicas while requests keep arriving.

What a replica costs and how it behaves:

* A replica is paid for from the moment it is launched until it is stopped,
  including the time it spends starting (GPU-seconds).
* A launched replica is unusable for `startup_s` seconds, then becomes
  active with an EMPTY prefix cache. `startup_s` is the cold-start time,
  measured on real GPUs: 402 s for a first start on a new machine, 255 s with
  the model on disk but no compile caches, 61 s with shipped compile caches.
* Serving inside a replica uses the same models as sim/engine.py: by default
  first-come-first-served prefill whose time depends on uncached tokens, and
  background decoding that slows the next prefill; with `FleetConfig.step`
  set, vLLM's step-by-step engine (sim/stepengine.py), the model that was
  checked against the real testbed.
* Removing a replica first drains it: it takes no new requests, finishes the
  ones it holds, then stops. Its cache is lost.

Routing uses the same `Policy` objects as the rest of the project (by default
llm-d's weighted scorer), over the active replicas only. Every replica slot
has a fixed id so the routing index stays consistent; a slot is reused only
after its replica has stopped, and its index view is cleared then.

Admission is the same as sim/engine.py: per-replica queue bound, one global
FIFO queue, rejection after a deadline.
"""

from __future__ import annotations

import heapq
import itertools
import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from router.index import PrefixIndex
from router.policy import LlmdWeighted, Policy, ReplicaState
from sim.cache import LRUBlockCache
from sim.engine import CostModel
from sim.stepengine import StepModel, StepReplica
from sim.workload import Request

STARTING, ACTIVE, DRAINING, STOPPED = "starting", "active", "draining", "stopped"


@dataclass(frozen=True)
class FleetConfig:
    initial_replicas: int = 2
    min_replicas: int = 1
    max_replicas: int = 16
    startup_s: float = 255.0
    cache_blocks: int = 2900
    max_queue: int = 16
    admission_deadline_s: float = 30.0
    tick_s: float = 15.0
    cost: CostModel = field(default_factory=CostModel)
    # If set, replicas run vLLM's step-by-step engine and `cost` is not used.
    # `block_tokens` (tokens per block of a request's chain) is then required;
    # `hit_group` is how many chain blocks make one KV block.
    step: StepModel | None = None
    block_tokens: int = 0
    hit_group: int = 1


@dataclass
class FleetView:
    """What the autoscaler sees at a tick."""

    now: float
    active: int
    starting: int
    draining: int
    waiting_per_active: float  # mean queued requests per active replica
    global_waiting: int  # requests held in the admission queue
    busy_fraction: float  # share of the last tick the active replicas spent in prefill
    arrival_rate: float  # requests/s over the last tick
    rate_history: list[float]  # arrival rate of every completed tick, oldest first


class Autoscaler(ABC):
    name = "autoscaler"

    @abstractmethod
    def desired(self, view: FleetView, cfg: FleetConfig) -> int:
        """Replicas the fleet should have (active + starting) after this tick."""


@dataclass
class Static(Autoscaler):
    n: int
    name: str = "static"

    def desired(self, view: FleetView, cfg: FleetConfig) -> int:
        return self.n


@dataclass
class Threshold(Autoscaler):
    """Reactive rule in the style of KEDA / the vLLM production stack.

    Scale out by `step` when the mean queue per active replica exceeds
    `queue_hi` (at most once per `cooldown_out_s`). Scale in by one when the
    active replicas have been less than `util_lo` busy for `stable_in_s`.
    """

    queue_hi: float = 5.0
    util_lo: float = 0.3
    cooldown_out_s: float = 60.0
    stable_in_s: float = 300.0
    step: int = 1
    name: str = "threshold"
    _last_out: float = -math.inf
    _low_since: float | None = None

    def desired(self, view: FleetView, cfg: FleetConfig) -> int:
        current = view.active + view.starting
        pressure = view.waiting_per_active > self.queue_hi or view.global_waiting > 0
        if pressure and view.now - self._last_out >= self.cooldown_out_s:
            self._last_out = view.now
            self._low_since = None
            return current + self.step
        if view.busy_fraction < self.util_lo and view.starting == 0:
            if self._low_since is None:
                self._low_since = view.now
            elif view.now - self._low_since >= self.stable_in_s:
                self._low_since = view.now
                return current - 1
        else:
            self._low_since = None
        return current


@dataclass
class Predictive(Autoscaler):
    """Provision for the load expected once a new replica could be ready.

    The arrival rate `startup_s` ahead is extrapolated from the recent trend,
    and the larger of that and the recent peak is turned into replicas with
    `per_replica_rps` (the rate one replica sustains at the latency target)
    and `headroom`. Because the look-ahead equals the startup time, a slower
    cold start makes the policy act earlier and provision more.
    """

    per_replica_rps: float
    headroom: float = 1.2
    window_ticks: int = 8
    scale_in_delay_s: float = 300.0
    name: str = "predictive"
    _above_since: float | None = None

    def desired(self, view: FleetView, cfg: FleetConfig) -> int:
        hist = view.rate_history[-self.window_ticks:] or [view.arrival_rate]
        recent_peak = max(hist)
        slope = (hist[-1] - hist[0]) / (cfg.tick_s * max(len(hist) - 1, 1))
        ahead = hist[-1] + max(slope, 0.0) * cfg.startup_s
        need = math.ceil(max(recent_peak, ahead) * self.headroom / self.per_replica_rps)
        current = view.active + view.starting
        if need >= current:
            self._above_since = None
            return need
        # Scale in slowly: only after the lower target has held for a while.
        if self._above_since is None:
            self._above_since = view.now
            return current
        if view.now - self._above_since >= self.scale_in_delay_s:
            self._above_since = view.now
            return current - 1
        return current


@dataclass
class Replica:
    slot: int
    launched: float
    ready_at: float
    cache: LRUBlockCache
    state: str = STARTING
    stopped_at: float | None = None
    waiting: deque[Request] = field(default_factory=deque)
    in_service: bool = False
    decoding: int = 0
    active_blocks: int = 0
    busy_in_tick: float = 0.0
    engine: StepReplica | None = None  # set when the fleet uses the step-by-step model

    @property
    def queue_len(self) -> int:
        """What the router sees as this replica's queue."""
        if self.engine is not None:
            return self.engine.router_waiting  # vLLM's num_requests_waiting
        return len(self.waiting) + (1 if self.in_service else 0)

    @property
    def n_waiting(self) -> int:
        """Waiting requests as an autoscaler reads them from the replica's metrics."""
        return self.engine.router_waiting if self.engine is not None else len(self.waiting)

    @property
    def load(self) -> int:
        """Requests this replica holds, in any state."""
        if self.engine is not None:
            return len(self.engine.waiting) + len(self.engine.running)
        return self.queue_len + self.decoding

    def idle(self) -> bool:
        if self.engine is not None:
            return self.engine.idle
        return not self.waiting and not self.in_service and self.decoding == 0


@dataclass
class Served:
    rid: int
    arrival: float
    replica: int | None = None
    ttft: float | None = None
    finish: float | None = None
    prompt_blocks: int = 0
    hit_blocks: int = 0
    rejected: bool = False
    replica_age_s: float | None = None  # how long the replica had been active


@dataclass
class FleetResult:
    outcomes: list[Served]
    gpu_seconds: float
    timeline: list[tuple[float, int, int, float]]  # (time, active, starting, arrival rate)
    launches: int
    stops: int
    horizon_s: float


_ARRIVE, _DONE, _DECODED, _READY, _TICK = 3, 0, 1, 2, 4
_STEP = -1  # an engine step ends; sorts first, so capacity frees before arrivals


def simulate_fleet(
    trace: Sequence[Request],
    scaler: Autoscaler,
    cfg: FleetConfig,
    make_policy: Callable[[FleetConfig], Policy] | None = None,
) -> FleetResult:
    if not trace:
        return FleetResult([], 0.0, [], 0, 0, 0.0)
    if not 0 < cfg.min_replicas <= cfg.initial_replicas <= cfg.max_replicas:
        raise ValueError("need 0 < min_replicas <= initial_replicas <= max_replicas")
    if cfg.step is not None and cfg.block_tokens <= 0:
        raise ValueError("the step engine needs FleetConfig.block_tokens")
    policy = (make_policy or (lambda c: LlmdWeighted(c.max_queue, c.max_replicas,
                                                     lru_blocks=c.cache_blocks)))(cfg)
    index: PrefixIndex | None = getattr(policy, "index", None)

    slots: list[Replica | None] = [None] * cfg.max_replicas
    out = {r.rid: Served(r.rid, r.arrival, prompt_blocks=len(r.chain)) for r in trace}
    seq = itertools.count()
    ev: list[tuple[float, int, int, object]] = []
    for r in trace:
        heapq.heappush(ev, (r.arrival, _ARRIVE, next(seq), r))
    admission: deque[Request] = deque()
    launches = stops = 0
    gpu_seconds = 0.0
    timeline: list[tuple[float, int, int, float]] = []
    rate_history: list[float] = []
    arrivals_in_tick = 0
    end_of_trace = trace[-1].arrival

    def replicas(state: str | None = None) -> list[Replica]:
        return [r for r in slots if r is not None and (state is None or r.state == state)]

    def launch(now: float, ready_now: bool = False) -> None:
        nonlocal launches
        slot = next((i for i, r in enumerate(slots) if r is None or r.state == STOPPED), None)
        if slot is None:
            return
        if index is not None:
            index.reconcile(slot, [])
        rep = Replica(slot, now, now if ready_now else now + cfg.startup_s,
                      LRUBlockCache(cfg.cache_blocks))
        if cfg.step is not None:
            rep.engine = StepReplica(cfg.step, rep.cache, cfg.block_tokens, cfg.hit_group)
        if ready_now:
            rep.state = ACTIVE
        else:
            heapq.heappush(ev, (rep.ready_at, _READY, next(seq), rep))
        slots[slot] = rep
        launches += 1

    def stop(rep: Replica, now: float) -> None:
        nonlocal stops, gpu_seconds
        rep.state = STOPPED
        rep.stopped_at = now
        gpu_seconds += now - rep.launched
        stops += 1
        if index is not None:
            index.reconcile(rep.slot, [])

    def kv_usage(r: Replica) -> float:
        if r.engine is not None:
            return min(1.0, r.engine.router_tokens / (cfg.cache_blocks * cfg.block_tokens))
        return min(1.0, r.active_blocks / cfg.cache_blocks)

    def states() -> list[ReplicaState]:
        return [ReplicaState(r.slot, r.queue_len, healthy=True, kv_usage=kv_usage(r))
                for r in replicas(ACTIVE)]

    def run_step(rep: Replica, now: float) -> None:
        """Start the replica's next engine step, if it has work and is between steps."""
        assert rep.engine is not None
        if rep.engine.busy:
            return
        before = rep.engine.prefill_s
        took = rep.engine.begin_step(now)
        if took is not None:
            # Only the prompt work counts as busy, as in the other engine: a replica that
            # is decoding is in a step all the time, however little load it has.
            rep.busy_in_tick += rep.engine.prefill_s - before
            heapq.heappush(ev, (now + took, _STEP, next(seq), rep))

    def start_next(rep: Replica, now: float) -> None:
        if rep.in_service or not rep.waiting:
            return
        req = rep.waiting.popleft()
        hit = rep.cache.match(req.chain)
        per_block = req.prompt_tokens / max(len(req.chain), 1)
        cached = min(req.prompt_tokens, int(hit * per_block))
        pf = cfg.cost.prefill_time(req.prompt_tokens - cached, cached, rep.decoding)
        dec = req.output_tokens * cfg.cost.decode_step_s
        rep.cache.store(req.chain)
        rep.in_service = True
        rep.active_blocks += len(req.chain)
        rep.busy_in_tick += pf
        o = out[req.rid]
        o.ttft, o.finish, o.hit_blocks = now - req.arrival + pf, now + pf + dec, hit
        heapq.heappush(ev, (now + pf, _DONE, next(seq), (rep, dec, len(req.chain))))

    def route(req: Request, now: float) -> bool:
        st = states()
        if not st:
            return False
        rid = policy.choose(req.chain, st)
        if rid is None:
            return False
        rep = slots[rid]
        assert rep is not None and rep.state == ACTIVE, "routed to a replica that is not active"
        assert rep.queue_len < cfg.max_queue, "policy returned an ineligible replica"
        assert out[req.rid].replica is None, "request assigned twice"
        o = out[req.rid]
        o.replica, o.replica_age_s = rid, now - rep.ready_at
        policy.on_routed(rid, req.chain)
        if rep.engine is not None:
            rep.engine.submit(req, now)
            run_step(rep, now)
        else:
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

    def maybe_stop(rep: Replica, now: float) -> None:
        if rep.state == DRAINING and rep.idle():
            stop(rep, now)

    def pick_victim() -> Replica | None:
        # Prefer a replica still starting (no cache yet); otherwise the active
        # replica holding the least work, newest first on ties.
        starting = replicas(STARTING)
        if starting:
            return max(starting, key=lambda r: r.launched)
        active = replicas(ACTIVE)
        if len(active) <= cfg.min_replicas:
            return None
        return min(active, key=lambda r: (r.load, -r.ready_at))

    for _ in range(cfg.initial_replicas):
        launch(trace[0].arrival, ready_now=True)
    t0 = trace[0].arrival
    heapq.heappush(ev, (t0 + cfg.tick_s, _TICK, next(seq), None))

    while ev:
        now, kind, _, payload = heapq.heappop(ev)
        if kind == _ARRIVE:
            assert isinstance(payload, Request)
            arrivals_in_tick += 1
            if admission or not route(payload, now):
                admission.append(payload)
                drain_admission(now)
        elif kind == _STEP:
            assert isinstance(payload, Replica) and payload.engine is not None
            assert cfg.step is not None
            first, finished = payload.engine.end_step()
            for s in first:
                o = out[s.req.rid]
                o.hit_blocks = s.hit_blocks
                o.ttft = (now - s.req.arrival
                          + cfg.step.overhead(len(payload.engine.running)))
            for s in finished:
                out[s.req.rid].finish = now
            run_step(payload, now)
            drain_admission(now)
            maybe_stop(payload, now)
        elif kind == _DONE:
            assert isinstance(payload, tuple)
            rep, dec, blocks = payload
            assert isinstance(rep, Replica) and isinstance(dec, float) and isinstance(blocks, int)
            rep.in_service = False
            rep.decoding += 1
            heapq.heappush(ev, (now + dec, _DECODED, next(seq), (rep, blocks)))
            start_next(rep, now)
            drain_admission(now)
        elif kind == _DECODED:
            assert isinstance(payload, tuple)
            rep, blocks = payload
            assert isinstance(rep, Replica) and isinstance(blocks, int)
            rep.decoding -= 1
            rep.active_blocks -= blocks
            maybe_stop(rep, now)
        elif kind == _READY:
            assert isinstance(payload, Replica)
            if payload.state == STARTING:
                payload.state = ACTIVE
                drain_admission(now)
        else:  # _TICK
            active = replicas(ACTIVE)
            rate = arrivals_in_tick / cfg.tick_s
            arrivals_in_tick = 0
            view = FleetView(
                now=now,
                active=len(active),
                starting=len(replicas(STARTING)),
                draining=len(replicas(DRAINING)),
                waiting_per_active=(sum(r.n_waiting for r in active) / len(active)
                                    if active else math.inf),
                global_waiting=len(admission),
                busy_fraction=(sum(min(r.busy_in_tick, cfg.tick_s) for r in active)
                               / (cfg.tick_s * len(active)) if active else 1.0),
                arrival_rate=rate,
                rate_history=list(rate_history),
            )
            rate_history.append(rate)
            for a_rep in active:
                a_rep.busy_in_tick = 0.0
            target = max(cfg.min_replicas, min(cfg.max_replicas, scaler.desired(view, cfg)))
            current = view.active + view.starting
            for _ in range(target - current):
                launch(now)
            for _ in range(current - target):
                victim = pick_victim()
                if victim is None:
                    break
                if victim.state == STARTING:
                    stop(victim, now)
                else:
                    victim.state = DRAINING
                    maybe_stop(victim, now)
            timeline.append((now, len(replicas(ACTIVE)), len(replicas(STARTING)), rate))
            drain_admission(now)
            if now < end_of_trace or admission:
                heapq.heappush(ev, (now + cfg.tick_s, _TICK, next(seq), None))

    horizon = max([end_of_trace] + [o.finish or 0.0 for o in out.values()])
    for left_on in replicas():
        if left_on.state != STOPPED:
            gpu_seconds += horizon - left_on.launched
    for req in admission:
        out[req.rid].rejected = True
    return FleetResult([out[r.rid] for r in trace], gpu_seconds, timeline, launches, stops,
                       horizon - t0)


@dataclass(frozen=True)
class FleetSummary:
    n: int
    rejected: int
    ttft_p50: float
    ttft_p99: float
    slo_attainment: float  # share of all requests (rejected count as misses) within the SLO
    gpu_hours: float
    mean_replicas: float
    hit_rate: float
    launches: int


def summarize_fleet(res: FleetResult, slo_s: float, warmup_frac: float = 0.0) -> FleetSummary:
    skip = int(len(res.outcomes) * warmup_frac)
    window = res.outcomes[skip:]
    served = [o for o in window if not o.rejected and o.ttft is not None]
    ttfts = sorted(o.ttft for o in served if o.ttft is not None)

    def pct(p: float) -> float:
        if not ttfts:
            return math.nan
        return ttfts[min(len(ttfts) - 1, max(0, math.ceil(p / 100 * len(ttfts)) - 1))]

    ok = sum(1 for t in ttfts if t <= slo_s)
    hits = sum(o.hit_blocks for o in served)
    blocks = sum(o.prompt_blocks for o in served)
    return FleetSummary(
        n=len(window),
        rejected=sum(1 for o in window if o.rejected),
        ttft_p50=pct(50),
        ttft_p99=pct(99),
        slo_attainment=ok / len(window) if window else math.nan,
        gpu_hours=res.gpu_seconds / 3600.0,
        mean_replicas=res.gpu_seconds / res.horizon_s if res.horizon_s > 0 else math.nan,
        hit_rate=hits / blocks if blocks else 0.0,
        launches=res.launches,
    )
