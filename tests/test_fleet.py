"""The autoscaled-fleet simulator: invariants and autoscaler behaviour."""

from __future__ import annotations

import math

import pytest

from router.blocks import chain_from_ids
from sim.fleet import (FleetConfig, FleetView, Predictive, Static, Threshold, simulate_fleet,
                       summarize_fleet)
from sim.workload import Request, SharedPrefixSpec, varying_trace

SPEC = SharedPrefixSpec(prompt_tokens=2048, sharing=0.5, n_apps=8, output_tokens=50, seed=3)


def step_load(lo: float, hi: float, t_on: float, t_off: float):  # type: ignore[no-untyped-def]
    return lambda t: hi if t_on <= t < t_off else lo


def spike_trace(seed: int = 3) -> list[Request]:
    spec = SharedPrefixSpec(prompt_tokens=2048, sharing=0.5, n_apps=8, output_tokens=50,
                            seed=seed)
    return varying_trace(step_load(0.5, 6.0, 600, 1500), 2400, 6.0, spec)


def test_varying_trace_follows_the_rate_and_is_deterministic() -> None:
    tr = spike_trace()
    assert tr == spike_trace() and tr != spike_trace(seed=4)
    assert [r.rid for r in tr] == list(range(len(tr)))
    assert all(a.arrival <= b.arrival for a, b in zip(tr, tr[1:]))
    low = sum(1 for r in tr if r.arrival < 600) / 600
    high = sum(1 for r in tr if 600 <= r.arrival < 1500) / 900
    assert 0.3 < low < 0.8 and 5.0 < high < 7.0
    with pytest.raises(ValueError):
        varying_trace(lambda t: 2.0, 10, 1.0, SPEC)


def test_static_fleet_pays_for_every_replica_all_the_time() -> None:
    tr = varying_trace(lambda t: 0.5, 600, 0.5, SPEC)
    cfg = FleetConfig(initial_replicas=3, min_replicas=1, max_replicas=8)
    res = simulate_fleet(tr, Static(3), cfg)
    assert res.launches == 3 and res.stops == 0
    assert math.isclose(res.gpu_seconds, 3 * res.horizon_s, rel_tol=1e-9)
    s = summarize_fleet(res, slo_s=2.0)
    assert s.rejected == 0 and s.n == len(tr) and 0 < s.ttft_p50 < 2.0
    assert math.isclose(s.mean_replicas, 3.0, rel_tol=1e-9)


def test_new_replicas_take_no_requests_before_they_are_ready() -> None:
    tr = spike_trace()
    cfg = FleetConfig(initial_replicas=1, min_replicas=1, max_replicas=8, startup_s=255.0)
    res = simulate_fleet(tr, Threshold(), cfg)
    assert res.launches > 1
    # Every served request went to a replica that had already finished starting.
    assert all(o.replica_age_s is not None and o.replica_age_s >= 0
               for o in res.outcomes if not o.rejected)
    # The first scale-out cannot help before startup_s has passed.
    first_launch_tick = next(t for t, a, st, _ in res.timeline if st > 0)
    assert all(a == 1 for t, a, st, _ in res.timeline if t < first_launch_tick + 255.0 - 1e-6)


def test_threshold_scales_out_in_the_spike_and_back_in_after() -> None:
    tr = spike_trace()
    cfg = FleetConfig(initial_replicas=1, min_replicas=1, max_replicas=10, startup_s=61.0)
    res = simulate_fleet(tr, Threshold(stable_in_s=120.0), cfg)
    peak = max(a + st for _, a, st, _ in res.timeline)
    end = res.timeline[-1][1] + res.timeline[-1][2]
    assert peak >= 4 and end < peak
    assert res.stops >= 1
    # Each request is served once or rejected, never both, never twice.
    assert all((o.ttft is None) == o.rejected for o in res.outcomes)


def test_faster_startup_gives_better_latency_for_the_same_policy() -> None:
    tr = spike_trace()
    results = {}
    for startup in (61.0, 402.0):
        cfg = FleetConfig(initial_replicas=1, min_replicas=1, max_replicas=10,
                          startup_s=startup)
        results[startup] = summarize_fleet(simulate_fleet(tr, Threshold(), cfg), slo_s=2.0)
    assert results[61.0].slo_attainment > results[402.0].slo_attainment


def test_predictive_looks_further_ahead_when_startup_is_slow() -> None:
    view = FleetView(now=1000.0, active=2, starting=0, draining=0, waiting_per_active=0.0,
                     global_waiting=0, busy_fraction=0.5, arrival_rate=2.0,
                     rate_history=[1.0, 1.25, 1.5, 1.75, 2.0])
    p = Predictive(per_replica_rps=1.0, headroom=1.0, window_ticks=5)
    fast = p.desired(view, FleetConfig(startup_s=15.0, tick_s=15.0))
    slow = p.desired(view, FleetConfig(startup_s=300.0, tick_s=15.0))
    assert fast == 3 and slow == 7  # 2.0 + 0.25/15*15 -> 2.25; 2.0 + (1/60)*300 -> 7


def test_routing_keeps_prefix_locality_inside_the_fleet() -> None:
    a = tuple(chain_from_ids(list(range(64))))
    tr = [Request(i, float(i), a, 64 * 16, 10, app=0) for i in range(20)]
    cfg = FleetConfig(initial_replicas=2, min_replicas=2, max_replicas=2)
    res = simulate_fleet(tr, Static(2), cfg)
    used = {o.replica for o in res.outcomes}
    assert len(used) == 1  # one replica keeps the shared prompt; it is never overloaded here
    assert sum(o.hit_blocks for o in res.outcomes) == 64 * 19


def test_bad_config_is_rejected() -> None:
    with pytest.raises(ValueError):
        simulate_fleet(spike_trace(), Static(2), FleetConfig(initial_replicas=5, max_replicas=4))
    assert simulate_fleet([], Static(1), FleetConfig()).launches == 0
