"""The step-by-step vLLM engine model (sim/stepengine.py) and its use in both simulators."""

from __future__ import annotations

from router.blocks import chain_from_ids
from sim.cache import LRUBlockCache
from sim.engine import SimConfig, simulate
from sim.fleet import FleetConfig, Static, Threshold, simulate_fleet
from sim.policies import least_loaded
from sim.stepengine import StepModel, StepReplica
from sim.workload import Request

FAST = StepModel(step_base_s=0.01, prefill_s_per_token=0.0001, decode_s_per_seq=0.0, overhead_s=0.0)


def request(rid: int, t: float, shared: int, blocks: int = 5, block_tokens: int = 576,
            out: int = 4, extra: int = 0) -> Request:
    ids = [1000 + j for j in range(shared)] + [10**6 + rid * 100 + j for j in range(blocks - shared)]
    return Request(rid, t, tuple(chain_from_ids(ids)), blocks * block_tokens + extra, out, 0)


def drain(rep: StepReplica) -> list[tuple[int, int, int]]:
    """Run steps until idle; returns (prompt tokens, decodes, first tokens) per step."""
    steps = []
    while rep.begin_step(0.0) is not None:
        assert rep._exec is not None
        prefill, decodes = rep._exec.prefill, rep._exec.decoding
        first, _ = rep.end_step()
        steps.append((prefill, decodes, len(first)))
    return steps


def test_a_step_never_exceeds_the_token_budget_and_every_token_is_computed_once() -> None:
    rep = StepReplica(StepModel(token_budget=2048), LRUBlockCache(10_000), 576)
    for i in range(6):
        rep.submit(request(i, 0.0, shared=0))
    steps = drain(rep)
    assert all(prefill + decodes <= 2048 for prefill, decodes, _ in steps)
    assert sum(prefill for prefill, _, _ in steps) == 6 * 5 * 576
    assert sum(first for _, _, first in steps) == 6
    assert rep.idle


def test_prefill_chunks_end_on_block_boundaries_when_aligned() -> None:
    rep = StepReplica(StepModel(token_budget=2048, chunk_align=576), LRUBlockCache(10_000), 576)
    rep.submit(request(0, 0.0, shared=0, extra=124))  # 3,004 tokens, like the testbed prompts
    steps = drain(rep)
    # 3 blocks (the most that fit in 2,048), then up to the last boundary, then the tail.
    assert [prefill for prefill, _, _ in steps[:3]] == [1728, 1152, 124]
    assert steps[2][2] == 1  # the first token comes out with the last chunk


def test_a_cached_prefix_costs_no_budget_and_is_reused_only_once_computed() -> None:
    rep = StepReplica(StepModel(token_budget=10_000), LRUBlockCache(10_000), 576)
    rep.submit(request(0, 0.0, shared=2))
    rep.submit(request(1, 0.0, shared=2))  # admitted in the same step: nothing is cached yet
    rep.begin_step(0.0)
    assert [s.hit_blocks for s in rep.running] == [0, 0]
    rep.end_step()
    rep.submit(request(2, 0.0, shared=2))
    drain(rep)
    assert rep.last_hit_blocks == 2


MAMBA = StepModel(token_budget=2048, chunk_align=576, checkpoints=True)


def chunks(rep: StepReplica, req: Request) -> tuple[int, list[int]]:
    """Serve one request alone; returns (blocks reused, prompt tokens per step)."""
    rep.submit(req)
    steps = drain(rep)
    assert rep.idle
    return rep.last_hit_blocks, [prefill for prefill, _, _ in steps if prefill]


def test_with_checkpoints_the_third_request_is_the_first_to_reuse_a_prefix() -> None:
    rep = StepReplica(MAMBA, LRUBlockCache(10_000), 576)
    served = [chunks(rep, request(i, 0.0, shared=2, extra=124)) for i in range(4)]
    assert [hit for hit, _ in served] == [0, 0, 2, 2]
    assert served[0][1] == [1728, 1152, 124]  # alone: three blocks, to the last boundary, tail
    assert served[1][1] == [1152, 1728, 124]  # stops at the junction to leave a checkpoint
    assert served[2][1] == [1728, 124]  # resumes from the junction


def test_with_checkpoints_a_repeated_prompt_resumes_from_its_last_block_boundary() -> None:
    rep = StepReplica(MAMBA, LRUBlockCache(10_000), 576)
    same = request(7, 0.0, shared=0, extra=124)
    assert chunks(rep, same) == (0, [1728, 1152, 124])
    assert chunks(rep, same) == (5, [124])


def test_a_request_waits_when_less_than_one_block_of_budget_is_left() -> None:
    rep = StepReplica(MAMBA, LRUBlockCache(10_000), 576)
    rep.submit(request(0, 0.0, shared=0))  # takes 1,728 of 2,048
    rep.submit(request(1, 0.0, shared=0))  # 320 left: less than a block
    rep.begin_step(0.0)
    assert len(rep.running) == 1 and len(rep.waiting) == 1


def test_at_most_max_seqs_sequences_run_at_once() -> None:
    rep = StepReplica(StepModel(token_budget=100_000, max_seqs=3), LRUBlockCache(10_000), 576)
    for i in range(8):
        rep.submit(request(i, 0.0, shared=0, out=10))
    while rep.begin_step(0.0) is not None:
        assert len(rep.running) <= 3
        rep.end_step()
    assert rep.idle


def test_fixed_fleet_with_the_step_engine_serves_every_request_once() -> None:
    trace = [request(i, 0.05 * i, shared=2, out=8, extra=124) for i in range(200)]
    cfg = SimConfig(n_replicas=2, cache_blocks=1000, max_queue=10**9, block_tokens=576,
                    step=StepModel(chunk_align=576, checkpoints=True))
    out = simulate(trace, least_loaded(), cfg)
    assert len(out) == 200 and not any(o.rejected for o in out)
    for o in out:
        assert o.ttft is not None and o.finish is not None and o.replica in (0, 1)
        assert o.ttft > 0 and o.finish >= o.arrival + o.ttft - 1e-9
    assert out == simulate(trace, least_loaded(), cfg)  # deterministic


def test_autoscaled_fleet_with_the_step_engine_serves_every_request_once() -> None:
    trace = [request(i, 0.05 * i, shared=2, out=8, extra=124) for i in range(300)]
    cfg = FleetConfig(initial_replicas=2, min_replicas=1, max_replicas=4, startup_s=5.0,
                      cache_blocks=1000, max_queue=10**9, tick_s=1.0, block_tokens=576,
                      step=StepModel(chunk_align=576, checkpoints=True))
    res = simulate_fleet(trace, Static(3), cfg)
    assert len(res.outcomes) == 300 and not any(o.rejected for o in res.outcomes)
    assert all(o.ttft is not None and o.finish is not None for o in res.outcomes)
    assert res.gpu_seconds > 0 and res.launches >= 3


def test_plan_ahead_makes_a_request_that_arrives_mid_step_wait_one_more_step() -> None:
    def first_token_step(plan_ahead: bool) -> int:
        model = StepModel(token_budget=10_000, plan_ahead=plan_ahead)
        rep = StepReplica(model, LRUBlockCache(10_000), 576)
        rep.submit(request(0, 0.0, shared=0, out=50))
        rep.begin_step(0.0)  # step 1 runs; with plan_ahead step 2 is planned already
        rep.submit(request(1, 0.0, shared=0, out=50))  # arrives while step 1 runs
        step = 1
        while True:
            first, _ = rep.end_step()
            if any(s.req.rid == 1 for s in first):
                return step
            rep.begin_step(0.0)
            step += 1

    assert first_token_step(plan_ahead=False) == 2
    assert first_token_step(plan_ahead=True) == 3


def test_plan_ahead_produces_the_same_tokens_in_the_same_number_of_steps_when_alone() -> None:
    for plan_ahead in (False, True):
        rep = StepReplica(StepModel(token_budget=2048, plan_ahead=plan_ahead),
                          LRUBlockCache(10_000), 576)
        rep.submit(request(0, 0.0, shared=0, out=10))
        steps = drain(rep)
        assert sum(prefill for prefill, _, _ in steps) == 5 * 576
        assert len(steps) == 2 + 9  # two prefill chunks (the second gives token 1), nine decodes
        assert rep.idle


def test_the_engine_sees_a_mid_step_arrival_only_when_that_step_returns() -> None:
    model = StepModel(token_budget=10_000, step_base_s=1.0, prefill_s_per_token=0.0)
    rep = StepReplica(model, LRUBlockCache(10_000), 576)
    rep.submit(request(0, 0.0, shared=0, out=50), 0.0)
    assert rep.begin_step(0.0) == 1.0  # the step returns at t = 1
    rep.submit(request(1, 0.4, shared=0, out=50), 0.4)
    rep.end_step()
    rep.begin_step(1.0)
    seen = {s.req.rid: s.seen for s in rep.running}
    assert seen == {0: 0.0, 1: 1.0}  # not 0.4: vLLM's queue clock starts at 1.0


def test_with_metrics_per_step_a_router_sees_the_queue_as_of_the_last_step_end() -> None:
    def waiting_seen_by_router(per_step: bool) -> list[int]:
        model = StepModel(token_budget=2048, chunk_align=576, metrics_per_step=per_step,
                          step_base_s=1.0, prefill_s_per_token=0.0)
        rep = StepReplica(model, LRUBlockCache(10_000), 576)
        seen = []
        rep.submit(request(0, 0.0, shared=0), 0.0)
        rep.begin_step(0.0)  # request 0 takes 1,728 of the 2,048 tokens
        for i in (1, 2, 3):
            rep.submit(request(i, 0.5, shared=0), 0.5)  # arrive while the step runs
        seen.append(rep.router_waiting)
        rep.end_step()
        seen.append(rep.router_waiting)  # the engine has not read its inbox yet
        rep.begin_step(1.0)  # request 0's last 1,152 tokens, and request 1's first block
        rep.end_step()
        seen.append(rep.router_waiting)
        return seen

    assert waiting_seen_by_router(per_step=False) == [3, 3, 2]
    assert waiting_seen_by_router(per_step=True) == [0, 0, 2]


def test_step_counters_tell_token_steps_and_first_token_steps_apart() -> None:
    rep = StepReplica(StepModel(token_budget=2048, chunk_align=576), LRUBlockCache(10_000), 576)
    rep.submit(request(0, 0.0, shared=0, out=3))  # 2,880 tokens: chunks of 1,728 and 1,152
    steps = drain(rep)
    assert [prefill for prefill, _, _ in steps] == [1728, 1152, 0, 0]
    assert rep.n_steps == 4
    assert rep.n_token_steps == 3  # the first chunk gives no token
    assert rep.n_first_steps == 1


def test_a_request_waits_for_a_junction_another_one_is_computing_and_then_reuses_it() -> None:
    # What vLLM's scheduler log shows (results/engine_trace): the third request with a
    # prefix arrives while the second is still computing the junction checkpoint. It is
    # not admitted, and once that step has returned it reuses the checkpoint.
    rep = StepReplica(MAMBA, LRUBlockCache(10_000), 576)
    assert chunks(rep, request(0, 0.0, shared=2, extra=124)) == (0, [1728, 1152, 124])
    rep.submit(request(1, 0.0, shared=2, extra=124))
    first = rep.plan(0.0)  # the second request: stops at the junction (1,152 tokens)
    assert first is not None and [n for _, n in first.items] == [1152]
    rep.submit(request(2, 0.0, shared=2, extra=124))
    second = rep.plan(0.0)  # the junction is planned, but its step has not returned
    assert second is not None and [s.req.rid for s, _ in second.items] == [1]
    assert [r.rid for r in rep.waiting] == [2]
    rep.retire(first)
    third = rep.plan(0.0)
    assert third is not None
    assert [(s.req.rid, s.hit_blocks, n) for s, n in third.items if s.req.rid == 2] == [(2, 2, 1728)]


POOL = StepModel(token_budget=2048, chunk_align=576, checkpoints=True, kv_blocks=40,
                 mamba_groups=3)


def test_the_pool_overwrites_what_was_freed_longest_ago_and_nothing_that_is_in_use() -> None:
    rep = StepReplica(POOL, LRUBlockCache(10_000), 576)
    # Three requests share a prefix; after them it is cached with its checkpoint.
    for i in range(3):
        chunks(rep, request(i, 0.0, shared=2, extra=124))
    assert chunks(rep, request(3, 0.0, shared=2, extra=124))[0] == 2
    # Each unrelated request needs 6 + 3 blocks while it runs and leaves 5 + 3 cached;
    # 40 blocks hold only a few of those, so the old prefix is overwritten.
    for i in range(10, 16):
        chunks(rep, request(i, 0.0, shared=0, extra=124))
    assert rep._pool_used == 0 and rep._pool_cached <= POOL.kv_blocks
    assert chunks(rep, request(4, 0.0, shared=2, extra=124))[0] == 0
    # The blocks of a prefix that a running sequence holds are not overwritten, whatever
    # arrives. Its checkpoint, which nobody holds, is: the next request still finds the
    # blocks and recomputes up to the junction to leave a new checkpoint.
    rep = StepReplica(POOL, LRUBlockCache(10_000), 576)
    for i in range(3):
        chunks(rep, request(i, 0.0, shared=2, extra=124))
    rep.submit(request(5, 0.0, shared=2, out=400, extra=124))  # stays in the engine
    rep.end_step() if rep.begin_step(0.0) is not None else None
    for i in range(20, 23):
        rep.submit(request(i, 0.0, shared=0, extra=124))
    for _ in range(40):
        if rep.begin_step(0.0) is None:
            break
        rep.end_step()
    rep.submit(request(6, 0.0, shared=2, extra=124))
    rep.end_step() if rep.begin_step(0.0) is not None else None
    assert [(s.hit_blocks, s.junction) for s in rep.running if s.req.rid == 6] == [(0, 1152)]


def test_a_full_pool_makes_new_requests_wait_instead_of_overcommitting() -> None:
    rep = StepReplica(StepModel(token_budget=100_000, kv_blocks=20, mamba_groups=3),
                      LRUBlockCache(10_000), 576)
    for i in range(4):  # 6 + 3 blocks each: only two fit at a time
        rep.submit(request(i, 0.0, shared=0, out=8, extra=124))
    most = 0
    while rep.begin_step(0.0) is not None:
        most = max(most, len(rep.running))
        assert rep._pool_used + rep._pool_cached <= 20
        rep.end_step()
    assert most == 2 and rep.idle


def test_prefill_time_counts_prompt_tokens_only() -> None:
    rep = StepReplica(FAST, LRUBlockCache(10_000), 576)
    rep.submit(request(0, 0.0, shared=0, out=50))
    steps = drain(rep)
    assert len(steps) > 40  # mostly decode steps
    assert abs(rep.prefill_s - 5 * 576 * FAST.prefill_s_per_token) < 1e-9


def test_a_replica_that_is_only_decoding_does_not_look_busy_to_the_autoscaler() -> None:
    # One request a second with 200-token answers keeps both replicas in a step all the
    # time, but prompt work is a small share of it, so the threshold rule scales in.
    trace = [request(i, 1.0 * i, shared=2, out=200) for i in range(120)]
    cfg = FleetConfig(initial_replicas=2, min_replicas=1, max_replicas=2, startup_s=0.0,
                      cache_blocks=1000, max_queue=10**9, tick_s=15.0, block_tokens=576,
                      step=StepModel(chunk_align=576, checkpoints=True))
    res = simulate_fleet(trace, Threshold(queue_hi=50.0, stable_in_s=30.0, util_lo=0.3), cfg)
    assert res.stops >= 1
    assert len(res.outcomes) == 120 and all(o.ttft is not None for o in res.outcomes)
