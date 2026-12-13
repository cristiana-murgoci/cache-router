"""The real router: admission/dispatch unit tests and end-to-end HTTP tests
against the mock vLLM backend (no GPU, loopback sockets only)."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from router.blocks import BLOCK_SIZE, chain_from_ids
from router.dispatch import Dispatcher, Overloaded
from router.index import PrefixIndex
from router.mock_backend import MockBackend, MockConfig
from router.policy import LeastLoaded, PrefixAware
from router.server import Router, RouterConfig, build_policy, prompt_tokens
from router.tokenize import WordTokenizer

Client = TestClient[Any, Any]
FAST = MockConfig(prefill_overhead_s=0.0, prefill_s_per_token=0.0,
                  cached_s_per_token=0.0, decode_step_s=0.0, default_max_tokens=3)


def run(coro: Coroutine[Any, Any, None]) -> None:
    asyncio.run(coro)


def words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


async def stack(
    body: Callable[[Client, Router, list[MockBackend], list[TestServer]], Awaitable[None]],
    *, n: int = 2, mock: MockConfig = FAST, log: io.StringIO | None = None,
    **router_kw: Any,
) -> None:
    """Start n mock replicas and a router in front of them, run `body`, tear down."""
    mocks = [MockBackend(mock) for _ in range(n)]
    servers = [TestServer(m.app()) for m in mocks]
    for s in servers:
        await s.start_server()
    cfg = RouterConfig(backends=tuple(str(s.make_url("")) for s in servers),
                       health_interval_s=3600.0, **router_kw)
    router = Router(cfg, WordTokenizer(), log)
    client: Client = TestClient(TestServer(router.app()))
    await client.start_server()
    try:
        await body(client, router, mocks, servers)
    finally:
        await client.close()
        for s in servers:
            await s.close()


# ---- dispatcher -----------------------------------------------------------

def test_dispatcher_routes_then_queues_fifo_and_wakes_on_release() -> None:
    async def main() -> None:
        d = Dispatcher(LeastLoaded(max_queue=1), n_replicas=2, deadline_s=5.0)
        a = await d.acquire(())
        b = await d.acquire(())
        assert (a.replica, b.replica) == (0, 1) and a.waited_s == 0.0
        first = asyncio.create_task(d.acquire(()))
        second = asyncio.create_task(d.acquire(()))
        await asyncio.sleep(0)
        assert d.waiting == 2 and not first.done()
        d.release(1)
        got = await first
        assert got.replica == 1 and not second.done()  # FIFO: first in, first out
        d.release(0)
        assert (await second).replica == 0
        assert d.waiting == 0 and d.routed == [2, 2]
        assert all(s.queue_len == 1 for s in d.states())
    run(main())


def test_dispatcher_rejects_after_deadline_and_does_not_leak_slots() -> None:
    async def main() -> None:
        d = Dispatcher(LeastLoaded(max_queue=1), n_replicas=1, deadline_s=0.05)
        await d.acquire(())
        with pytest.raises(Overloaded):
            await d.acquire(())
        assert d.rejected == 1 and d.waiting == 0
        d.release(0)  # the expired waiter must not take this slot
        assert d.states()[0].queue_len == 0
        assert (await d.acquire(())).replica == 0
        d.release(0)
        with pytest.raises(RuntimeError):
            d.release(0)
    run(main())


def test_dispatcher_new_arrival_does_not_overtake_waiters() -> None:
    async def main() -> None:
        idx = PrefixIndex(2, 64)
        d = Dispatcher(PrefixAware(max_queue=1, index=idx, alpha=1.0), 2, deadline_s=5.0)
        await d.acquire(())
        await d.acquire(())
        waiter = asyncio.create_task(d.acquire(chain_from_ids([1])))
        await asyncio.sleep(0)
        d.release(0)  # hands the slot to the waiter synchronously
        late = asyncio.create_task(d.acquire(chain_from_ids([2])))
        assert (await waiter).replica == 0
        await asyncio.sleep(0)
        assert not late.done()
        late.cancel()
        with pytest.raises(asyncio.CancelledError):
            await late
        assert d.waiting == 0
    run(main())


def test_dispatcher_skips_unhealthy_and_drains_on_recovery() -> None:
    async def main() -> None:
        d = Dispatcher(LeastLoaded(max_queue=4), n_replicas=2, deadline_s=5.0)
        d.set_health(0, False)
        assert (await d.acquire(())).replica == 1
        d.set_health(1, False)
        t = asyncio.create_task(d.acquire(()))
        await asyncio.sleep(0)
        assert d.waiting == 1
        d.set_health(0, True)
        assert (await t).replica == 0
        with pytest.raises(ValueError):
            Dispatcher(LeastLoaded(1), 0, 1.0)
    run(main())


def test_dispatcher_reports_matched_blocks() -> None:
    async def main() -> None:
        idx = PrefixIndex(2, 64)
        d = Dispatcher(PrefixAware(max_queue=8, index=idx, alpha=1.0), 2, deadline_s=1.0)
        a = chain_from_ids([1, 2, 3, 4])
        first = await d.acquire(a)
        assert first.matched_blocks == 0
        d.release(first.replica)
        again = await d.acquire(a)
        assert again.replica == first.replica and again.matched_blocks == 4
    run(main())


# ---- request parsing ------------------------------------------------------

def test_prompt_tokens_and_build_policy() -> None:
    tok = WordTokenizer()
    assert prompt_tokens("/v1/completions", {"prompt": "a b c"}, tok) == tok.completion("a b c")
    assert prompt_tokens("/v1/completions", {"prompt": ["a b"]}, tok) == tok.completion("a b")
    assert prompt_tokens("/v1/completions", {"prompt": [5, 6]}, tok) == [5, 6]
    sys_ = {"role": "system", "content": "be brief"}
    one = prompt_tokens("/v1/chat/completions",
                        {"messages": [sys_, {"role": "user", "content": "hi"}]}, tok)
    two = prompt_tokens("/v1/chat/completions", {"messages": [sys_, {
        "role": "user", "content": [{"type": "text", "text": "yo"}]}]}, tok)
    assert one[:3] == two[:3] and one != two  # same system prefix, different turn
    for bad in ({}, {"prompt": 3}, {"prompt": ["a", "b"]}):
        with pytest.raises(ValueError):
            prompt_tokens("/v1/completions", bad, tok)
    with pytest.raises(ValueError):
        prompt_tokens("/v1/chat/completions", {"messages": "hi"}, tok)
    for name in ("round-robin", "least-loaded", "consistent-hash", "prefix-aware"):
        assert build_policy(RouterConfig(backends=("a", "b"), policy=name)).name == name
    with pytest.raises(ValueError):
        build_policy(RouterConfig(backends=("a",), policy="nope"))
    with pytest.raises(ValueError):
        Router(RouterConfig(backends=()), tok)


# ---- end to end -----------------------------------------------------------

def test_shared_prefix_goes_back_to_the_replica_that_has_it() -> None:
    log = io.StringIO()

    async def body(c: Client, r: Router, mocks: list[MockBackend],
                   servers: list[TestServer]) -> None:
        prefix_a, prefix_b = words("a", 8 * BLOCK_SIZE), words("b", 8 * BLOCK_SIZE)
        seen: dict[str, list[int]] = {"a": [], "b": []}
        cached: list[int] = []
        for i in range(6):
            name, prefix = ("a", prefix_a) if i % 2 == 0 else ("b", prefix_b)
            prompt = prefix + " " + words(f"tail{i}_", 2 * BLOCK_SIZE)
            resp = await c.post("/v1/completions", json={"prompt": prompt, "max_tokens": 2})
            assert resp.status == 200
            data = await resp.json()
            assert data["choices"][0]["text"] == "tok tok"  # relayed unchanged
            cached.append(data["usage"]["prompt_tokens_details"]["cached_tokens"])
            seen[name].append(json.loads(log.getvalue().splitlines()[-1])["replica"])
        # Each prefix sticks to one replica, and the replica really had it cached.
        assert len(set(seen["a"])) == 1 and len(set(seen["b"])) == 1
        assert cached == [0, 0] + [8 * BLOCK_SIZE] * 4
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        assert [x["matched_blocks"] for x in records] == [0, 0, 8, 8, 8, 8]
        assert all(x["prompt_blocks"] == 10 and x["status"] == 200 and x["ttft_s"] > 0
                   for x in records)
        # Single assignment: every request reached exactly one replica.
        assert sum(m.requests for m in mocks) == 6 == r.served
        stats = await (await c.get("/router/stats")).json()
        assert sum(x["routed"] for x in stats["replicas"]) == 6
        assert all(x["queue_len"] == 0 for x in stats["replicas"])

    run(stack(body, log=log))


def test_streaming_is_relayed_and_frees_the_slot_at_first_token() -> None:
    slow_decode = MockConfig(prefill_overhead_s=0.0, prefill_s_per_token=0.0,
                             cached_s_per_token=0.0, decode_step_s=0.05)

    async def body(c: Client, r: Router, mocks: list[MockBackend],
                   servers: list[TestServer]) -> None:
        resp = await c.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hello there"}],
            "stream": True, "max_tokens": 4})
        assert resp.status == 200 and resp.content_type == "text/event-stream"
        first = await resp.content.readline()
        assert first.startswith(b"data: ")
        # Still decoding, but prefill is over, so the replica's slot is free.
        assert r.dispatcher.states()[0].queue_len == 0
        rest = await resp.read()
        events = [e for e in (first + rest).decode().split("\n\n") if e]
        assert events[-1] == "data: [DONE]" and len(events) == 4 + 2
        assert json.loads(events[0][6:])["choices"][0]["delta"]["content"] == "tok "

    run(stack(body, n=1, mock=slow_decode))


def test_overload_is_rejected_with_503_after_the_deadline() -> None:
    slow = MockConfig(prefill_overhead_s=0.3, prefill_s_per_token=0.0,
                      cached_s_per_token=0.0, decode_step_s=0.0, default_max_tokens=1)

    async def body(c: Client, r: Router, mocks: list[MockBackend],
                   servers: list[TestServer]) -> None:
        async def one(i: int) -> int:
            resp = await c.post("/v1/completions", json={"prompt": f"p{i}"})
            await resp.read()
            return resp.status
        statuses = await asyncio.gather(*(one(i) for i in range(4)))
        # One replica, one slot, 0.3 s per prefill, 0.4 s deadline: the request
        # in service and the first waiter finish, the other two are rejected.
        assert sorted(statuses) == [200, 200, 503, 503]
        assert r.dispatcher.rejected == 2 and mocks[0].requests == 2
        assert r.dispatcher.waiting == 0 and r.dispatcher.states()[0].queue_len == 0

    run(stack(body, n=1, mock=slow, policy="least-loaded", max_queue=1,
              admission_deadline_s=0.4))


def test_dead_replica_gives_502_then_traffic_moves_and_recovers() -> None:
    async def body(c: Client, r: Router, mocks: list[MockBackend],
                   servers: list[TestServer]) -> None:
        await servers[0].close()
        await r.check_health()
        assert [s.healthy for s in r.dispatcher.states()] == [False, True]
        r.dispatcher.set_health(0, True)  # as if it died just after a good check
        first = await c.post("/v1/completions", json={"prompt": "x"})
        assert first.status == 502  # lowest id wins the tie; it is down; no retry
        assert (await first.json())["error"]["type"] == "bad_gateway"
        assert [s.healthy for s in r.dispatcher.states()] == [False, True]
        for _ in range(3):
            assert (await c.post("/v1/completions", json={"prompt": "x"})).status == 200
        assert mocks[1].requests == 3 and r.failed == 1
        assert (await c.get("/health")).status == 200
        assert (await c.get("/v1/models")).status == 200
        await r.check_health()
        assert [s.healthy for s in r.dispatcher.states()] == [False, True]
        assert all(s.queue_len == 0 for s in r.dispatcher.states())

    run(stack(body, policy="least-loaded"))


def test_bad_requests_get_400_and_reach_no_replica() -> None:
    async def body(c: Client, r: Router, mocks: list[MockBackend],
                   servers: list[TestServer]) -> None:
        assert (await c.post("/v1/completions", data=b"{not json")).status == 400
        assert (await c.post("/v1/completions", json=[1, 2])).status == 400
        assert (await c.post("/v1/completions", json={"prompt": 7})).status == 400
        assert (await c.post("/v1/chat/completions", json={"messages": 1})).status == 400
        assert sum(m.requests for m in mocks) == 0 and r.served == 0

    run(stack(body))
