"""Admission and dispatch for the real router.

This is the asyncio counterpart of the routing loop in sim/engine.py and it
uses the same `Policy` objects. A request is routed on arrival. If no replica
is eligible it waits in one global FIFO queue, is retried every time a replica
frees a slot or becomes healthy, and is rejected with `Overloaded` once it has
waited past the admission deadline.

A replica's queue length is the number of requests the router has forwarded to
it that have not yet produced their first byte of output (waiting or in
prefill), which is the quantity the policies were written against.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from router.blocks import BlockHash
from router.policy import Policy, PrefixAware, ReplicaState


class Overloaded(Exception):
    """No replica became eligible before the admission deadline."""


@dataclass(frozen=True)
class Assignment:
    replica: int
    matched_blocks: int  # what the index believed was cached there (0 if no index)
    waited_s: float  # time spent in the admission queue


@dataclass
class _Waiter:
    chain: Sequence[BlockHash]
    future: asyncio.Future[Assignment]
    enqueued: float


class Dispatcher:
    def __init__(self, policy: Policy, n_replicas: int, deadline_s: float,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if n_replicas <= 0:
            raise ValueError("need at least one replica")
        if deadline_s < 0:
            raise ValueError("deadline must be non-negative")
        self.policy = policy
        self.deadline_s = deadline_s
        self._clock = clock
        self._queue = [0] * n_replicas
        self._healthy = [True] * n_replicas
        self._waiters: deque[_Waiter] = deque()
        self.routed = [0] * n_replicas
        self.rejected = 0

    # ---- state ------------------------------------------------------------

    def states(self) -> list[ReplicaState]:
        return [ReplicaState(i, q, self._healthy[i]) for i, q in enumerate(self._queue)]

    @property
    def waiting(self) -> int:
        return sum(1 for w in self._waiters if not w.future.done())

    def set_health(self, replica: int, healthy: bool) -> None:
        was = self._healthy[replica]
        self._healthy[replica] = healthy
        if healthy and not was:
            self._drain()

    # ---- routing ----------------------------------------------------------

    def _try(self, chain: Sequence[BlockHash], waited_s: float) -> Assignment | None:
        rid = self.policy.choose(chain, self.states())
        if rid is None:
            return None
        matched = 0
        if isinstance(self.policy, PrefixAware):
            matched = self.policy.index.match(chain)[rid]
        self._queue[rid] += 1
        self.routed[rid] += 1
        self.policy.on_routed(rid, chain)
        return Assignment(rid, matched, waited_s)

    async def acquire(self, chain: Sequence[BlockHash]) -> Assignment:
        """Route `chain`, waiting in the FIFO queue if every replica is full."""
        if self.waiting == 0:  # never overtake requests that are already waiting
            got = self._try(chain, 0.0)
            if got is not None:
                return got
        waiter = _Waiter(chain, asyncio.get_running_loop().create_future(), self._clock())
        self._waiters.append(waiter)
        try:
            return await asyncio.wait_for(asyncio.shield(waiter.future), self.deadline_s)
        except TimeoutError:
            if waiter.future.done() and not waiter.future.cancelled():
                return waiter.future.result()  # assigned at the same instant
            waiter.future.cancel()
            self.rejected += 1
            raise Overloaded from None
        except asyncio.CancelledError:
            # The client went away. Give back a slot we may already hold.
            if waiter.future.done() and not waiter.future.cancelled():
                self.release(waiter.future.result().replica)
            else:
                waiter.future.cancel()
            raise

    def release(self, replica: int) -> None:
        """The request's first output arrived (or it failed): free its slot."""
        if self._queue[replica] <= 0:
            raise RuntimeError(f"release without acquire on replica {replica}")
        self._queue[replica] -= 1
        self._drain()

    def _drain(self) -> None:
        while self._waiters:
            head = self._waiters[0]
            if head.future.done():
                self._waiters.popleft()
                continue
            got = self._try(head.chain, self._clock() - head.enqueued)
            if got is None:
                return
            self._waiters.popleft()
            head.future.set_result(got)
