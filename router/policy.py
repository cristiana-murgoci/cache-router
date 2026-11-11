"""Routing policies.

Every policy answers one question: given a request's block chain and the
current state of the replicas, which replica gets it (or None, meaning no
replica is eligible and the request must wait in the admission queue)?

Eligibility, shared by all policies: the replica is healthy and its queue is
below the per-replica bound. A policy never returns an ineligible replica
(the "eligibility" invariant).
"""

from __future__ import annotations

import bisect
import hashlib
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from router.blocks import BlockHash
from router.index import PrefixIndex


@dataclass(frozen=True)
class ReplicaState:
    rid: int
    queue_len: int  # requests waiting or in prefill on this replica
    healthy: bool = True


def eligible(states: Sequence[ReplicaState], max_queue: int) -> list[ReplicaState]:
    return [s for s in states if s.healthy and s.queue_len < max_queue]


class Policy(ABC):
    name: str = "policy"

    def __init__(self, max_queue: int) -> None:
        if max_queue <= 0:
            raise ValueError("max_queue must be positive")
        self.max_queue = max_queue

    @abstractmethod
    def choose(
        self, chain: Sequence[BlockHash], states: Sequence[ReplicaState]
    ) -> int | None: ...

    def on_routed(self, replica: int, chain: Sequence[BlockHash]) -> None:
        """Hook called after a request is forwarded (used by cache-aware policies)."""


class RoundRobin(Policy):
    name = "round-robin"

    def __init__(self, max_queue: int) -> None:
        super().__init__(max_queue)
        self._next = 0

    def choose(
        self, chain: Sequence[BlockHash], states: Sequence[ReplicaState]
    ) -> int | None:
        n = len(states)
        for k in range(n):
            s = states[(self._next + k) % n]
            if s.healthy and s.queue_len < self.max_queue:
                self._next = (s.rid + 1) % n
                return s.rid
        return None


class LeastLoaded(Policy):
    name = "least-loaded"

    def choose(
        self, chain: Sequence[BlockHash], states: Sequence[ReplicaState]
    ) -> int | None:
        ok = eligible(states, self.max_queue)
        if not ok:
            return None
        return min(ok, key=lambda s: (s.queue_len, s.rid)).rid


class ConsistentHash(Policy):
    """Hash the first `key_blocks` blocks of the prompt onto a ring of replicas.

    Requests that share their opening blocks always land on the same replica
    (perfect affinity), regardless of load. If that replica is ineligible, walk
    the ring to the next eligible one.
    """

    name = "consistent-hash"

    def __init__(self, max_queue: int, n_replicas: int, key_blocks: int = 8,
                 vnodes: int = 64) -> None:
        super().__init__(max_queue)
        self.key_blocks = key_blocks
        ring: list[tuple[int, int]] = []
        for r in range(n_replicas):
            for v in range(vnodes):
                ring.append((_stable_hash(f"{r}:{v}"), r))
        ring.sort()
        self._points = [p for p, _ in ring]
        self._owners = [o for _, o in ring]

    def choose(
        self, chain: Sequence[BlockHash], states: Sequence[ReplicaState]
    ) -> int | None:
        if not chain:
            key = 0
        else:
            key = chain[min(self.key_blocks, len(chain)) - 1]
        i = bisect.bisect_left(self._points, key % (1 << 64))
        by_id = {s.rid: s for s in states}
        seen: set[int] = set()
        for k in range(len(self._points)):
            rid = self._owners[(i + k) % len(self._points)]
            if rid in seen:
                continue
            seen.add(rid)
            s = by_id[rid]
            if s.healthy and s.queue_len < self.max_queue:
                return rid
            if len(seen) == len(by_id):
                break
        return None


class PrefixAware(Policy):
    """S_i = H_i - alpha * Q_i; highest score wins, ties to the lowest id.

    H_i = (blocks of this prompt the index thinks replica i holds) / (prompt blocks)
    Q_i = queue_len_i / max_queue
    alpha = 0 chases the cache regardless of load; large alpha approaches
    least-loaded.
    """

    name = "prefix-aware"

    def __init__(self, max_queue: int, index: PrefixIndex, alpha: float) -> None:
        super().__init__(max_queue)
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.index = index
        self.alpha = alpha

    def scores(
        self, chain: Sequence[BlockHash], states: Sequence[ReplicaState]
    ) -> dict[int, float]:
        matched = self.index.match(chain)
        n = max(len(chain), 1)
        return {
            s.rid: matched[s.rid] / n - self.alpha * (s.queue_len / self.max_queue)
            for s in eligible(states, self.max_queue)
        }

    def choose(
        self, chain: Sequence[BlockHash], states: Sequence[ReplicaState]
    ) -> int | None:
        sc = self.scores(chain, states)
        if not sc:
            return None
        return max(sc, key=lambda rid: (sc[rid], -rid))

    def on_routed(self, replica: int, chain: Sequence[BlockHash]) -> None:
        self.index.record(replica, chain)


def _stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
