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
    kv_usage: float = 0.0  # fraction of the KV cache held by running requests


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


class LlmdWeighted(Policy):
    """The weighted-sum scheduler that llm-d runs when given no configuration.

    Reimplemented from llm-d-router (commit be15920, read 2026-11-19):
    pkg/epp/config/loader/defaults.go and the scorers under
    pkg/epp/framework/plugins/scheduling/scorer/. For every candidate replica

        score = 3 * prefix + 2 * queue + 2 * kv

    with each term in [0, 1]:

    * prefix: matched blocks / prompt blocks, where the match comes from an
      index of the router's own routing history only (llm-d's "approximate"
      producer). It is never corrected from the replica. llm-d hashes
      64-token blocks, so `block_group` of our 16-token blocks form one.
    * queue: min-max across candidates, (max_q - q) / (max_q - min_q), and 1
      for everyone when all queues are equal.
    * kv: 1 - KV cache utilisation.

    The highest score wins. Ties are broken round-robin among the tied
    replicas (llm-d's max-score picker), not by lowest id.

    Not from llm-d: candidates are first restricted to eligible replicas
    (healthy, queue below the bound), because every policy in this project
    shares the same admission control.
    """

    name = "llm-d"

    def __init__(self, max_queue: int, n_replicas: int, *, w_prefix: float = 3.0,
                 w_queue: float = 2.0, w_kv: float = 2.0, block_group: int = 4,
                 lru_blocks: int = 125_000) -> None:
        super().__init__(max_queue)
        if block_group <= 0:
            raise ValueError("block_group must be positive")
        if min(w_prefix, w_queue, w_kv) < 0:
            raise ValueError("weights must be non-negative")
        self.w_prefix, self.w_queue, self.w_kv = w_prefix, w_queue, w_kv
        self.block_group = block_group
        # 31,250 blocks of 64 tokens per replica in llm-d = 125,000 of ours.
        self.index = PrefixIndex(n_replicas, lru_blocks)
        self._turn = 0

    def _grouped(self, chain: Sequence[BlockHash]) -> Sequence[BlockHash]:
        """Only whole llm-d blocks count, so drop a trailing partial group."""
        return chain[: len(chain) - len(chain) % self.block_group]

    def scores(
        self, chain: Sequence[BlockHash], states: Sequence[ReplicaState]
    ) -> dict[int, float]:
        ok = eligible(states, self.max_queue)
        if not ok:
            return {}
        grouped = self._grouped(chain)
        total = len(grouped) // self.block_group
        matched = self.index.match(grouped)
        qs = [s.queue_len for s in ok]
        lo, hi = min(qs), max(qs)
        out: dict[int, float] = {}
        for s in ok:
            prefix = (matched[s.rid] // self.block_group) / total if total else 0.0
            queue = 1.0 if hi == lo else (hi - s.queue_len) / (hi - lo)
            kv = 1.0 - min(1.0, max(0.0, s.kv_usage))
            out[s.rid] = self.w_prefix * prefix + self.w_queue * queue + self.w_kv * kv
        return out

    def choose(
        self, chain: Sequence[BlockHash], states: Sequence[ReplicaState]
    ) -> int | None:
        sc = self.scores(chain, states)
        if not sc:
            return None
        best = max(sc.values())
        tied = sorted(rid for rid, v in sc.items() if v == best)
        rid = tied[self._turn % len(tied)]
        self._turn += 1
        return rid

    def on_routed(self, replica: int, chain: Sequence[BlockHash]) -> None:
        self.index.record(replica, self._grouped(chain))


def _stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
