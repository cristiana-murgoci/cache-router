"""Prefix-residency index: which replica holds which prefix blocks.

Because block hashes are chained (see blocks.py), the set of cached blocks on a
replica is a prefix tree, and the index can store it flat: for every replica,
a map from block hash to its last-use time. Matching a request walks its block
chain and stops at the first block the replica does not hold, which is exactly
the longest cached prefix.

The index is *advisory*. The router learns about a replica's cache in two ways:

* estimated entries: blocks the router itself sent there (it assumes the
  replica cached them), aged with the same LRU capacity the replica has;
* confirmed entries: the replica's actual cache contents, installed by
  `reconcile` (in production, from vLLM's prefix-cache stats; in the
  simulator, from the ground-truth cache).

Index soundness, the invariant the tests check: immediately after a reconcile,
the index claims no block the replica does not actually hold.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from router.blocks import BlockHash


@dataclass
class _ReplicaView:
    capacity: int  # in blocks
    # LRU order: oldest first. Value = True if confirmed by the replica.
    blocks: OrderedDict[BlockHash, bool] = field(default_factory=OrderedDict)

    def touch(self, h: BlockHash, confirmed: bool) -> None:
        prev = self.blocks.pop(h, None)
        self.blocks[h] = confirmed or bool(prev)

    def evict_to_capacity(self) -> None:
        while len(self.blocks) > self.capacity:
            self.blocks.popitem(last=False)


class PrefixIndex:
    def __init__(self, n_replicas: int, capacity_blocks: int) -> None:
        if n_replicas <= 0 or capacity_blocks <= 0:
            raise ValueError("need at least one replica and positive capacity")
        self._views = [_ReplicaView(capacity_blocks) for _ in range(n_replicas)]

    @property
    def n_replicas(self) -> int:
        return len(self._views)

    def match(self, chain: Sequence[BlockHash]) -> list[int]:
        """Matched prefix length, in blocks, for every replica."""
        out: list[int] = []
        for v in self._views:
            n = 0
            for h in chain:
                if h not in v.blocks:
                    break
                n += 1
            out.append(n)
        return out

    def record(self, replica: int, chain: Sequence[BlockHash]) -> None:
        """The router sent `chain` to `replica`: assume it is now cached there."""
        v = self._views[replica]
        for h in chain:
            v.touch(h, confirmed=False)
        v.evict_to_capacity()

    def reconcile(self, replica: int, actual: Iterable[BlockHash]) -> None:
        """Replace our view of `replica` with what it reports actually holding.

        `actual` must be given in the replica's LRU order (oldest first) so the
        index's eviction order stays aligned with the replica's.
        """
        v = self._views[replica]
        v.blocks = OrderedDict((h, True) for h in actual)
        v.evict_to_capacity()

    def claimed(self, replica: int) -> set[BlockHash]:
        return set(self._views[replica].blocks)

    def size(self, replica: int) -> int:
        return len(self._views[replica].blocks)
