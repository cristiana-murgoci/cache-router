"""Ground-truth KV prefix cache of one simulated vLLM replica.

LRU over blocks with a fixed capacity. A lookup returns how many leading
blocks of the chain are resident; a store touches every block of the chain
(so a used prefix is never evicted before its own suffix). If an ancestor is
evicted while a descendant survives, the descendant is unreachable through
`match`, as in vLLM, and eventually ages out.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

from router.blocks import BlockHash


class LRUBlockCache:
    def __init__(self, capacity_blocks: int) -> None:
        if capacity_blocks <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity_blocks
        self._lru: OrderedDict[BlockHash, None] = OrderedDict()

    def match(self, chain: Sequence[BlockHash]) -> int:
        n = 0
        for h in chain:
            if h not in self._lru:
                break
            n += 1
        return n

    def store(self, chain: Sequence[BlockHash]) -> None:
        for h in chain:
            self._lru.pop(h, None)
            self._lru[h] = None
        while len(self._lru) > self.capacity:
            self._lru.popitem(last=False)

    def discard(self, chain: Sequence[BlockHash]) -> None:
        """Forget these blocks (the owner of the memory evicted them)."""
        for h in chain:
            self._lru.pop(h, None)

    def contents_lru_order(self) -> list[BlockHash]:
        return list(self._lru)

    def __contains__(self, h: object) -> bool:
        return h in self._lru

    def __len__(self) -> int:
        return len(self._lru)
