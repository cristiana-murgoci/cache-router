"""Prompt -> chain of block hashes.

A prompt is split into fixed-size blocks (vLLM's default is 16 tokens). Each
block's identity is a hash of (parent block hash, block contents), so two
prompts share a block hash if and only if they share the entire prefix up to
and including that block. This is the same chained-hash scheme vLLM uses for
automatic prefix caching, and it turns "longest common prefix" into "walk the
chain until a hash is missing".
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

BLOCK_SIZE = 16
ROOT = 0  # parent hash of the first block

BlockHash = int


def _h(parent: BlockHash, content: Sequence[int]) -> BlockHash:
    m = hashlib.blake2b(digest_size=8)
    m.update(parent.to_bytes(8, "little", signed=False))
    for tok in content:
        m.update(int(tok).to_bytes(8, "little", signed=True))
    return int.from_bytes(m.digest(), "little")


def chain(tokens: Sequence[int], block_size: int = BLOCK_SIZE) -> list[BlockHash]:
    """Hashes of every *full* block of `tokens`, in order.

    A trailing partial block is not cacheable (vLLM only caches full blocks),
    so it is not returned.
    """
    out: list[BlockHash] = []
    parent = ROOT
    n_full = len(tokens) // block_size
    for i in range(n_full):
        parent = _h(parent, tokens[i * block_size : (i + 1) * block_size])
        out.append(parent)
    return out


def chain_from_ids(block_ids: Sequence[int]) -> list[BlockHash]:
    """Chain built from abstract per-block content ids.

    The simulator never materializes tokens; it describes a prompt as a list of
    block content ids (e.g. "block 7 of shared prefix 3"). Chaining them gives
    the same prefix semantics as `chain` without allocating token arrays.
    """
    out: list[BlockHash] = []
    parent = ROOT
    for bid in block_ids:
        parent = _h(parent, (bid,))
        out.append(parent)
    return out
