"""Add two cache-aware routing policies to LLMServingSim's CUSTOM slot.

    python3 llmservingsim_patch.py serving/core/router.py

Run once inside an LLMServingSim checkout. It edits `serving/core/router.py`
in place (a copy is kept as router.py.orig) and is safe to run twice.

LLMServingSim's selector only sees the list of replicas, not the request, so
the patch first stores the request being routed on the router, then fills
`_custom_select` with a policy chosen by environment variable:

    CUSTOM_POLICY=prefix  (default)  this project:  S = H - alpha * Q
    CUSTOM_POLICY=llmd               llm-d default: 3*prefix + 2*queue (+ 2*kv)

    CUSTOM_ALPHA         alpha for `prefix`, default 1.0
    CUSTOM_BLOCK_TOKENS  tokens per block, default 16 (llm-d uses 64)
    CUSTOM_INDEX_BLOCKS  per-replica LRU size of the routing index, default 100000

Both policies learn cache contents only from their own routing history, as
llm-d's default "approximate" scorer does; they never read the simulated
replica's real cache. H is the matched share of the prompt's blocks, Q is
LLMServingSim's own load measure (4 * waiting + running) / max_num_seqs, so
the load half is the same quantity its LOAD policy uses.

llm-d's third term, 1 - KV-cache utilisation, is left out (treated as equal
for every replica) because this patch does not read the scheduler's memory
state; that is an approximation of llm-d, and is printed at start-up.
Decode-only replicas (disaggregated setups) fall back to least-loaded.
"""

from __future__ import annotations

import sys
from pathlib import Path

MARK = "# --- cs2430 custom routing ---"

CALL_OLD = 'instance_id = self._select_instance(self.prefill_schedulers, "prefill")'
CALL_NEW = ('self._routing_req = req_data\n'
            '            instance_id = self._select_instance(self.prefill_schedulers, "prefill")')

SLOT_OLD = '''    def _custom_select(self, schedulers, role):
        raise NotImplementedError("Implement custom routing policy.")'''

SLOT_NEW = '''    ''' + MARK + '''
    def _cs_setup(self):
        import os
        from collections import OrderedDict
        self._cs_policy = os.environ.get("CUSTOM_POLICY", "prefix").lower()
        if self._cs_policy not in ("prefix", "llmd"):
            raise ValueError("CUSTOM_POLICY must be 'prefix' or 'llmd'")
        self._cs_alpha = float(os.environ.get("CUSTOM_ALPHA", "1.0"))
        self._cs_block = int(os.environ.get("CUSTOM_BLOCK_TOKENS", "16"))
        self._cs_cap = int(os.environ.get("CUSTOM_INDEX_BLOCKS", "100000"))
        self._cs_index = {}
        self._cs_od = OrderedDict
        print(f"[cs2430] CUSTOM routing: policy={self._cs_policy} alpha={self._cs_alpha} "
              f"block={self._cs_block} index_blocks={self._cs_cap}"
              + (" (llm-d kv term omitted)" if self._cs_policy == "llmd" else ""),
              flush=True)

    def _cs_chain(self, tokens):
        out, parent, b = [], 0, self._cs_block
        for i in range(len(tokens) // b):
            parent = hash((parent, tuple(tokens[i * b:(i + 1) * b])))
            out.append(parent)
        return out

    def _cs_load(self, sched):
        raw = len(sched.waiting) * 4 + len(sched.running)
        cap = getattr(sched, "max_num_seqs", 0)
        return raw / cap if cap not in (0, float("inf")) else float(raw)

    def _custom_select(self, schedulers, role):
        if not hasattr(self, "_cs_policy"):
            self._cs_setup()
        req = getattr(self, "_routing_req", None)
        if role != "prefill" or req is None:
            return self._least_load_select(schedulers, role)
        self._routing_req = None
        chain = self._cs_chain(req.get("input_hash_ids") or [])
        n = max(len(chain), 1)
        loads = [self._cs_load(s) for s in schedulers]
        lo, hi = min(loads), max(loads)
        scores = []
        for idx in range(len(schedulers)):
            seen = self._cs_index.setdefault(idx, self._cs_od())
            m = 0
            for h in chain:
                if h not in seen:
                    break
                m += 1
            prefix = m / n
            if self._cs_policy == "prefix":
                score = prefix - self._cs_alpha * loads[idx]
            else:
                queue = 1.0 if hi == lo else (hi - loads[idx]) / (hi - lo)
                score = 3.0 * prefix + 2.0 * queue
            scores.append(score)
        best = max(scores)
        tied = [i for i, s in enumerate(scores) if s == best]
        start = self._get_counter(role)
        pick = tied[start % len(tied)]
        self._set_counter(role, start + 1)
        seen = self._cs_index[pick]
        for h in chain:
            seen.pop(h, None)
            seen[h] = True
        while len(seen) > self._cs_cap:
            seen.popitem(last=False)
        return pick'''


def patch(text: str) -> str:
    if MARK in text:
        return text
    if text.count(CALL_OLD) != 1 or text.count(SLOT_OLD) != 1:
        raise SystemExit("router.py does not look like the expected version; not patched")
    return text.replace(CALL_OLD, CALL_NEW).replace(SLOT_OLD, SLOT_NEW)


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "serving/core/router.py")
    text = path.read_text()
    new = patch(text)
    if new == text:
        print(f"{path} already patched")
        return
    backup = path.with_name(path.name + ".orig")
    if not backup.exists():
        backup.write_text(text)
    path.write_text(new)
    print(f"patched {path} (original kept as {backup})")


if __name__ == "__main__":
    main()
