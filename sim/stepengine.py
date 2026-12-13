"""One vLLM replica, modelled as its engine really runs: in steps.

vLLM's engine works in iterations. In each step the scheduler hands out a
token budget (`max_num_batched_tokens`, 2,048 by default with chunked
prefill):

* every sequence that is already decoding gets one token of it and produces
  one output token;
* a sequence still in prefill gets as much of the remaining budget as it
  needs, so a long prompt is computed in chunks over several steps;
* waiting requests are then admitted first come first served while budget is
  left and fewer than `max_num_seqs` sequences are running.

Prompt tokens found in the prefix cache cost no budget. The step then runs as
one forward pass, so its duration grows with the prompt tokens computed in it
and, slightly, with the number of sequences decoding. A request's first token
comes out at the end of the step in which its prefill completes.

Two things follow that a one-prefill-at-a-time model cannot reproduce, and
both are visible on the real testbed (results/sim_validation.md):

* under load every step is full, so each decode token takes a full step
  (about 0.2 s instead of 0.025 s) and requests stay in the engine for
  seconds, yet the prefill throughput stays near budget / step time;
* at light load a new request waits for the step in progress and shares its
  own prefill step with the sequences decoding.

Cached blocks become reusable as soon as the step that computes them has
been planned, so two requests with the same prefix that are admitted in the
same step both miss.

`plan_ahead` models vLLM's asynchronous scheduling (v1/engine/core.py,
step_with_batch_queue, two batches in flight): while one step runs on the
GPU the next one is already planned, from what the scheduler knows at that
moment. A request that arrives during step N is therefore planned when N
ends, into step N+2, and waits for step N+1 first. vLLM stamps a request as
"scheduled" when it is planned, so its prefill time is one step longer than
the compute needs. The engine also only sees a new request when the step it
is blocked on returns, and vLLM's queue time starts there (`Seq.seen`), which
is why its own counters show almost no queueing at light load.

`metrics_per_step` models what a router can know. vLLM publishes its queue
length and KV-cache usage when a step returns, so between two step ends a
router such as llm-d keeps seeing the old numbers, and requests that arrive
close together can all be sent to the replica that looked best.

`overhead_s` is the time a request spends outside the engine (API server,
router, network). It is added to the time to first token; delaying every
request by a constant before it reaches the engine instead would give the
same result. `overhead_per_seq_s` lets it grow with the number of sequences
the replica is streaming (0 by default).

Models with Mamba layers (Qwen3.5 is one) add two rules. Both are read from
vLLM 0.34's source: v1/core/sched/scheduler.py (_mamba_block_aligned_split)
and config/cache.py (mamba_cache_mode "align", which vLLM switches on for
this model, and prefix_cache_retention_interval, 0 by default).

* `chunk_align`: a prefill chunk must end on a KV-block boundary, because
  the Mamba state is written at chunk ends. A chunk also stops at the
  prompt's last block boundary and at a "shared-prefix junction" (below).
  If less than one block of budget is left, the request waits.
* `checkpoints`: attention blocks can be reused by content, but the Mamba
  state can be resumed only where a checkpoint was kept, and vLLM keeps just
  two kinds: the last block boundary of each prompt, and a junction, the
  point up to which a new request matches blocks that are already cached. So
  the first request with a prefix leaves a checkpoint only at its own end;
  the second finds the shared blocks but no checkpoint there, computes
  everything, and leaves one at the junction; the third is the first to
  reuse the prefix. The testbed shows exactly this: every hit reuses 1,152
  tokens (two blocks), and of the requests that missed although their
  application had been seen, nearly all were its second request.

Two more rules come from vLLM's own scheduler log (experiments/llmd/
sched_trace.py, results/engine_trace), where the simulator's planner is
checked step by step against the real one:

* A checkpoint can be reused once the step that computes it has returned,
  not when it is planned. A request that needs a junction another running
  request is still computing is not admitted until then, and then reuses it.
* `kv_blocks`: vLLM's block pool. Every running sequence holds blocks (one
  per `block_tokens * hit_group` tokens of prompt and output, plus one
  running state per Mamba layer group); what it leaves behind when it
  finishes stays cached in the order it was freed, and the oldest of it is
  overwritten as soon as new sequences need blocks that are not free. A
  prefix therefore survives for as long as it takes the following requests
  to fill the pool, which is much shorter than "until the whole KV cache has
  been rewritten" because unique suffixes and checkpoints are cached too.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field

from router.blocks import BlockHash

from sim.cache import LRUBlockCache
from sim.workload import Request


@dataclass(frozen=True)
class StepModel:
    """Scheduler limits and the duration of one engine step.

    Defaults: vLLM 0.34's scheduler defaults, and step times fitted to the
    one-replica runs on an L40S with Qwen3.5-9B (experiments/validate_sim.py).
    """

    # vLLM's defaults for its API server on a GPU with less than 70 GB
    # (engine/arg_utils.py, get_batch_defaults): 2,048 tokens and 256 sequences.
    token_budget: int = 2048  # max_num_batched_tokens
    max_seqs: int = 256  # max_num_seqs
    chunk_align: int = 0  # prefill chunks end on multiples of this many tokens; 0 = anywhere
    checkpoints: bool = False  # reuse a prefix only from a kept Mamba checkpoint (see above)
    plan_ahead: bool = False  # asynchronous scheduling: plan the next step during this one
    metrics_per_step: bool = False  # routers see queue and KV usage as of the last step end
    # vLLM's block pool: blocks of `block_tokens * hit_group` tokens (0 = no pool, the
    # replica's LRU cache alone decides what is kept), and how many Mamba layer groups
    # keep their own state block per sequence and per checkpoint.
    kv_blocks: int = 0
    mamba_groups: int = 0
    step_base_s: float = 0.024
    prefill_s_per_token: float = 1 / 12_000
    decode_s_per_seq: float = 0.0002
    overhead_s: float = 0.02  # outside the engine: client, router, HTTP, tokenizer
    overhead_per_seq_s: float = 0.0  # more of it per sequence the replica is running

    def step_time(self, prefill_tokens: int, decoding: int) -> float:
        return (self.step_base_s + prefill_tokens * self.prefill_s_per_token
                + decoding * self.decode_s_per_seq)

    def overhead(self, running: int) -> float:
        return self.overhead_s + running * self.overhead_per_seq_s


@dataclass
class Seq:
    """A request inside the engine. Progress is counted when a step is planned."""

    req: Request
    hit_blocks: int  # leading blocks reused from the prefix cache
    todo: int  # prompt tokens not yet given to a step
    done: int  # prompt tokens reused or given to a step so far
    left: int  # output tokens not yet given to a step
    admitted: float  # when the scheduler first gave it budget (vLLM's "scheduled")
    junction: int = 0  # prompt position (tokens) where a chunk must stop to leave a checkpoint
    seen: float = 0.0  # when the engine first saw it (vLLM's "queued")
    keys: tuple[BlockHash, ...] = ()  # cacheable pool blocks it holds (with `kv_blocks`)
    private: int = 0  # pool blocks it holds that nobody else can reuse


@dataclass
class Batch:
    """One engine step as the scheduler planned it."""

    items: list[tuple[Seq, int]]  # (sequence, prompt tokens; 0 = one decode token)
    prefill: int  # prompt tokens in the step
    decoding: int  # sequences that decode one token in it
    first: list[Seq]  # sequences whose first token comes out of this step
    finished: list[Seq]  # sequences whose last token comes out of this step
    kept: list[BlockHash] = field(default_factory=list)  # checkpoints this step computes


class StepReplica:
    def __init__(self, model: StepModel, cache: LRUBlockCache, block_tokens: int,
                 hit_group: int = 1) -> None:
        if block_tokens <= 0 or hit_group <= 0:
            raise ValueError("block_tokens and hit_group must be positive")
        self.model = model
        self.cache = cache
        self.block_tokens = block_tokens
        self.hit_group = hit_group
        self.waiting: deque[Request] = deque()
        self.running: list[Seq] = []  # admitted and not yet finished on the GPU
        self._exec: Batch | None = None  # the step running on the GPU
        self._next: Batch | None = None  # the step planned to run after it
        self.last_hit_blocks = 0  # blocks reused by the request admitted most recently
        self._busy_until = 0.0  # when the step on the GPU returns
        self._seen: dict[int, float] = {}  # request id -> when the engine saw it
        self._published = (0, 0)  # (waiting, KV tokens in use) as of the last step end
        self.n_steps = 0  # engine steps run
        self.n_token_steps = 0  # steps that gave some request a token (vLLM's "iterations")
        self.n_first_steps = 0  # steps in which some request got its first token
        self.prefill_s = 0.0  # GPU time spent on prompt tokens so far
        # Prefixes (named by the hash of their last block) with a kept Mamba checkpoint.
        self._kept = LRUBlockCache(cache.capacity)
        self._pending: set[BlockHash] = set()  # junctions a running sequence is computing
        # vLLM's block pool (model.kv_blocks > 0), counted in KV blocks.
        self._pool_used = 0  # held by running sequences
        self._pool_refs: dict[BlockHash, int] = {}  # cacheable block -> sequences holding it
        self._pool_hashes: dict[BlockHash, tuple[BlockHash, ...]] = {}  # its router blocks
        # Cached and held by nobody: ("a" attention block | "c" checkpoint, name) -> blocks,
        # in the order they were freed. The front is overwritten first.
        self._pool_free: OrderedDict[tuple[str, BlockHash], int] = OrderedDict()
        self._pool_cached = 0  # blocks in _pool_free

    @property
    def busy(self) -> bool:
        return self._exec is not None

    @property
    def idle(self) -> bool:
        return (not self.busy and self._next is None and not self.waiting
                and not self.running)

    @property
    def tokens_in_use(self) -> int:
        """KV-cache tokens held by running sequences (vLLM's kv_cache_usage numerator)."""
        return sum(s.done + (s.req.output_tokens - s.left) for s in self.running)

    @property
    def router_waiting(self) -> int:
        """Waiting requests as a router sees them (vLLM's num_requests_waiting)."""
        return self._published[0] if self.model.metrics_per_step else len(self.waiting)

    @property
    def router_tokens(self) -> int:
        """KV-cache tokens in use as a router sees them (vLLM's kv_cache_usage numerator)."""
        return self._published[1] if self.model.metrics_per_step else self.tokens_in_use

    def submit(self, req: Request, now: float | None = None) -> None:
        """Hand a request to the engine. With `now`, also note when the engine sees it:
        at once if it is not in a step, otherwise when the step in progress returns."""
        self.waiting.append(req)
        if now is not None:
            self._seen[req.rid] = max(now, self._busy_until) if self.busy else now

    def _lookup(self, req: Request) -> tuple[int, int]:
        """(leading blocks the request can reuse, blocks up to its junction or 0)."""
        match = self.cache.match(req.chain)
        match -= match % self.hit_group
        if not self.model.checkpoints:
            return match, 0
        hit = match
        while hit > 0 and req.chain[hit - 1] not in self._kept:
            hit -= self.hit_group
        return hit, (match if match > hit else 0)

    def _chunk(self, done: int, todo: int, budget: int, junction: int = 0) -> int:
        """Prompt tokens a sequence may compute this step (0 = it has to wait).

        Follows vLLM's _mamba_block_aligned_split when `chunk_align` is set.
        """
        end = done + min(todo, budget)
        align = self.model.chunk_align
        if align <= 0 or end <= done:
            return max(end - done, 0)
        prompt_end = done + todo
        if end < prompt_end:  # not the last chunk: end on a block boundary
            aligned = end // align * align
            if aligned > done or align <= self.model.token_budget:
                end = aligned
        stops = (
            (done // align + 1) * align if done % align else 0,  # started inside a block
            prompt_end // align * align,  # the prompt's last block boundary
            junction,
        )
        end = min((p for p in stops if done < p < end), default=end)
        return max(end - done, 0)

    def _computed(self, s: Seq) -> BlockHash | None:
        """Record what a sequence's prefill has produced so far. Returns the checkpoint
        the chunk ends on, if it is one that is kept; it can be reused once the step
        has run (`retire`)."""
        kv_block = self.block_tokens * self.hit_group
        whole = s.done // kv_block * self.hit_group
        self.cache.store(s.req.chain[:whole])  # attention blocks, reusable by content
        if not self.model.checkpoints or whole == 0 or s.done % kv_block:
            return None
        last_boundary = s.req.prompt_tokens // kv_block * kv_block
        if s.done in (s.junction, last_boundary):
            return s.req.chain[whole - 1]
        return None

    # --- vLLM's block pool -------------------------------------------------------------

    def _reserve(self, blocks: int) -> bool:
        """Take `blocks` unused pool blocks for a running sequence, overwriting the cached
        blocks that were freed longest ago if there are not enough free ones."""
        spare = self.model.kv_blocks - self._pool_used - self._pool_cached
        while spare < blocks and self._pool_free:
            (kind, name), cost = self._pool_free.popitem(last=False)
            self._pool_cached -= cost
            spare += cost
            if kind == "a":
                self.cache.discard(self._pool_hashes.pop(name, ()))
            else:
                self._kept.discard([name])
        if spare < blocks:
            return False
        self._pool_used += blocks
        return True

    def _pool_admit(self, req: Request, hit: int) -> tuple[tuple[BlockHash, ...], int] | None:
        """Give a new sequence its pool blocks: (cacheable blocks it holds, private blocks),
        or None if the pool is full of running sequences."""
        g = self.hit_group
        kv_tokens = self.block_tokens * g
        full = req.prompt_tokens // kv_tokens  # blocks that hold a whole block of prompt
        total = -(-(req.prompt_tokens + req.output_tokens) // kv_tokens)
        names = [req.chain[(k + 1) * g - 1] for k in range(full)]
        reused = names[: hit // g]
        for k, name in enumerate(reused):  # held by this sequence too now: not overwritten
            if self._pool_refs.get(name, 0) == 0:
                if self._pool_free.pop(("a", name), None):
                    self._pool_cached -= 1
                self._pool_used += 1
                self._pool_hashes.setdefault(name, tuple(req.chain[k * g:(k + 1) * g]))
            self._pool_refs[name] = self._pool_refs.get(name, 0) + 1
        if reused and ("c", reused[-1]) in self._pool_free:
            self._pool_free.move_to_end(("c", reused[-1]))  # the checkpoint was just read
        need = total - len(reused) + self.model.mamba_groups
        if not self._reserve(need):
            self._pool_release(tuple(reused), 0)
            return None
        own = []
        for k in range(len(reused), full):
            name = names[k]
            if name in self._pool_refs or ("a", name) in self._pool_free:
                continue  # that content is cached already; this copy is private
            self._pool_refs[name] = 1
            self._pool_hashes[name] = tuple(req.chain[k * g:(k + 1) * g])
            own.append(name)
        return tuple(reused + own), need - len(own)

    def _pool_release(self, keys: tuple[BlockHash, ...], private: int) -> None:
        """A sequence lets go of its blocks; cacheable ones nobody else holds stay cached,
        last block first in line to be overwritten."""
        for name in reversed(keys):
            left = self._pool_refs[name] - 1
            if left:
                self._pool_refs[name] = left
                continue
            del self._pool_refs[name]
            self._pool_used -= 1
            self._pool_free[("a", name)] = 1
            self._pool_cached += 1
        self._pool_used -= private

    def _pool_keep(self, name: BlockHash) -> bool:
        """Keep a freshly computed checkpoint (one block per Mamba group) in the pool."""
        if ("c", name) in self._pool_free:
            self._pool_free.move_to_end(("c", name))
            return True
        blocks = self.model.mamba_groups
        if not self._reserve(blocks):
            return False
        self._pool_used -= blocks
        self._pool_free[("c", name)] = blocks
        self._pool_cached += blocks
        return True

    def _plan_batch(self, now: float) -> Batch | None:
        """vLLM's schedule(): hand out the token budget for one step, or None if no work."""
        budget = self.model.token_budget
        items: list[tuple[Seq, int]] = []
        prefill = decoding = 0
        for s in self.running:
            if budget <= 0:
                break
            if s.todo > 0:
                n = self._chunk(s.done, s.todo, budget, s.junction)
                if n == 0:
                    continue  # no room for a whole block this step
                prefill += n
            elif s.left > 0:
                n = 0
                decoding += 1
            else:
                continue  # all of it is planned; its last step has not run yet
            budget -= max(n, 1)
            items.append((s, n))
        while self.waiting and len(self.running) < self.model.max_seqs and budget > 0:
            req = self.waiting[0]
            hit, junction = self._lookup(req)
            if junction and req.chain[junction - 1] in self._pending:
                break  # another sequence is computing that checkpoint: wait and reuse it
            # vLLM always recomputes at least the last prompt token.
            cached = min(hit * self.block_tokens, req.prompt_tokens - 1)
            n = self._chunk(cached, req.prompt_tokens - cached, budget,
                            junction * self.block_tokens)
            if n == 0:
                break  # first come first served: later requests wait behind this one
            keys: tuple[BlockHash, ...] = ()
            private = 0
            if self.model.kv_blocks:
                blocks = self._pool_admit(req, hit)
                if blocks is None:
                    break  # the pool is full of running sequences
                keys, private = blocks
            if junction:
                self._pending.add(req.chain[junction - 1])
            junction *= self.block_tokens
            self.waiting.popleft()
            self.cache.store(req.chain[:hit])  # a reused prefix counts as recently used
            s = Seq(req, hit, req.prompt_tokens - cached, cached, req.output_tokens, now,
                    junction=junction, seen=self._seen.pop(req.rid, now), keys=keys,
                    private=private)
            self.running.append(s)
            self.last_hit_blocks = hit
            prefill += n
            budget -= n
            items.append((s, n))
        if not items:
            return None
        batch = Batch(items, prefill, decoding, [], [])
        for s, n in items:  # the scheduler counts the step as done once it is planned
            if n > 0:
                s.todo -= n
                s.done += n
                checkpoint = self._computed(s)
                if checkpoint is not None:
                    batch.kept.append(checkpoint)
                if s.todo == 0:  # the step that ends the prefill also yields the first token
                    s.left -= 1
                    batch.first.append(s)
            else:
                s.left -= 1
            if s.todo == 0 and s.left <= 0:
                batch.finished.append(s)
        return batch

    def plan(self, now: float) -> Batch | None:
        """Plan one step without running it. With `retire`, this lets a real scheduler's
        log drive the planner step by step (experiments/analyze_trace.py)."""
        return self._plan_batch(now)

    def retire(self, batch: Batch) -> None:
        """The results of `batch` are back: its checkpoints can be reused from now on, and
        the sequences that finished in it leave."""
        for name in batch.kept:
            self._pending.discard(name)
            if not self.model.kv_blocks or self._pool_keep(name):
                self._kept.store([name])
        gone = {id(s) for s in batch.finished}
        self.running = [s for s in self.running if id(s) not in gone]
        if self.model.kv_blocks:
            for s in batch.finished:
                self._pool_release(s.keys, s.private)

    def begin_step(self, now: float) -> float | None:
        """Start the next step on the GPU; returns how long it takes, or None if no work."""
        assert self._exec is None, "a step is already in progress"
        if self._next is None:
            self._next = self._plan_batch(now)
        if self._next is None:
            return None
        self._exec, self._next = self._next, None
        if self.model.plan_ahead:
            self._next = self._plan_batch(now)
        took = self.model.step_time(self._exec.prefill, self._exec.decoding)
        self.prefill_s += self._exec.prefill * self.model.prefill_s_per_token
        self._busy_until = now + took
        self.n_steps += 1
        self.n_token_steps += bool(self._exec.decoding or self._exec.first)
        self.n_first_steps += bool(self._exec.first)
        return took

    def end_step(self) -> tuple[list[Seq], list[Seq]]:
        """The step on the GPU is done. Returns (sequences whose first token just came out,
        sequences that finished)."""
        assert self._exec is not None, "no step in progress"
        batch, self._exec = self._exec, None
        self.retire(batch)
        if self.model.metrics_per_step:
            # The engine reports what it knew when this step returned: requests that
            # arrived while it ran are not in its queue yet.
            known = sum(1 for r in self.waiting
                        if self._seen.get(r.rid, 0.0) < self._busy_until)
            self._published = (known, self.tokens_in_use)
        return batch.first, batch.finished
