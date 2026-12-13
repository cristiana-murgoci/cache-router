"""OpenAI-compatible HTTP router in front of N vLLM servers.

    python3 -m router.server --backend http://10.0.0.1:8000 --backend http://10.0.0.2:8000 \
        --tokenizer meta-llama/Llama-3.1-8B-Instruct --policy prefix-aware --alpha 1

Clients talk to the router exactly as they would talk to one vLLM server
(`/v1/completions`, `/v1/chat/completions`, streaming or not). For each request
the router tokenizes the prompt, builds its block chain, asks the policy for a
replica, and relays the request and the response bytes unchanged.

The same `Policy`, `PrefixIndex` and block-chain code runs here and in the
simulator. Two things differ from the simulator and are worth knowing:

* vLLM does not report which blocks it holds, so the index is never reconciled
  here. It only records what the router sent (estimated entries, aged LRU with
  the configured capacity).
* A request's slot on its replica is freed when the first response bytes
  arrive. With `"stream": true` that is the first token. Without streaming the
  first bytes are the whole answer, so the slot is held through decoding too.

Each request is forwarded to exactly one replica and never retried on another
(single assignment). If that replica cannot be reached the client gets a 502
and the replica is marked unhealthy until its `/health` answers again.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict, dataclass
from typing import IO, Any

import aiohttp
from aiohttp import web

from router.blocks import BlockHash, chain
from router.dispatch import Assignment, Dispatcher, Overloaded
from router.index import PrefixIndex
from router.policy import ConsistentHash, LeastLoaded, Policy, PrefixAware, RoundRobin
from router.tokenize import Tokenizer, load

POLICIES = ("round-robin", "least-loaded", "consistent-hash", "prefix-aware")
_FORWARD_HEADERS = ("Content-Type", "Authorization", "Accept")


@dataclass(frozen=True)
class RouterConfig:
    backends: tuple[str, ...]
    policy: str = "prefix-aware"
    alpha: float = 1.0
    max_queue: int = 16
    admission_deadline_s: float = 30.0
    cache_blocks: int = 2900
    health_interval_s: float = 2.0
    health_timeout_s: float = 1.0


@dataclass
class Record:
    """One line of the router's request log."""

    t: float  # wall-clock arrival time
    path: str
    replica: int | None = None
    prompt_blocks: int = 0
    matched_blocks: int = 0
    waited_s: float = 0.0
    ttft_s: float | None = None  # arrival at the router to first response bytes
    total_s: float | None = None
    status: int = 0


def build_policy(cfg: RouterConfig) -> Policy:
    n = len(cfg.backends)
    if cfg.policy == "round-robin":
        return RoundRobin(cfg.max_queue)
    if cfg.policy == "least-loaded":
        return LeastLoaded(cfg.max_queue)
    if cfg.policy == "consistent-hash":
        return ConsistentHash(cfg.max_queue, n)
    if cfg.policy == "prefix-aware":
        return PrefixAware(cfg.max_queue, PrefixIndex(n, cfg.cache_blocks), cfg.alpha)
    raise ValueError(f"unknown policy {cfg.policy!r}; choose from {POLICIES}")


def _error(status: int, message: str, kind: str) -> web.Response:
    body = {"error": {"message": message, "type": kind, "code": status}}
    return web.json_response(body, status=status)


def prompt_tokens(path: str, body: dict[str, Any], tok: Tokenizer) -> list[int]:
    """Token ids of the prompt the engine will prefill for this request."""
    if path.endswith("/chat/completions"):
        messages = body.get("messages")
        if not isinstance(messages, list):
            raise ValueError("'messages' must be a list")
        return tok.chat([m for m in messages if isinstance(m, dict)])
    prompt = body.get("prompt")
    if isinstance(prompt, str):
        return tok.completion(prompt)
    if isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
        return [int(t) for t in prompt]  # already token ids
    if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
        return tok.completion(prompt[0])
    raise ValueError("'prompt' must be a string, a list of token ids, or one string")


class Router:
    def __init__(self, cfg: RouterConfig, tokenizer: Tokenizer,
                 log: IO[str] | None = None) -> None:
        if not cfg.backends:
            raise ValueError("need at least one backend")
        self.cfg = cfg
        self.backends = tuple(b.rstrip("/") for b in cfg.backends)
        self.tokenizer = tokenizer
        self.dispatcher = Dispatcher(build_policy(cfg), len(self.backends),
                                     cfg.admission_deadline_s)
        self._log = log
        self._session: aiohttp.ClientSession | None = None
        self.served = 0
        self.failed = 0

    # ---- app --------------------------------------------------------------

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_post("/v1/completions", self.handle_generate)
        app.router.add_post("/v1/chat/completions", self.handle_generate)
        app.router.add_get("/v1/models", self.handle_models)
        app.router.add_get("/health", self.handle_health)
        app.router.add_get("/router/stats", self.handle_stats)
        app.cleanup_ctx.append(self._lifespan)
        return app

    async def _lifespan(self, app: web.Application) -> AsyncIterator[None]:
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=5.0))
        checker = asyncio.create_task(self._health_loop())
        yield
        checker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await checker
        await self._session.close()

    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None:
            raise RuntimeError("router is not running")
        return self._session

    # ---- health -----------------------------------------------------------

    async def check_health(self) -> None:
        timeout = aiohttp.ClientTimeout(total=self.cfg.health_timeout_s)
        for rid, base in enumerate(self.backends):
            try:
                async with self.session.get(f"{base}/health", timeout=timeout) as r:
                    ok = r.status == 200
            except (aiohttp.ClientError, TimeoutError):
                ok = False
            self.dispatcher.set_health(rid, ok)

    async def _health_loop(self) -> None:
        while True:
            await self.check_health()
            await asyncio.sleep(self.cfg.health_interval_s)

    # ---- handlers ---------------------------------------------------------

    async def handle_generate(self, request: web.Request) -> web.StreamResponse:
        t0 = time.monotonic()
        rec = Record(t=time.time(), path=request.path)
        try:
            return await self._generate(request, rec, t0)
        finally:
            rec.total_s = time.monotonic() - t0
            self._write(rec)

    async def _generate(self, request: web.Request, rec: Record,
                        t0: float) -> web.StreamResponse:
        raw = await request.read()
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError("request body must be a JSON object")
            blocks: Sequence[BlockHash] = chain(
                prompt_tokens(request.path, body, self.tokenizer))
        except ValueError as e:  # includes json.JSONDecodeError
            rec.status = 400
            return _error(400, str(e), "invalid_request_error")
        rec.prompt_blocks = len(blocks)

        try:
            got = await self.dispatcher.acquire(blocks)
        except Overloaded:
            rec.status = 503
            resp = _error(503, "all replicas are at their queue bound", "overloaded")
            resp.headers["Retry-After"] = "1"
            return resp
        rec.replica, rec.matched_blocks, rec.waited_s = (
            got.replica, got.matched_blocks, got.waited_s)
        return await self._forward(request, raw, got, rec, t0)

    async def _forward(self, request: web.Request, raw: bytes, got: Assignment,
                       rec: Record, t0: float) -> web.StreamResponse:
        holding = True  # we own one queue slot on got.replica until first bytes

        def release() -> None:
            nonlocal holding
            if holding:
                holding = False
                self.dispatcher.release(got.replica)

        headers = {h: request.headers[h] for h in _FORWARD_HEADERS if h in request.headers}
        url = self.backends[got.replica] + request.path
        out: web.StreamResponse | None = None
        try:
            async with self.session.post(url, data=raw, headers=headers) as upstream:
                rec.status = upstream.status
                out = web.StreamResponse(status=upstream.status)
                out.content_type = upstream.content_type
                if upstream.charset:
                    out.charset = upstream.charset
                await out.prepare(request)
                async for piece in upstream.content.iter_any():
                    if holding:
                        rec.ttft_s = time.monotonic() - t0
                        release()
                    await out.write(piece)
                await out.write_eof()
            self.served += 1
            return out
        except (aiohttp.ClientError, TimeoutError) as e:
            self.failed += 1
            self.dispatcher.set_health(got.replica, False)
            if out is not None and out.prepared:
                raise  # already mid-response: nothing valid left to send
            rec.status = 502
            return _error(502, f"replica {got.replica} unreachable: {e}", "bad_gateway")
        finally:
            release()

    async def handle_models(self, request: web.Request) -> web.Response:
        for s in self.dispatcher.states():
            if not s.healthy:
                continue
            try:
                async with self.session.get(f"{self.backends[s.rid]}/v1/models") as r:
                    return web.Response(status=r.status, body=await r.read(),
                                        content_type=r.content_type)
            except (aiohttp.ClientError, TimeoutError):
                self.dispatcher.set_health(s.rid, False)
        return _error(503, "no healthy replica", "overloaded")

    async def handle_health(self, request: web.Request) -> web.Response:
        ok = any(s.healthy for s in self.dispatcher.states())
        return web.Response(status=200 if ok else 503)

    async def handle_stats(self, request: web.Request) -> web.Response:
        return web.json_response(self.stats())

    def stats(self) -> dict[str, Any]:
        d = self.dispatcher
        return {
            "policy": self.cfg.policy,
            "alpha": self.cfg.alpha,
            "served": self.served,
            "failed": self.failed,
            "rejected": d.rejected,
            "waiting": d.waiting,
            "replicas": [
                {"backend": self.backends[s.rid], "healthy": s.healthy,
                 "queue_len": s.queue_len, "routed": d.routed[s.rid]}
                for s in d.states()
            ],
        }

    def _write(self, rec: Record) -> None:
        if self._log is not None:
            self._log.write(json.dumps(asdict(rec)) + "\n")
            self._log.flush()


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--backend", action="append", required=True,
                   help="base URL of one vLLM server; repeat for each replica")
    p.add_argument("--tokenizer", default="words",
                   help="Hugging Face model id of the served model, or 'words'")
    p.add_argument("--policy", choices=POLICIES, default="prefix-aware")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--max-queue", type=int, default=16)
    p.add_argument("--deadline", type=float, default=30.0, help="admission deadline, s")
    p.add_argument("--cache-blocks", type=int, default=2900,
                   help="assumed KV cache size of one replica, in 16-token blocks")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--log", help="append one JSON line per request to this file")
    a = p.parse_args(argv)

    cfg = RouterConfig(backends=tuple(a.backend), policy=a.policy, alpha=a.alpha,
                       max_queue=a.max_queue, admission_deadline_s=a.deadline,
                       cache_blocks=a.cache_blocks)
    with contextlib.ExitStack() as stack:
        log = stack.enter_context(open(a.log, "a")) if a.log else None
        web.run_app(Router(cfg, load(a.tokenizer), log).app(), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
