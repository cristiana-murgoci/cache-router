"""A fake vLLM server, for testing the router without a GPU.

    python3 -m router.mock_backend --port 8001

It speaks enough of the OpenAI API for the router and the load generator
(`/v1/completions`, `/v1/chat/completions`, streaming or not, `/health`,
`/v1/models`, `/metrics`) and behaves like the simulated replica in
sim/engine.py: prefills run one at a time, a prefill costs time for every
token not in its LRU block cache, and decoding runs in the background at a
fixed time per token. It generates no real text.

`usage.prompt_tokens_details.cached_tokens` in its answers and the
`vllm:prefix_cache_*` counters on `/metrics` use the names vLLM uses, so the
measurement code can be written once.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from aiohttp import web

from router.blocks import BLOCK_SIZE, chain
from router.server import prompt_tokens
from router.tokenize import WordTokenizer
from sim.cache import LRUBlockCache


@dataclass(frozen=True)
class MockConfig:
    cache_blocks: int = 2900
    prefill_overhead_s: float = 0.020
    prefill_s_per_token: float = 1 / 5000
    cached_s_per_token: float = 1 / 100_000
    decode_step_s: float = 0.025
    default_max_tokens: int = 16
    model: str = "mock-model"


class MockBackend:
    def __init__(self, cfg: MockConfig | None = None) -> None:
        self.cfg = cfg or MockConfig()
        self.cache = LRUBlockCache(self.cfg.cache_blocks)
        self._tok = WordTokenizer()
        self._prefill = asyncio.Lock()  # one prefill at a time, FCFS
        self.requests = 0
        self.query_tokens = 0
        self.hit_tokens = 0

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_post("/v1/completions", self.handle_generate)
        app.router.add_post("/v1/chat/completions", self.handle_generate)
        app.router.add_get("/v1/models", self.handle_models)
        app.router.add_get("/health", self.handle_health)
        app.router.add_get("/metrics", self.handle_metrics)
        return app

    async def handle_generate(self, request: web.Request) -> web.StreamResponse:
        try:
            body = json.loads(await request.read())
            tokens = prompt_tokens(request.path, body, self._tok)
        except ValueError as e:
            return web.json_response({"error": {"message": str(e)}}, status=400)
        chat = request.path.endswith("/chat/completions")
        n_out = int(body.get("max_tokens") or self.cfg.default_max_tokens)
        blocks = chain(tokens)

        async with self._prefill:
            cached = self.cache.match(blocks) * BLOCK_SIZE
            uncached = len(tokens) - cached
            await asyncio.sleep(self.cfg.prefill_overhead_s
                                + uncached * self.cfg.prefill_s_per_token
                                + cached * self.cfg.cached_s_per_token)
            self.cache.store(blocks)
        self.requests += 1
        self.query_tokens += len(tokens)
        self.hit_tokens += cached
        usage = {
            "prompt_tokens": len(tokens),
            "completion_tokens": n_out,
            "total_tokens": len(tokens) + n_out,
            "prompt_tokens_details": {"cached_tokens": cached},
        }

        if not body.get("stream"):
            await asyncio.sleep(n_out * self.cfg.decode_step_s)
            text = " ".join(["tok"] * n_out)
            choice: dict[str, Any] = (
                {"index": 0, "message": {"role": "assistant", "content": text},
                 "finish_reason": "length"} if chat
                else {"index": 0, "text": text, "finish_reason": "length"})
            return web.json_response({"id": f"mock-{self.requests}", "model": self.cfg.model,
                                      "choices": [choice], "usage": usage})

        out = web.StreamResponse()
        out.content_type = "text/event-stream"
        await out.prepare(request)
        for i in range(n_out):
            if i:
                await asyncio.sleep(self.cfg.decode_step_s)
            piece: dict[str, Any] = (
                {"index": 0, "delta": {"content": "tok "}} if chat
                else {"index": 0, "text": "tok "})
            await out.write(_sse({"id": f"mock-{self.requests}", "choices": [piece]}))
        await out.write(_sse({"id": f"mock-{self.requests}", "choices": [], "usage": usage}))
        await out.write(b"data: [DONE]\n\n")
        await out.write_eof()
        return out

    async def handle_models(self, request: web.Request) -> web.Response:
        return web.json_response({"object": "list",
                                  "data": [{"id": self.cfg.model, "object": "model"}]})

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.Response(status=200)

    async def handle_metrics(self, request: web.Request) -> web.Response:
        m = self.cfg.model
        return web.Response(text=(
            f'vllm:prefix_cache_queries_total{{model_name="{m}"}} {self.query_tokens}\n'
            f'vllm:prefix_cache_hits_total{{model_name="{m}"}} {self.hit_tokens}\n'))


def _sse(obj: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--cache-blocks", type=int, default=2900)
    a = p.parse_args(argv)
    web.run_app(MockBackend(MockConfig(cache_blocks=a.cache_blocks)).app(),
                host=a.host, port=a.port)


if __name__ == "__main__":
    main()
