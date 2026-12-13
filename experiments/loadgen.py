"""Open-loop load generator for the real router (or one vLLM server).

    python3 -m experiments.loadgen --url http://127.0.0.1:8080 --model mock-model \
        --n 240 --rate 2.0 --sharing 0.5 --prompt-words 4096 --out results/real.csv

Sends the same kind of workload as sim/workload.py, as real HTTP requests:
every prompt is [shared prefix of one application | unique tail], applications
are Zipf-distributed, arrivals are Poisson and everything derives from one
seed. With `--arrivals FILE` the arrival times are read from FILE instead (one
offset in seconds per line, e.g. real arrival times from a production trace,
see experiments/traces.py); the prompts are built the same way. Requests are sent at their scheduled time whether or not earlier ones
have finished (open loop), with `"stream": true`.

Per request it records the time to the first streamed token (TTFT, measured at
the client), the HTTP status, and the prompt and cached token counts the
server reports in `usage`. Prompts are built from whole words, so
`--prompt-words` is exact with the mock backend and only approximate in tokens
with a real model; the reported `prompt_tokens` is the truth.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import random
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import aiohttp

VOCAB = ("time year people way day man thing woman life child world school state "
         "family student group country problem hand part place case week company "
         "system program question work government number night point home water "
         "room mother area money story fact month lot right study book eye job "
         "word business issue side kind head house service friend father power "
         "hour game line end member law car city community name").split()


@dataclass(frozen=True)
class LoadSpec:
    n: int = 240
    rate: float = 2.0  # requests / second
    rate2: float = 0.0  # if > 0, the rate from `switch_at` seconds onward (a step in load)
    switch_at: float = 0.0
    prompt_words: int = 4096
    sharing: float = 0.5
    n_apps: int = 32
    zipf_s: float = 1.1
    max_tokens: int = 16
    seed: int = 0
    arrivals: tuple[float, ...] = ()  # if given: these arrival times, and n = len(arrivals)


@dataclass
class Result:
    rid: int
    app: int
    scheduled: float  # seconds after the start of the run
    status: int = 0
    ttft_s: float | None = None
    total_s: float | None = None
    prompt_tokens: int = 0
    cached_tokens: int = 0


def _words(rng: random.Random, n: int) -> list[str]:
    return [rng.choice(VOCAB) for _ in range(n)]


def build(spec: LoadSpec) -> list[tuple[float, int, str]]:
    """(arrival time, application, prompt text) for every request."""
    return list(iter_requests(spec))


def iter_requests(spec: LoadSpec) -> Iterator[tuple[float, int, str]]:
    """The requests of `build`, one at a time, so a long run never holds every prompt."""
    rng = random.Random(spec.seed)
    shared = int(round(spec.sharing * spec.prompt_words))
    weights = [1.0 / (k ** spec.zipf_s) for k in range(1, spec.n_apps + 1)]
    prefixes = [" ".join(_words(random.Random(f"{spec.seed}-app-{a}"), shared))
                for a in range(spec.n_apps)]
    t = 0.0
    for i in range(len(spec.arrivals) if spec.arrivals else spec.n):
        if spec.arrivals:
            t = spec.arrivals[i]
        else:
            current = spec.rate2 if spec.rate2 > 0 and t >= spec.switch_at else spec.rate
            t += rng.expovariate(current)
        app = rng.choices(range(spec.n_apps), weights)[0]
        # The request id comes first in the tail so tails diverge immediately.
        tail = [f"request-{spec.seed}-{i}"] + _words(rng, spec.prompt_words - shared - 1)
        yield t, app, (prefixes[app] + " " + " ".join(tail)).strip()


async def _one(session: aiohttp.ClientSession, url: str, model: str, max_tokens: int,
               prompt: str, res: Result, t_start: float) -> None:
    await asyncio.sleep(max(0.0, t_start + res.scheduled - time.monotonic()))
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "stream": True,
            "temperature": 0.0, "stream_options": {"include_usage": True}}
    t0 = time.monotonic()
    try:
        async with session.post(f"{url}/v1/completions", json=body) as resp:
            res.status = resp.status
            async for raw in resp.content:
                line = raw.strip()
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                if res.ttft_s is None and event.get("choices"):
                    res.ttft_s = time.monotonic() - t0
                usage = event.get("usage")
                if usage:
                    res.prompt_tokens = int(usage.get("prompt_tokens", 0))
                    details = usage.get("prompt_tokens_details") or {}
                    res.cached_tokens = int(details.get("cached_tokens") or 0)
    except (aiohttp.ClientError, TimeoutError, json.JSONDecodeError):
        res.status = res.status or -1
    res.total_s = time.monotonic() - t0


async def run(url: str, model: str, spec: LoadSpec) -> list[Result]:
    results: list[Result] = []
    tasks: list[asyncio.Task[None]] = []
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        t_start = time.monotonic() + 0.5
        for i, (t, app, prompt) in enumerate(iter_requests(spec)):
            res = Result(i, app, t)
            results.append(res)
            # Build each request shortly before it is due, so memory stays small on long runs.
            ahead = t_start + t - 2.0 - time.monotonic()
            if ahead > 0:
                await asyncio.sleep(ahead)
            tasks.append(asyncio.create_task(
                _one(session, url.rstrip("/"), model, spec.max_tokens, prompt, res, t_start)))
        await asyncio.gather(*tasks)
    return results


def percentile(xs: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]; NaN for an empty sample."""
    if not xs:
        return math.nan
    s = sorted(xs)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def summarize(results: Sequence[Result], warmup_frac: float = 0.1) -> dict[str, float]:
    kept = [r for r in results if r.rid >= int(warmup_frac * len(results))]
    ok = [r for r in kept if r.status == 200 and r.ttft_s is not None]
    ttft = [r.ttft_s for r in ok if r.ttft_s is not None]
    prompt = sum(r.prompt_tokens for r in ok)
    return {
        "n": len(kept),
        "ok": len(ok),
        "rejected": sum(1 for r in kept if r.status == 503),
        "errors": sum(1 for r in kept if r.status not in (200, 503)),
        "hit_rate": sum(r.cached_tokens for r in ok) / prompt if prompt else math.nan,
        "ttft_p50": percentile(ttft, 50),
        "ttft_p99": percentile(ttft, 99),
        "ttft_mean": sum(ttft) / len(ttft) if ttft else math.nan,
    }


def write_csv(path: Path, results: Sequence[Result]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[x.name for x in fields(Result)])
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))


def main(argv: Sequence[str] | None = None) -> None:
    d = LoadSpec()
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--url", required=True, help="router (or vLLM) base URL")
    p.add_argument("--model", required=True, help="model name to put in each request")
    p.add_argument("--n", type=int, default=d.n)
    p.add_argument("--rate", type=float, default=d.rate)
    p.add_argument("--rate2", type=float, default=0.0,
                   help="switch to this rate at --switch-at seconds (a load step)")
    p.add_argument("--switch-at", type=float, default=0.0)
    p.add_argument("--prompt-words", type=int, default=d.prompt_words)
    p.add_argument("--sharing", type=float, default=d.sharing)
    p.add_argument("--apps", type=int, default=d.n_apps)
    p.add_argument("--zipf", type=float, default=d.zipf_s)
    p.add_argument("--max-tokens", type=int, default=d.max_tokens)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--arrivals", type=Path,
                   help="arrival times, one offset in seconds per line (replaces --n, --rate)")
    p.add_argument("--out", type=Path, help="write one CSV row per request here")
    a = p.parse_args(argv)
    arrivals = (tuple(float(x) for x in a.arrivals.read_text().split()) if a.arrivals else ())
    spec = LoadSpec(n=len(arrivals) or a.n, rate=a.rate, rate2=a.rate2, switch_at=a.switch_at,
                    prompt_words=a.prompt_words, sharing=a.sharing, n_apps=a.apps, zipf_s=a.zipf,
                    max_tokens=a.max_tokens, seed=a.seed, arrivals=arrivals)
    results = asyncio.run(run(a.url, a.model, spec))
    if a.out:
        write_csv(a.out, results)
    print(json.dumps(summarize(results)))


if __name__ == "__main__":
    main()
