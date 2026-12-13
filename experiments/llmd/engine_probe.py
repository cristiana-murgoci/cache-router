"""Measure how one vLLM replica spends its engine steps, one request at a time.

Run it on the GPU machine while the replica serves nothing else:

    python3 engine_probe.py --url http://127.0.0.1:8000 --out probe.json

It sends a few small experiments straight to vLLM (no router) and, around
each request or group of requests, reads vLLM's own counters from /metrics:

* vllm:iteration_tokens_total_count  engine steps that ran
* vllm:request_queue_time_seconds, request_prefill_time_seconds,
  request_decode_time_seconds, time_to_first_token_seconds  (sum and count)
* vllm:prefix_cache_queries / hits

Experiments (every prompt is built like the load generator's: a shared prefix
of whole words and a unique tail):

  alone     three requests with the same prefix, one after another, each with
            max_tokens=1: the first, the second and the third request of an
            "application". Steps and prefill time of each show how the prompt
            is cut into chunks and from which request the prefix is reused.
  length    single requests of different lengths with a fresh prefix, to
            separate the cost of a step from the cost of a token.
  decode    one request with max_tokens=64 alone: the cost of a decode step.
  together  several requests with different prefixes sent at the same moment,
            max_tokens=1: whether their prefills share steps or queue up.
  mixed     the same single request while 16 or 48 other requests are busy
            decoding: what decoding sequences cost a prefill.
  traced    the experiments above again while one (or 16, or 48) small
            request keeps decoding in the background. That request gets one
            token per engine step, so the gaps between its tokens are the
            lengths of the steps, including the ones that carry another
            request's prefill chunk: how a prompt is cut into chunks, and
            what a step costs per prompt token and per decoding sequence.
  trains    (with --trains) several requests sent a fixed time apart while
            one small request decodes: how the steps look when one prefill
            follows another closely, at once, or after a pause.

Only the Python standard library is used. Output: one JSON document.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
import time
import urllib.request
from collections.abc import Sequence
from typing import Any

WANTED = ("vllm:iteration_tokens_total_count", "vllm:iteration_tokens_total_sum",
          "vllm:request_queue_time_seconds_sum", "vllm:request_prefill_time_seconds_sum",
          "vllm:request_decode_time_seconds_sum", "vllm:time_to_first_token_seconds_sum",
          "vllm:time_to_first_token_seconds_count", "vllm:prefix_cache_queries_total",
          "vllm:prefix_cache_hits_total", "vllm:prompt_tokens_total",
          "vllm:generation_tokens_total")
LINE = re.compile(r"^([a-zA-Z_:]+)(?:\{[^}]*\})? ([0-9.eE+-]+)$")
# The load generator's word list (experiments/loadgen.py): one token per word for this
# tokenizer, so 3,000 words make a prompt of about 3,004 tokens, as in the real runs.
VOCAB = ("time year people way day man thing woman life child world school state "
         "family student group country problem hand part place case week company "
         "system program question work government number night point home water "
         "room mother area money story fact month lot right study book eye job "
         "word business issue side kind head house service friend father power "
         "hour game line end member law car city community name").split()


def metrics(url: str) -> dict[str, float]:
    with urllib.request.urlopen(f"{url}/metrics", timeout=10) as resp:
        text = resp.read().decode()
    out = dict.fromkeys(WANTED, 0.0)
    for line in text.splitlines():
        m = LINE.match(line)
        if m and m.group(1) in out:
            out[m.group(1)] += float(m.group(2))
    return out


def words(seed: str, n: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(VOCAB) for _ in range(n))


def prompt(app: str, i: int, n_words: int, sharing: float = 0.5) -> str:
    shared = int(round(sharing * n_words))
    return f"{words('app-' + app, shared)} request-{app}-{i} {words(f'{app}-{i}', n_words - shared - 1)}"


def send(url: str, model: str, text: str, max_tokens: int, *, stamps: bool = False,
         stop: threading.Event | None = None) -> dict[str, Any]:
    """One streamed completion. With `stamps`, also record when it was sent and when each
    token arrived (seconds on this process's clock). With `stop`, hang up once it is set."""
    body = json.dumps({"model": model, "prompt": text, "max_tokens": max_tokens, "stream": True,
                       "temperature": 0.0, "ignore_eos": stop is not None,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(f"{url}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    res: dict[str, Any] = {"ttft_s": None, "total_s": None, "prompt_tokens": 0, "cached_tokens": 0}
    if stamps:
        res["sent_t"], res["token_t"] = t0, []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            if stop is not None and stop.is_set():
                break  # closing the connection makes vLLM abort the request
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            event = json.loads(line[5:])
            res.setdefault("id", event.get("id"))
            if event.get("choices") and stamps:
                res["token_t"].append(time.perf_counter())
            if event.get("choices") and res["ttft_s"] is None:
                res["ttft_s"] = time.perf_counter() - t0
            usage = event.get("usage")
            if usage:
                res["prompt_tokens"] = int(usage.get("prompt_tokens", 0))
                details = usage.get("prompt_tokens_details") or {}
                res["cached_tokens"] = int(details.get("cached_tokens") or 0)
    res["total_s"] = time.perf_counter() - t0
    return res


def settle(url: str) -> dict[str, float]:
    """Wait until the engine has stopped stepping, then return its counters."""
    last = metrics(url)
    while True:
        time.sleep(0.5)
        now = metrics(url)
        if now == last:
            return now
        last = now


def measured(url: str, model: str, texts: Sequence[str], max_tokens: int) -> dict[str, Any]:
    """Send `texts` at the same moment; report each reply and what the engine counted."""
    before = settle(url)
    replies: list[dict[str, Any]] = [{} for _ in texts]

    def work(i: int) -> None:
        replies[i] = send(url, model, texts[i], max_tokens)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(texts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    after = settle(url)
    delta = {k.removeprefix("vllm:"): round(after[k] - before[k], 6) for k in WANTED}
    return {"max_tokens": max_tokens, "replies": replies, "engine": delta}


def mixed(url: str, model: str, tag: str, background: int, n_words: int) -> dict[str, Any]:
    """Three single requests, one second apart, while `background` requests decode."""
    settle(url)
    busy = [threading.Thread(target=send, args=(url, model, prompt(f"{tag}-bg{background}-{j}",
                                                                   0, 200), 600))
            for j in range(background)]
    for t in busy:
        t.start()
    time.sleep(2.0)  # the background requests are now all decoding
    replies = []
    for i in range(3):
        replies.append(send(url, model, prompt(f"{tag}-mix{background}-{i}", 0, n_words), 1))
        time.sleep(1.0)
    for t in busy:
        t.join()
    return {"background": background, "replies": replies}


def traced(url: str, model: str, tag: str, background: int,
           jobs: Sequence[Sequence[str]]) -> dict[str, Any]:
    """Run `jobs` one after another (the prompts of one job at the same moment, one token
    each) while `background` small requests keep decoding; time the first one's tokens."""
    settle(url)
    stop = threading.Event()
    watched: dict[str, Any] = {}

    def background_request(j: int) -> None:
        res = send(url, model, prompt(f"{tag}-bg-{j}", 0, 200), 4000, stamps=j == 0, stop=stop)
        if j == 0:
            watched.update(res)

    busy = [threading.Thread(target=background_request, args=(j,)) for j in range(background)]
    for t in busy:
        t.start()
    time.sleep(2.0)  # the background requests are now all decoding
    done = []
    for texts in jobs:
        replies: list[dict[str, Any]] = [{} for _ in texts]

        def work(i: int, texts: Sequence[str] = texts,
                 replies: list[dict[str, Any]] = replies) -> None:
            replies[i] = send(url, model, texts[i], 1, stamps=True)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(len(texts))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        done.append(replies)
        time.sleep(1.0)
    stop.set()
    for t in busy:
        t.join()
    return {"background": background, "background_token_t": watched.get("token_t", []),
            "jobs": done}


def train(url: str, model: str, tag: str, spacing: float,
          texts: Sequence[str]) -> dict[str, Any]:
    """Send `texts` `spacing` seconds apart (one token each) while one small request
    decodes in the background; time that request's tokens."""
    settle(url)
    stop = threading.Event()
    watched: dict[str, Any] = {}

    def background_request() -> None:
        watched.update(send(url, model, prompt(f"{tag}-bg", 0, 200), 4000, stamps=True,
                            stop=stop))

    busy = threading.Thread(target=background_request)
    busy.start()
    time.sleep(2.0)
    replies: list[dict[str, Any]] = [{} for _ in texts]
    start = time.perf_counter()

    def work(i: int) -> None:
        time.sleep(max(0.0, start + i * spacing - time.perf_counter()))
        replies[i] = send(url, model, texts[i], 1, stamps=True)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(texts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    time.sleep(0.5)
    stop.set()
    busy.join()
    return {"what": f"train, {spacing * 1000:.0f} ms apart", "background": 1,
            "background_token_t": watched.get("token_t", []), "jobs": [[r] for r in replies]}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--words", type=int, default=3000, help="prompt length of the main experiments")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tag", default=str(int(time.time())), help="makes the prefixes new")
    p.add_argument("--out", default="probe.json")
    p.add_argument("--trains", action="store_true", help="run only the trains experiment")
    a = p.parse_args(argv)
    url = a.url.rstrip("/")
    if a.trains:
        send(url, a.model, prompt(f"{a.tag}-warm", 0, 200), 4)
        trains = []
        for spacing in (0.6, 0.4, 0.3, 0.2, 0.1, 0.02):  # different applications: all misses
            trains.append(train(url, a.model, f"{a.tag}-s{spacing}", spacing,
                                [prompt(f"{a.tag}-train{spacing}-{i}", 0, a.words)
                                 for i in range(6)]))
        for spacing in (0.4, 0.25, 0.1):  # one application: two misses, then hits
            trains.append(train(url, a.model, f"{a.tag}-h{spacing}", spacing,
                                [prompt(f"{a.tag}-same{spacing}", i, a.words)
                                 for i in range(8)]))
        with open(a.out, "w") as f:
            json.dump({"words": a.words, "traced": trains}, f, indent=1)
        print(f"wrote {a.out}")
        return
    out: dict[str, Any] = {"words": a.words, "alone": [], "length": [], "decode": [],
                           "together": [], "mixed": [], "traced": []}

    send(url, a.model, prompt(f"{a.tag}-warm", 0, 200), 4)  # first request after a start is slow
    for r in range(a.repeats):
        app = f"{a.tag}-alone{r}"
        out["alone"].append([measured(url, a.model, [prompt(app, i, a.words)], 1)
                             for i in range(4)])
    for n_words in (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 6000, 8000):
        for r in range(2):
            out["length"].append({"words": n_words, **measured(
                url, a.model, [prompt(f"{a.tag}-len{n_words}-{r}", 0, n_words)], 1)})
    for r in range(a.repeats):
        out["decode"].append(measured(url, a.model,
                                      [prompt(f"{a.tag}-dec{r}", 0, a.words)], 64))
    for k in (2, 4, 8):
        for r in range(2):
            out["together"].append({"k": k, **measured(
                url, a.model, [prompt(f"{a.tag}-tog{k}-{r}-{j}", 0, a.words) for j in range(k)],
                1)})
    for background in (16, 48):
        out["mixed"].append(mixed(url, a.model, a.tag, background, a.words))

    def one(app: str, i: int, n_words: int = a.words) -> str:
        return prompt(f"{a.tag}-tr-{app}", i, n_words)

    for r in range(a.repeats):  # four requests of one application, one after another
        out["traced"].append({"what": "alone", **traced(
            url, a.model, f"{a.tag}-a{r}", 1, [[one(f"alone{r}", i)] for i in range(4)])})
    out["traced"].append({"what": "length", **traced(
        url, a.model, f"{a.tag}-l", 1,
        [[one(f"len{n}", 0, n)] for n in (500, 1000, 1500, 2000, 2500, 3000, 4000, 6000, 8000)])})
    out["traced"].append({"what": "together", **traced(
        url, a.model, f"{a.tag}-t", 1,
        [[one(f"tog{k}-{j}", 0) for j in range(k)] for k in (2, 2, 4, 4, 8)])})
    for background in (16, 48):  # the same four requests while many sequences decode
        out["traced"].append({"what": "busy", **traced(
            url, a.model, f"{a.tag}-b{background}", background,
            [[one(f"busy{background}", i)] for i in range(4)])})
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
