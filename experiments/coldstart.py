"""Time a serving engine's cold start, stage by stage.

    python3 -m experiments.coldstart --model meta-llama/Llama-3.1-8B-Instruct \
        --out results/coldstart_a10g_run1.json -- --enable-prefix-caching

Starts `vllm serve` as a child process and records, in seconds since launch:

* every line the server prints (the full timestamped log is kept);
* when `/health` first answers 200 (the server is ready);
* when the first token of a first request arrives.

Stages are then read off the log in two ways. `markers` are the times at
which known log lines first appear (weights loaded, graphs captured, ...).
`reported` are the durations the server states about itself ("... took 3.2
seconds"). The marker patterns are written loosely because log wording
changes between vLLM versions: always check them against `log` in the output
of a first run, and add patterns for anything that is missing.

Standard library only, so it runs on a fresh GPU instance. `--command` runs
any other server instead of `vllm serve` (used by the tests).
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

# name -> pattern; the first log line matching a pattern sets the marker.
MARKERS: dict[str, str] = {
    "api_server_started": r"api server version|vllm api server",
    "engine_init_started": r"initializ\w+ (a |an )?(v1 )?(llm )?engine|engine core",
    "weights_load_started": r"starting to load model|loading (model )?weights|loading safetensors",
    "weights_loaded": r"loading weights took|model loading took|loaded (model )?weights",
    "kv_cache_sized": r"gpu kv cache size|kv cache (size|memory)|maximum concurrency",
    "graph_capture_done": r"graph captur\w+ finished",
    "engine_ready": r"init engine|engine .* (ready|took)",
    "http_ready": r"application startup complete|uvicorn running",
}
# A number followed by a seconds unit: "took 6.31 seconds", "finished in 8 secs",
# "took 14.99 GiB and 6.52 seconds" (the GiB figure is skipped: wrong unit).
_REPORTED = re.compile(r"(?<![\w.])(?P<s>\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\b",
                       re.IGNORECASE)


@dataclass
class Timing:
    command: list[str]
    ready_s: float | None = None  # launch -> /health 200
    first_token_s: float | None = None  # launch -> first streamed token
    first_request_s: float | None = None  # first request sent -> its first token
    exit_code: int | None = None
    launched_epoch: float | None = None  # wall-clock time of the launch, to line up with other clocks
    markers: dict[str, float] = field(default_factory=dict)
    reported: list[tuple[float, str, float]] = field(default_factory=list)
    log: list[tuple[float, str]] = field(default_factory=list)


def parse(log: Sequence[tuple[float, str]]) -> tuple[dict[str, float],
                                                     list[tuple[float, str, float]]]:
    """Markers and self-reported durations found in a timestamped log."""
    markers: dict[str, float] = {}
    reported: list[tuple[float, str, float]] = []
    compiled = {k: re.compile(v, re.IGNORECASE) for k, v in MARKERS.items()}
    for t, line in log:
        for name, pat in compiled.items():
            if name not in markers and pat.search(line):
                markers[name] = t
        m = _REPORTED.search(line)
        if m:
            reported.append((t, line[: m.start()].strip(), float(m.group("s"))))
    return markers, reported


def stages(t: Timing) -> list[tuple[str, float]]:
    """Consecutive gaps between the events that were observed, in order."""
    events = sorted(t.markers.items(), key=lambda kv: kv[1])
    if t.ready_s is not None:
        events.append(("health_ok", t.ready_s))
    if t.first_token_s is not None:
        events.append(("first_token", t.first_token_s))
    events.sort(key=lambda kv: kv[1])
    out: list[tuple[str, float]] = []
    prev_name, prev_t = "launch", 0.0
    for name, when in events:
        out.append((f"{prev_name} -> {name}", when - prev_t))
        prev_name, prev_t = name, when
    return out


def _healthy(base: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=1.0) as r:
            return bool(r.status == 200)
    except (urllib.error.URLError, OSError):
        return False


def _first_token(base: str, model: str, prompt: str) -> float | None:
    """Seconds from sending one streaming completion to its first data chunk."""
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": 8,
                       "stream": True, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"{base}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=600.0) as r:
            for raw in r:
                if raw.startswith(b"data: ") and raw.strip() != b"data: [DONE]":
                    return time.monotonic() - t0
    except (urllib.error.URLError, OSError):
        return None
    return None


def measure(command: Sequence[str], base: str, model: str, *, timeout_s: float = 1800.0,
            prompt: str = "Hello, my name is", poll_s: float = 0.05) -> Timing:
    """Launch `command`, wait until it serves, time one request, stop it."""
    out = Timing(command=list(command))
    out.launched_epoch = time.time()
    t0 = time.monotonic()
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            out.log.append((time.monotonic() - t0, line.rstrip("\n")))

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        while time.monotonic() - t0 < timeout_s and proc.poll() is None:
            if _healthy(base):
                out.ready_s = time.monotonic() - t0
                break
            time.sleep(poll_s)
        if out.ready_s is not None:
            sent = time.monotonic() - t0
            took = _first_token(base, model, prompt)
            if took is not None:
                out.first_request_s = took
                out.first_token_s = sent + took
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        out.exit_code = proc.returncode
        reader.join(timeout=5)
    out.markers, out.reported = parse(out.log)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--model", required=True, help="model id to serve and to request")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--command", help="full server command to run instead of `vllm serve`")
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--out", type=Path, help="write the full result as JSON here")
    p.add_argument("extra", nargs="*", help="extra arguments for `vllm serve` (after --)")
    a = p.parse_args(argv)

    command = (shlex.split(a.command) if a.command
               else ["vllm", "serve", a.model, "--port", str(a.port), *a.extra])
    t = measure(command, f"http://127.0.0.1:{a.port}", a.model, timeout_s=a.timeout)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(asdict(t), indent=1))

    for name, secs in stages(t):
        print(f"{secs:9.2f} s  {name}")
    print(f"{'':9}    ready after {t.ready_s} s, first token after {t.first_token_s} s")
    if t.reported:
        print("durations the server reported about itself:")
        for when, what, secs in t.reported:
            print(f"{secs:9.2f} s  (at {when:7.2f})  {what[-90:]}")
    if t.ready_s is None:
        print("server never became healthy; last log lines:", file=sys.stderr)
        for _, line in t.log[-15:]:
            print("  " + line, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
