"""Fake EC2 machines on this computer, for tests and dry runs. It makes no AWS call.

`FakeCloud` keeps the state of a few pretend instances. `start` makes one
"pending" and, `pending_s` later, "running". `stop` kills its server and makes
it "stopping" and, `stopping_s` later, "stopped"; `power_off` does the same
without a cloud call, as a machine that shuts itself down. `FakeHost` is the matching
Host. SSH "answers" `ssh_s` after the machine is running. The launch command
does what start_vllm.sh followed by `tail -F ~/vllm.log` does on a real
machine: it starts a mock vLLM replica as a detached process that writes a
vLLM-like log, then prints that log until it is killed.

The replica (`MockVllm`) is router/mock_backend.py's server, plus the gauges
and the counter of finished requests that vLLM exports, so the autoscaler
reads it as it reads a real replica.

`drive_load` sends Poisson load to whatever replicas an endpoints file lists,
re-reading it for every request, as llm-d's EPP does when the file is
replaced. Each request goes to the replica with the fewest requests in flight.

Run as a module, this file is the two helper processes:

    python3 -m experiments.fake_cloud replica --port 8123 [--delay 0.5]
    python3 -m experiments.fake_cloud launch --port 8123 --log X --pidfile Y [--delay 0.5]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import aiohttp
from aiohttp import web

from experiments.cloud import (CapacityError, CloudError, DirectTunnel, Instance, Tunnel,
                               free_port)
from router.mock_backend import MockBackend

REPO = Path(__file__).resolve().parent.parent
MOCK_MODEL = "mock-model"


@dataclass
class _Machine:
    id: str
    state: str = "stopped"
    until: float = 0.0  # when "pending" or "stopping" ends (monotonic)
    running_at: float = 0.0
    port: int = 0
    stale: int = 0  # reads left that still say "stopped" after a start


class FakeCloud:
    """A Cloud with pretend machines. Calls may come from several threads."""

    def __init__(self, ids: Iterable[str], workdir: Path, *, pending_s: float = 0.3,
                 stopping_s: float = 0.3, fail_starts: int = 0,
                 bounce_starts: int = 0, stale_reads: int = 0) -> None:
        self.machines = {i: _Machine(i) for i in ids}
        self.workdir = workdir
        self.pending_s = pending_s
        self.stopping_s = stopping_s
        self.fail_starts = fail_starts  # the next this many starts find no capacity
        # the next this many accepted starts leave the machine stopped, as when AWS
        # accepts a start and then finds no capacity
        self.bounce_starts = bounce_starts
        # after each accepted start, this many reads still say "stopped", as EC2's
        # reads can lag its writes
        self.stale_reads = stale_reads
        self.calls: list[tuple[str, str]] = []  # (start|stop, instance id), in order
        self.powered_off: list[str] = []  # machines told to power themselves off, in order
        self._lock = threading.Lock()
        workdir.mkdir(parents=True, exist_ok=True)

    def _get(self, instance_id: str) -> _Machine:
        m = self.machines.get(instance_id)
        if m is None:
            raise CloudError(f"InvalidInstanceID.NotFound: {instance_id}")
        now = time.monotonic()
        if m.state == "pending" and now >= m.until:
            m.state, m.running_at = "running", m.until
        elif m.state == "stopping" and now >= m.until:
            m.state = "stopped"
        return m

    def start(self, instance_id: str) -> None:
        with self._lock:
            self.calls.append(("start", instance_id))
            m = self._get(instance_id)
            if self.fail_starts > 0:
                self.fail_starts -= 1
                raise CapacityError("InsufficientInstanceCapacity (fake)")
            if m.state in ("pending", "running"):
                return  # as on EC2, starting a started machine does nothing
            if m.state != "stopped":
                raise CloudError(f"IncorrectInstanceState: {instance_id} is {m.state}")
            if self.bounce_starts > 0:
                self.bounce_starts -= 1
                return
            m.state, m.until, m.port = "pending", time.monotonic() + self.pending_s, free_port()
            m.stale = self.stale_reads

    def stop(self, instance_id: str) -> None:
        with self._lock:
            self.calls.append(("stop", instance_id))
            m = self._get(instance_id)
            if m.state in ("stopping", "stopped"):
                return
            self._kill(m)
            m.state, m.until = "stopping", time.monotonic() + self.stopping_s

    def state(self, instance_id: str) -> Instance:
        with self._lock:
            m = self._get(instance_id)
            if m.stale > 0 and m.state == "pending":
                m.stale -= 1
                return Instance(instance_id, "stopped", None, "127.0.0.1")
            return Instance(instance_id, m.state,
                            "127.0.0.1" if m.state == "running" else None, "127.0.0.1")

    def pidfile(self, instance_id: str) -> Path:
        return self.workdir / f"{instance_id}.pid"

    def _kill(self, m: _Machine) -> None:
        pf = self.pidfile(m.id)
        try:
            pid = int(pf.read_text())
        except (OSError, ValueError):
            return
        pf.unlink(missing_ok=True)
        _terminate(pid)

    def power_off(self, instance_id: str) -> bool:
        """The machine powers itself off (no cloud call): as `stop`, if it is running."""
        with self._lock:
            m = self._get(instance_id)
            if m.state != "running":
                return False
            self._kill(m)
            m.state, m.until = "stopping", time.monotonic() + self.stopping_s
            self.powered_off.append(instance_id)
            return True

    def boot_now(self, instance_id: str) -> None:
        """Make a machine running at once (for replicas the controller does not manage)."""
        with self._lock:
            m = self._get(instance_id)
            if m.state != "running":
                m.state, m.running_at, m.port = "running", time.monotonic(), free_port()

    def close(self) -> None:
        """Kill every server still running, and mark every machine stopped."""
        with self._lock:
            for m in self.machines.values():
                self._kill(m)
                m.state = "stopped"


def _terminate(pid: int, wait_s: float = 5.0) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return  # it was our child, and is now reaped
        except ChildProcessError:
            pass  # not our child: whoever started it reaps it
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


@dataclass
class FakeHost:
    """The Host for FakeCloud's machines."""

    cloud: FakeCloud
    ssh_s: float = 0.2
    delay_s: float = 0.3  # the fake vLLM's start-up time, spread over its log stages

    async def reachable(self, inst: Instance) -> bool:
        st = self.cloud.state(inst.id)
        m = self.cloud.machines[inst.id]
        return st.state == "running" and time.monotonic() >= m.running_at + self.ssh_s

    async def open(self, inst: Instance) -> Tunnel:
        return DirectTunnel(f"http://127.0.0.1:{self.cloud.machines[inst.id].port}")

    def launch_command(self, inst: Instance) -> list[str]:
        m = self.cloud.machines[inst.id]
        return ["env", f"PYTHONPATH={REPO}", sys.executable, "-m", "experiments.fake_cloud",
                "launch", "--port", str(m.port), "--delay", str(self.delay_s),
                "--log", str(self.cloud.workdir / f"{inst.id}.vllm.log"),
                "--pidfile", str(self.cloud.pidfile(inst.id))]

    def endpoint(self, inst: Instance) -> tuple[str, int]:
        return "127.0.0.1", self.cloud.machines[inst.id].port

    async def power_off(self, inst: Instance) -> bool:
        return self.cloud.power_off(inst.id)

    def spawn(self, instance_id: str) -> None:
        """Start a replica on a running machine and return at once (no log is followed)."""
        m = self.cloud.machines[instance_id]
        log = self.cloud.workdir / f"{instance_id}.vllm.log"
        with open(log, "w") as f:
            p = subprocess.Popen(_replica_argv(m.port, self.delay_s), stdout=f,
                                 stderr=subprocess.STDOUT, start_new_session=True,
                                 env=_env())
        self.cloud.pidfile(instance_id).write_text(str(p.pid))


# ---------------------------------------------------------------- the mock replica

class _CountingLock(asyncio.Lock):
    """An asyncio lock that knows how many tasks are waiting to take it."""

    def __init__(self) -> None:
        super().__init__()
        self.waiting = 0

    async def acquire(self) -> Literal[True]:
        self.waiting += 1
        try:
            return await super().acquire()
        finally:
            self.waiting -= 1


class MockVllm(MockBackend):
    """The mock backend with vLLM's num_requests_waiting / num_requests_running
    gauges and its request_success_total counter."""

    def __init__(self) -> None:
        super().__init__()
        self._counting = _CountingLock()
        self._prefill = self._counting  # requests queue here for their prefill
        self.inflight = 0
        self.finished = 0

    async def handle_generate(self, request: web.Request) -> web.StreamResponse:
        self.inflight += 1
        try:
            return await super().handle_generate(request)
        finally:
            self.inflight -= 1
            self.finished += 1

    async def handle_metrics(self, request: web.Request) -> web.Response:
        base = await super().handle_metrics(request)
        m, waiting = self.cfg.model, self._counting.waiting
        return web.Response(text=(base.text or "") + (
            f'vllm:num_requests_waiting{{model_name="{m}"}} {waiting}\n'
            f'vllm:num_requests_running{{model_name="{m}"}} {self.inflight - waiting}\n'
            f'vllm:request_success_total{{finished_reason="length",model_name="{m}"}} '
            f'{self.finished}\n'))


async def _serve(port: int, delay: float) -> None:
    say = [  # (share of the delay, line): lines that coldstart.parse recognises
        (0.0, "INFO api_server.py: vLLM API server version 0.34.0 (fake replica)"),
        (0.1, "INFO core.py: Initializing a V1 LLM engine (fake) with config: ..."),
        (0.1, f"INFO loader.py: Starting to load model {MOCK_MODEL}..."),
        (0.3, f"INFO loader.py: Loading weights took {0.3 * delay:.2f} seconds"),
        (0.1, "INFO kv_cache_utils.py: GPU KV cache size: 46,512 tokens"),
        (0.3, f"INFO gpu_model_runner.py: Graph capturing finished in {0.3 * delay:.2f} secs"),
        (0.1, "INFO core.py: init engine (profile, create kv cache, warmup model) took "
              f"{0.5 * delay:.2f} seconds"),
    ]
    for share, line in say:
        await asyncio.sleep(share * delay)
        print(line, flush=True)
    runner = web.AppRunner(MockVllm().app(), access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    print("INFO:     Application startup complete.", flush=True)
    await asyncio.Event().wait()


def _env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(REPO)}


def _replica_argv(port: int, delay: float) -> list[str]:
    return [sys.executable, "-m", "experiments.fake_cloud", "replica", "--port", str(port),
            "--delay", str(delay)]


def _launch(port: int, delay: float, log: Path, pidfile: Path) -> int:
    """Start a detached replica writing `log`, then print the log until the replica exits."""
    with open(log, "w") as f:
        p = subprocess.Popen(_replica_argv(port, delay), stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True, env=_env())
    pidfile.write_text(str(p.pid))
    with open(log) as f:
        partial = ""
        while True:
            chunk = f.readline()
            if chunk:
                partial += chunk
                if partial.endswith("\n"):
                    print(partial.rstrip("\n"), flush=True)
                    partial = ""
                continue
            if p.poll() is not None:
                return 0
            time.sleep(0.02)


# ---------------------------------------------------------------- load

@dataclass
class LoadStats:
    sent: int = 0
    ok: int = 0
    failed: int = 0
    by_replica: dict[str, int] = field(default_factory=dict)


async def drive_load(endpoints: Callable[[], list[tuple[str, str]]],
                     phases: Sequence[tuple[float, float]], *, prompt_words: int = 300,
                     max_tokens: int = 4, seed: int = 0) -> LoadStats:
    """Send Poisson load: for each (seconds, requests/s) phase in turn.

    `endpoints()` gives the replicas to use now, as (name, base URL). Prompts are
    unique, so nothing is served from a prefix cache.
    """
    rng = random.Random(seed)
    stats = LoadStats()
    inflight: dict[str, int] = {}
    tasks: set[asyncio.Task[None]] = set()
    loop = asyncio.get_running_loop()

    async def one(session: aiohttp.ClientSession, name: str, base: str, prompt: str) -> None:
        inflight[name] = inflight.get(name, 0) + 1
        try:
            async with session.post(f"{base}/v1/completions",
                                    json={"model": MOCK_MODEL, "prompt": prompt,
                                          "max_tokens": max_tokens}) as r:
                await r.read()
                if r.status == 200:
                    stats.ok += 1
                    stats.by_replica[name] = stats.by_replica.get(name, 0) + 1
                else:
                    stats.failed += 1
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError):
            stats.failed += 1
        finally:
            inflight[name] -= 1

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        for seconds, rate in phases:
            end = loop.time() + seconds
            if rate <= 0:
                await asyncio.sleep(seconds)
                continue
            while True:
                await asyncio.sleep(rng.expovariate(rate))
                if loop.time() >= end:
                    break
                eps = endpoints()
                if not eps:
                    stats.failed += 1
                    continue
                name, base = min(eps, key=lambda e: (inflight.get(e[0], 0), e[0]))
                prompt = " ".join(f"w{rng.randrange(10 ** 9)}" for _ in range(prompt_words))
                stats.sent += 1
                t = asyncio.create_task(one(session, name, base, prompt))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
        if tasks:
            await asyncio.gather(*tasks)
    return stats


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replica", help="serve a mock replica on --port")
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--delay", type=float, default=0.3)
    la = sub.add_parser("launch", help="start a detached replica and print its log")
    la.add_argument("--port", type=int, required=True)
    la.add_argument("--delay", type=float, default=0.3)
    la.add_argument("--log", type=Path, required=True)
    la.add_argument("--pidfile", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "replica":
        asyncio.run(_serve(a.port, a.delay))
        return 0
    return _launch(a.port, a.delay, a.log, a.pidfile)


if __name__ == "__main__":
    raise SystemExit(main())
