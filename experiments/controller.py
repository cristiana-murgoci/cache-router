"""The real autoscaler: the simulator's rules, acting on EC2 machines and llm-d.

    # Replica 0 (gpu0, which also runs the router) is always on; gpu1 is
    # started and stopped by the rule.
    python3 -m experiments.controller --rule threshold \
        --fixed vllm-0=172.31.82.116@GPU0_PUBLIC_IP \
        --instance i-00ec1466bdb66e095=vllm-1 --allow i-00ec1466bdb66e095 \
        --max-instances 1 --router-host GPU0_PUBLIC_IP --log results/f1/threshold_1.jsonl
    # The same against fake machines and mock replicas on this computer:
    python3 -m experiments.controller --dry-run --log /tmp/dry.jsonl
    # Machine running time and GPU-hours of a run, from its log:
    python3 -m experiments.controller summary results/f1/threshold_1.jsonl

Every --period seconds the controller reads each serving replica's vLLM
/metrics, builds the FleetView the simulator builds, and asks the same rule
the simulator asks (`Threshold`, `Predictive` or `Static`, imported from
sim/fleet.py) how many replicas the fleet should have. It then starts or
removes machines, choosing which as the simulator does.

How the FleetView is measured:

    active              replicas in llm-d's endpoints file
    starting, draining  machines being started, and being emptied
    waiting_per_active  mean vllm:num_requests_waiting over the active replicas
    busy_fraction       the share of the tick spent on prompt tokens, as the
                        simulator's step engine counts it: new prompt tokens
                        (prefix_cache_queries - prefix_cache_hits) times the
                        seconds per prompt token (--prefill-s-per-token,
                        default the step engine's fitted value), over the
                        tick, at most 1; the mean over active replicas
    arrival_rate        requests that reached the replicas during the tick,
                        per second: those finished (request_success_total,
                        every reason) plus the change in waiting + running
    rate_history        the arrival rate of every earlier tick
    global_waiting      0: Envoy holds no queue in front of the replicas

Starting a machine: EC2 start (tried again while AWS has no capacity), wait
for SSH, run start_vllm.sh in the machine's home over SSH, wait for /health,
then add the replica to llm-d's endpoints file by writing a temporary file and
renaming it over the old one; the EPP reloads it. experiments/boot_timer.py
does all of this and also times a first token. Removing a replica: take it out
of the endpoints file, wait until it holds no request (waiting + running = 0
twice in a row) and has been sent none for --drain-quiet seconds (or until
--drain-timeout), then stop the machine. If the file cannot be written, or if
requests still reach the replica when --drain-timeout is over, the machine is
not stopped: the replica stays in service and the rule decides again. While
its /metrics cannot be read the wait goes on, to --drain-timeout; the machine
is then stopped, with `empty` unknown (null) in the log. From the decision
until then the replica counts as draining, although the router may still use
it. A machine removed while it is still starting is stopped at once. A
machine counts as stopped only once EC2 has accepted a stop request for it
and, for 20 s after a start, has also reported it stopping.

Safety: only instances in --allow are ever started or stopped, and never more
than --max-instances at once. Each started machine powers itself off after
--poweroff-min minutes. Every machine this controller started is stopped when
it exits: at the end, on Ctrl-C, SIGTERM or SIGHUP, or after an error. A
machine AWS then refuses to stop (an expired sign-in) is told over SSH to
power itself off. It refuses to begin if a machine it manages is already
running.

The log (--log) has one JSON object per line, each with the wall-clock time
`t` and `rel`, seconds since the controller started. Events: config,
ec2_state (every state change seen), ec2_call (stop requests; starts are in
boot), tick (the view, the rule's answer and the action), boot (each
milestone of a start), boot_done, added, endpoints (each rewrite), drain,
drained (with `arrived`, the requests that reached the replica after it left
the endpoints file), kept (a removal given up, and `why`: that file could not
be written, or requests were still being sent to the replica), stop, removed,
error (what failed; also a start, drain or stop that ended with an error
nobody expected), shutdown, stop_all, power_off, end, summary.
`summary` turns the ec2_state events into running time per machine, which is
what EC2 bills.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import dataclasses
import functools
import http.client
import json
import math
import os
import shlex
import signal
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TextIO

from experiments.boot_timer import MODEL, Note, time_boot, wait_state
from experiments.cloud import (REGION, VLLM_PORT, AuthError, AwsCli, CloudError, DirectTunnel,
                               Guard, Host, Instance, Ssh, SshHost, Tunnel)
from sim.fleet import (ACTIVE, DRAINING, STARTING, STOPPED, Autoscaler, FleetConfig, FleetView,
                       Predictive, Static, Threshold)
from sim.stepengine import StepModel

STOPPING = "stopping"

WAITING = "vllm:num_requests_waiting"
RUNNING = "vllm:num_requests_running"
FINISHED = "vllm:request_success_total"
QUERIED = "vllm:prefix_cache_queries_total"
HITS = "vllm:prefix_cache_hits_total"


# ---------------------------------------------------------------- metrics

def parse_metrics(text: str) -> dict[str, float]:
    """Prometheus text format: each metric name's samples, summed over their labels."""
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        brace = line.find("{")
        if brace >= 0:
            name, rest = line[:brace], line[line.rfind("}") + 1:]
        else:
            name, _, rest = line.partition(" ")
        fields = rest.split()
        if not fields:
            continue
        try:
            value = float(fields[0])
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + value
    return out


@dataclass(frozen=True)
class Sample:
    """One read of a replica's /metrics."""

    at: float  # monotonic seconds
    waiting: float
    running: float
    finished: float
    queried: float  # prompt tokens looked up in the prefix cache
    hits: float  # of those, tokens found there

    @classmethod
    def of(cls, at: float, m: dict[str, float]) -> Sample:
        return cls(at, m.get(WAITING, 0.0), m.get(RUNNING, 0.0), m.get(FINISHED, 0.0),
                   m.get(QUERIED, 0.0), m.get(HITS, 0.0))


@dataclass(frozen=True)
class TickStats:
    arrivals: float  # requests that reached the replica between the two samples
    busy: float  # share of that time spent on new prompt tokens, at most 1


def tick_stats(prev: Sample | None, cur: Sample, s_per_token: float) -> TickStats | None:
    """What happened on a replica between two samples (None if it cannot be told)."""
    if prev is None or cur.at <= prev.at:
        return None
    if cur.finished < prev.finished or cur.queried < prev.queried:
        return None  # the counters went back: the server restarted
    arrivals = ((cur.finished - prev.finished)
                + (cur.waiting + cur.running) - (prev.waiting + prev.running))
    new_tokens = (cur.queried - prev.queried) - (cur.hits - prev.hits)
    busy = max(0.0, new_tokens) * s_per_token / (cur.at - prev.at)
    return TickStats(max(0.0, arrivals), min(1.0, busy))


async def scrape(base: str, timeout_s: float = 5.0) -> Sample | None:
    def get() -> str:
        with urllib.request.urlopen(f"{base}/metrics", timeout=timeout_s) as r:
            return str(r.read().decode(errors="replace"))

    try:
        text = await asyncio.to_thread(get)
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
        return None  # HTTPException: an answer cut short (IncompleteRead), which is no OSError
    return Sample.of(time.monotonic(), parse_metrics(text))


# ---------------------------------------------------------------- llm-d's endpoints file

@dataclass(frozen=True)
class Endpoint:
    name: str
    address: str
    port: int


def render_endpoints(eps: Sequence[Endpoint], model: str) -> str:
    """The file llm-d's EPP reads, in the format of experiments/llmd/endpoints.yaml."""
    lines = ["# Written by experiments/controller.py, replaced by an atomic rename.",
             "endpoints:" if eps else "endpoints: []"]
    for e in eps:
        lines += [f"  - name: {e.name}", f"    address: {e.address}", f'    port: "{e.port}"',
                  "    labels:", f"      model: {model}"]
    return "\n".join(lines) + "\n"


def parse_endpoints(text: str) -> list[Endpoint]:
    """The endpoints in a file written by render_endpoints (or by hand, the same way)."""
    out: list[Endpoint] = []
    cur: dict[str, str] = {}

    def flush() -> None:
        if {"name", "address", "port"} <= cur.keys():
            out.append(Endpoint(cur["name"], cur["address"], int(cur["port"])))

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.startswith("- "):
            flush()
            cur = {}
            line = line[2:].strip()
        key, sep, value = line.partition(":")
        if sep and key in ("name", "address", "port"):
            cur[key] = value.strip().strip("\"'")
    flush()
    return out


class EndpointsFile(Protocol):
    async def write(self, text: str) -> None: ...


@dataclass
class LocalEndpoints:
    """The endpoints file on this computer."""

    path: Path

    async def write(self, text: str) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)


@dataclass
class RemoteEndpoints:
    """The endpoints file on the router machine, written over SSH."""

    ssh: Ssh
    host: str
    path: str = "/etc/epp/endpoints.yaml"

    async def write(self, text: str) -> None:
        dst, tmp = shlex.quote(self.path), shlex.quote(self.path + ".tmp")
        rc, out = await self.ssh.run(self.host, f"sudo tee {tmp} > /dev/null && "
                                                f"sudo mv -f {tmp} {dst}",
                                     stdin=text.encode(), timeout_s=60.0)
        if rc != 0:
            raise CloudError(f"writing {self.path} on {self.host}: exit {rc}: "
                             f"{out.strip()[:200]}")


# ---------------------------------------------------------------- the log

class EventLog:
    """JSON lines, also kept in memory."""

    def __init__(self, path: Path | None, echo: TextIO | None = None) -> None:
        self.t0 = time.monotonic()
        self.records: list[dict[str, Any]] = []
        self.echo = echo
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a") if path is not None else None

    def __call__(self, event: str, **fields: object) -> None:
        rec: dict[str, Any] = {"t": round(time.time(), 3),
                               "rel": round(time.monotonic() - self.t0, 3), "event": event,
                               **fields}
        self.records.append(rec)
        line = json.dumps(rec, default=str)
        if self._f is not None:
            self._f.write(line + "\n")
            self._f.flush()
        if self.echo is not None and event != "tick":
            short = {k: v for k, v in fields.items() if k not in ("vllm_reported",)}
            print(f"{rec['rel']:9.1f}  {event:12} {json.dumps(short, default=str)[:240]}",
                  file=self.echo, flush=True)

    def close(self) -> None:
        if self._f is not None:
            self._f.close()


def read_log(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def running_seconds(records: Iterable[dict[str, Any]],
                    window: tuple[float, float] | None = None) -> dict[str, float]:
    """Seconds each machine spent in EC2's "running" state, from the ec2_state events
    (clipped to `window`, wall-clock (start, end), if given). A machine still running
    at the last record counts until then."""
    since: dict[str, float] = {}
    total: dict[str, float] = {}
    last = 0.0

    def add(i: str, a: float, b: float) -> None:
        if window is not None:
            a, b = max(a, window[0]), min(b, window[1])
        total[i] = total.get(i, 0.0) + max(0.0, b - a)

    for r in records:
        last = max(last, float(r["t"]))
        if r.get("event") != "ec2_state":
            continue
        i, to = str(r["instance"]), str(r["to"])
        total.setdefault(i, 0.0)
        if to == "running":
            since.setdefault(i, float(r["t"]))
        elif i in since:
            add(i, since.pop(i), float(r["t"]))
    for i, a in since.items():
        add(i, a, last)
    return total


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, object]:
    """Running time of every managed machine, and the fleet's GPU-hours over the
    controlled window (fixed replicas count for the whole window)."""
    cfg = next((r for r in records if r.get("event") == "config"), {})
    start = next((float(r["t"]) for r in records if r.get("event") == "control_start"), None)
    end = next((float(r["t"]) for r in records if r.get("event") == "end"),
               float(records[-1]["t"]) if records else None)
    n_fixed = len(cfg.get("fixed", []))
    pool = running_seconds(records)
    window = (running_seconds(records, (start, end)) if start is not None and end is not None
              else {})
    control_s = end - start if start is not None and end is not None else 0.0
    fixed_s = control_s * n_fixed
    return {
        "pool_running_s": {i: round(s, 1) for i, s in pool.items()},
        "pool_running_in_window_s": {i: round(s, 1) for i, s in window.items()},
        "fixed_replicas": n_fixed,
        "control_s": round(control_s, 1),
        "gpu_hours_window": round((fixed_s + sum(window.values())) / 3600, 4),
        "gpu_hours_pool_total": round(sum(pool.values()) / 3600, 4),
    }


# ---------------------------------------------------------------- the controller

class ControllerError(RuntimeError):
    pass


@dataclass(eq=False)
class Replica:
    name: str
    instance_id: str | None = None  # None: a fixed replica, never started or stopped here
    phase: str = STOPPED  # stopped, starting, active, draining, stopping
    address: tuple[str, int] | None = None  # what llm-d's endpoints file lists
    tunnel: Tunnel | None = None
    ec2: str = "unknown"  # the last EC2 state seen
    where: Instance | None = None  # as EC2 last reported it running: its addresses
    last: Sample | None = None
    decided_at: float = 0.0  # seconds since the controller started
    ready_at: float = 0.0
    boots: int = 0
    boot_task: asyncio.Task[None] | None = None
    task: asyncio.Task[None] | None = None  # draining or stopping
    reopen: Callable[[], Awaitable[Tunnel]] | None = None  # a new tunnel, if this one dies
    failures: int = 0  # /metrics reads failed in a row

    def load(self) -> float:
        return self.last.waiting + self.last.running if self.last is not None else 0.0


@dataclass
class Settings:
    period_s: float = 15.0
    model: str = MODEL
    prefill_s_per_token: float = StepModel().prefill_s_per_token
    initial: int = 0  # replicas to have before the rule starts deciding
    duration_s: float | None = None  # stop after this long (after the initial fleet is up)
    drain_grace_s: float = 5.0  # time for the EPP to reload the file before checking
    drain_poll_s: float = 1.0
    drain_quiet_s: float = 10.0  # a drained replica has been sent no request for this long
    drain_timeout_s: float = 600.0
    router_wait_s: float = 120.0  # how long a removal tries to write the endpoints file
    stop_retry_s: float = 2.0  # between tries of one stop request
    stop_again_s: float = 5.0  # before a stop is sent again to a machine not stopping
    start_grace_s: float = 20.0  # after a start, EC2's reads can still say "stopped" this long
    ec2_poll_s: float = 15.0  # how often serving machines' EC2 state is checked
    boot_poll_s: float = 1.0  # ... and machines being started or stopped
    boot_timeout_s: float = 1800.0
    start_retry_s: float = 30.0
    start_tries: int = 40
    scrape_timeout_s: float = 5.0
    exit_wait_s: float = 300.0  # how long to watch machines stop on exit
    ready_file: Path | None = None  # touched once the initial fleet serves
    boot_dir: Path | None = None  # each start's timing files (boot_timer's format)


def _finite(x: float) -> float | None:
    return round(x, 4) if math.isfinite(x) else None


class Controller:
    def __init__(self, cloud: Guard, host: Host, scaler: Autoscaler, cfg: FleetConfig,
                 fixed: Sequence[Replica], pool: Sequence[Replica],
                 endpoints: EndpointsFile, log: EventLog, settings: Settings) -> None:
        for r in fixed:
            if r.address is None or r.instance_id is not None:
                raise ValueError(f"fixed replica {r.name} needs an address and no instance")
            r.phase = ACTIVE
        for r in pool:
            if r.instance_id is None or r.instance_id not in cloud.allow:
                raise ValueError(f"{r.name}: instance {r.instance_id} is not in the allow-list")
        self.cloud, self.host, self.scaler, self.cfg = cloud, host, scaler, cfg
        self.fixed, self.pool = list(fixed), list(pool)
        self.replicas = [*self.fixed, *self.pool]
        self._by_id = {r.instance_id: r for r in self.pool if r.instance_id is not None}
        self.endpoints, self.log, self.settings = endpoints, log, settings
        self.rates: list[float] = []
        self.ever_started: set[str] = set()
        self.fatal: str | None = None
        self._stop = asyncio.Event()
        self._hurry = False
        self._closing = False  # _shutdown has begun: nothing is started or stopped by a task
        self._ep_lock = asyncio.Lock()
        self._ep_text: str | None = None
        self._last_tick: float | None = None
        self._watcher: asyncio.Task[None] | None = None
        self._reopening: set[asyncio.Task[None]] = set()

    def now(self) -> float:
        return time.monotonic() - self.log.t0

    def request_stop(self) -> None:
        """Ctrl-C and friends: the first stops the controller (and its machines); a
        second one also skips watching the machines until they are stopped."""
        if self._stop.is_set():
            self._hurry = True
        self.log("signal", again=self._hurry)
        self._stop.set()

    def _fail(self, why: str) -> None:
        if self.fatal is None:
            self.fatal = why
            self.log("fatal", message=why)
        self._stop.set()

    # ---- run

    async def run(self) -> int:
        """Control until --duration, a signal or a fatal error; then stop everything.
        0: fine; 2: could not begin; 3: the initial fleet did not start; 4: fatal
        error; 5: a machine may still be running."""
        code = 0
        try:
            code = await self._control()
        except ControllerError as e:
            self.log("error", message=str(e))
            code = 2
        except AuthError as e:
            self._fail(f"AWS sign-in: {e}")
            code = 4
        finally:
            left = await self._shutdown()
        return 5 if left else code

    async def _control(self) -> int:
        await self._check_pool()
        await self._check_fixed()
        await self._write_endpoints()
        self._watcher = asyncio.create_task(self._watch())
        if not await self._initial_fleet():
            return 4 if self.fatal else 3
        if self.settings.ready_file is not None:
            self.settings.ready_file.parent.mkdir(parents=True, exist_ok=True)
            self.settings.ready_file.touch()
        active = [r for r in self.replicas if r.phase == ACTIVE]
        self.log("control_start", replicas=[r.name for r in active])
        # Fresh counters, so that the first tick measures one period, not the start-up.
        for r, s in zip(active, await asyncio.gather(*(self._scrape(r) for r in active))):
            r.last = s
        self._last_tick = self.now()
        loop = asyncio.get_running_loop()
        period = self.settings.period_s
        end = None if self.settings.duration_s is None else loop.time() + self.settings.duration_s
        next_tick = loop.time() + period
        while not self._stop.is_set():
            wait = next_tick - loop.time()
            if end is not None:
                wait = min(wait, end - loop.time())
            try:
                await asyncio.wait_for(self._stop.wait(), max(0.0, wait))
            except TimeoutError:
                pass
            if self._stop.is_set() or (end is not None and loop.time() >= end):
                break
            next_tick += period
            await self._tick()
            # A tick held up for longer than a period (llm-d's file could not be written,
            # say): the ticks missed meanwhile are dropped. Run back to back, each would
            # measure a few milliseconds and put a rate of 0 into the rule's history.
            late = loop.time() - next_tick
            if late >= 0:
                next_tick += (math.floor(late / period) + 1) * period
        return 4 if self.fatal else 0

    async def _check_pool(self) -> None:
        for r in self.pool:
            assert r.instance_id is not None
            try:
                inst = await asyncio.to_thread(self.cloud.state, r.instance_id)
                self._observe(inst)
                if inst.state == STOPPING:
                    inst = await wait_state(self.cloud, r.instance_id, "stopped",
                                            timeout_s=600.0, poll_s=self.settings.boot_poll_s,
                                            observe=self._observe, ok_on_the_way=(STOPPING,))
            except AuthError:
                raise
            except CloudError as e:
                raise ControllerError(str(e)) from e
            if inst.state != "stopped":
                raise ControllerError(f"{r.instance_id} ({r.name}) is {inst.state}; "
                                      "stop it before starting the controller")

    async def _check_fixed(self) -> None:
        for r in self.fixed:
            r.last = await self._scrape(r)
            if r.last is None:
                base = r.tunnel.base if r.tunnel is not None else "(no tunnel)"
                raise ControllerError(f"fixed replica {r.name} does not answer /metrics "
                                      f"at {base}")

    async def _initial_fleet(self) -> bool:
        want = self.settings.initial - sum(r.phase == ACTIVE for r in self.replicas)
        if want <= 0:
            return True
        self.log("initial", replicas=self.settings.initial)
        for _ in range(want):
            r = self._free()
            if r is None:
                raise ControllerError(f"not enough machines for --initial {self.settings.initial}")
            self._start(r, time.time())
        while any(r.phase == STARTING for r in self.pool):
            if self._stop.is_set():
                return False
            try:
                await asyncio.wait_for(self._stop.wait(), 0.2)
            except TimeoutError:
                pass
        if sum(r.phase == ACTIVE for r in self.replicas) < self.settings.initial:
            self.log("error", message="the initial fleet did not start")
            return False
        return True

    # ---- each tick

    async def _tick(self) -> None:
        await self._write_endpoints()  # no-op unless an earlier write failed
        # The clock is read after that write, which can wait a long time for the router
        # (behind a removal that is trying to write the same file, too). The requests
        # counted below arrived until now: divided by the time to an earlier `now`, they
        # would look like a burst, and the rule would start machines for it.
        now = self.now()
        active = [r for r in self.replicas if r.phase == ACTIVE]
        # The whole fleet as it is now, before the reads below. A replica that starts
        # serving while they run was not active here; counted after them it would not be
        # starting either, and the rule would see one replica too few and start another.
        starting = sum(r.phase == STARTING for r in self.pool)
        emptying = [r for r in self.pool if r.phase == DRAINING]
        samples = await asyncio.gather(*(self._scrape(r) for r in active))
        # The same for a replica whose removal was given up while they ran (`kept`): it
        # serves again, was not read, and counts as one about to serve.
        back = sum(r.phase == ACTIVE for r in emptying)
        starting, draining = starting + back, len(emptying) - back
        waiting: list[float] = []
        busy: list[float] = []
        arrivals = 0.0
        have_rate = False
        rows: list[dict[str, object]] = []
        for r, s in zip(active, samples):
            if s is None:
                rows.append({"name": r.name, "error": "no metrics"})
                r.failures += 1
                if r.failures >= 3 and r.reopen is not None and not self._reopening:
                    t = asyncio.create_task(self._reopen(r))
                    self._reopening.add(t)
                    t.add_done_callback(self._reopening.discard)
                continue
            r.failures = 0
            st = tick_stats(r.last, s, self.settings.prefill_s_per_token)
            r.last = s
            waiting.append(s.waiting)
            row: dict[str, object] = {"name": r.name, "waiting": s.waiting,
                                      "running": s.running}
            if st is not None:
                busy.append(st.busy)
                arrivals += st.arrivals
                have_rate = True
                row.update(arrivals=round(st.arrivals, 2), busy=round(st.busy, 4))
            rows.append(row)
        elapsed = now - self._last_tick if self._last_tick is not None else self.settings.period_s
        self._last_tick = now
        if active and not waiting:
            self.log("tick", now=round(now, 3), replicas=rows, action="none: no metrics")
            return
        rate = arrivals / elapsed if elapsed > 0 else 0.0
        view = FleetView(
            now=now,
            active=len(active),
            starting=starting,
            draining=draining,
            waiting_per_active=sum(waiting) / len(waiting) if waiting else math.inf,
            global_waiting=0,
            busy_fraction=sum(busy) / len(busy) if busy else 1.0,
            arrival_rate=rate,
            rate_history=list(self.rates),
        )
        if have_rate:
            self.rates.append(rate)
        desired = self.scaler.desired(view, self.cfg)
        target = max(self.cfg.min_replicas, min(self.cfg.max_replicas, desired))
        current = view.active + view.starting
        actions: list[str] = []
        for _ in range(target - current):
            free = self._free()
            if free is None:
                actions.append("no machine free")
                break
            self._start(free, time.time())
            actions.append(f"start {free.name}")
        for _ in range(current - target):
            victim = self._victim()
            if victim is None:
                actions.append("nothing to remove")
                break
            actions.append(f"remove {victim.name} ({victim.phase})")
            self._remove(victim)
        shown = {k: v for k, v in dataclasses.asdict(view).items() if k != "rate_history"}
        shown["waiting_per_active"] = _finite(view.waiting_per_active)
        shown["busy_fraction"] = round(view.busy_fraction, 4)
        shown["arrival_rate"] = round(view.arrival_rate, 3)
        shown["now"] = round(now, 3)
        self.log("tick", view=shown, replicas=rows, desired=desired, target=target,
                 action="; ".join(actions) or "none")

    def _free(self) -> Replica | None:
        if len(self.cloud.started) >= self.cloud.max_running:
            return None
        return next((r for r in self.pool if r.phase == STOPPED and r.ec2 == "stopped"), None)

    def _victim(self) -> Replica | None:
        """As the simulator chooses: a machine still starting (the newest), else the
        active managed replica with the least work (the newest on ties)."""
        starting = [r for r in self.pool if r.phase == STARTING]
        if starting:
            return max(starting, key=lambda r: r.decided_at)
        if sum(r.phase == ACTIVE for r in self.replicas) <= self.cfg.min_replicas:
            return None
        active = [r for r in self.pool if r.phase == ACTIVE]
        if not active:
            return None
        return min(active, key=lambda r: (r.load(), -r.ready_at))

    # ---- starting

    def _start(self, r: Replica, decided_epoch: float) -> None:
        assert r.instance_id is not None
        r.phase, r.decided_at, r.last = STARTING, self.now(), None
        r.boots += 1
        self.ever_started.add(r.instance_id)
        self.log("decision", action="start", replica=r.name, instance=r.instance_id)
        r.boot_task = self._spawn(r, "boot", self._boot(r, decided_epoch))

    def _spawn(self, r: Replica, what: str,
               work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        """Run a replica's start ("boot"), its "drain" or its "stop" as a task. One that
        ends with an error nobody expected must not pass in silence, with the replica left
        starting or draining for the rest of the run: see _ended."""
        t = asyncio.create_task(work)
        t.add_done_callback(functools.partial(self._ended, r, what))
        return t

    def _ended(self, r: Replica, what: str, t: asyncio.Task[None]) -> None:
        if t.cancelled() or t.exception() is None:
            return
        e = t.exception()
        why = f"{type(e).__name__}: {e}"[:300]
        self.log("error", what=what, replica=r.name, instance=r.instance_id, message=why)
        if self._closing:
            return  # _shutdown stops every machine
        if what == "stop" or (what == "drain" and r.phase == STOPPING):
            self._fail(f"stopping {r.name} failed: {why}")  # the shutdown stops it
        elif (what == "boot" and r.phase == STARTING) or (what == "drain" and r.phase == DRAINING):
            # As after a start that failed: the machine is stopped, not left in between.
            # Only the task the phase belongs to: a start that dies once its replica serves
            # or drains is logged above and no more, as the drain is still at work.
            r.phase = STOPPING
            r.task = self._spawn(r, "stop", self._stop_machine(
                r, f"start failed: {why}" if what == "boot" else "scale in (the drain failed)"))

    async def _boot(self, r: Replica, decided_epoch: float) -> None:
        assert r.instance_id is not None
        name = f"{r.name}_{r.boots}"

        async def added(inst: Instance, tunnel: Tunnel) -> None:
            if r.phase != STARTING:
                return
            r.address = self.host.endpoint(inst)
            r.tunnel, r.phase, r.ready_at, r.last = tunnel, ACTIVE, self.now(), None
            r.reopen, r.failures = functools.partial(self.host.open, inst), 0
            await self._write_endpoints()
            self.log("added", replica=r.name, instance=r.instance_id,
                     after_s=round(self.now() - r.decided_at, 3))

        def note(what: str, details: dict[str, object]) -> None:
            self.log("boot", replica=r.name, instance=r.instance_id, step=what,
                     after_s=round(self.now() - r.decided_at, 3), **details)
            if what == "running" and r.instance_id is not None:
                # its addresses, which the first "running" read may not have had yet
                public, private = details.get("public_ip"), details.get("private_ip")
                r.where = Instance(r.instance_id, "running",
                                   str(public) if public else None,
                                   str(private) if private else None)

        s = self.settings
        on_note: Note = note
        try:
            t, tunnel = await time_boot(
                self.cloud, self.host, r.instance_id, model=s.model, decided_epoch=decided_epoch,
                poll_s=s.boot_poll_s, start_retry_s=s.start_retry_s, start_tries=s.start_tries,
                vllm_timeout_s=s.boot_timeout_s, observe=self._observe, note=on_note,
                on_healthy=added, keep_open=True)
        except AuthError as e:
            self._fail(f"AWS sign-in: {e}")
            return
        if tunnel is not None and r.tunnel is not tunnel:
            await tunnel.close()  # removed while the first token was being timed
        v = t.vllm
        self.log("boot_done", replica=r.name, instance=r.instance_id, name=name,
                 milestones=t.milestones(), error=t.error,
                 vllm_reported=v.reported if v is not None else [])
        if s.boot_dir is not None:
            t.write(s.boot_dir, name)
        if t.error is not None and r.phase == STARTING:
            r.phase = STOPPING
            r.task = self._spawn(r, "stop", self._stop_machine(r, f"start failed: {t.error}"))

    # ---- removing

    def _remove(self, r: Replica) -> None:
        if r.phase == STARTING:
            r.phase = STOPPING
            r.task = self._spawn(r, "stop", self._stop_machine(r, "scale in while starting"))
        elif r.phase == ACTIVE:
            r.phase = DRAINING
            r.task = self._spawn(r, "drain", self._drain(r))
        self.log("decision", action="remove", replica=r.name, instance=r.instance_id,
                 load=r.load())

    async def _drain(self, r: Replica) -> None:
        loop = asyncio.get_running_loop()
        s = self.settings
        t0 = loop.time()
        # Out of the router first. A machine is never stopped while llm-d's file may still
        # list its replica: requests would go on being sent to it. If the file cannot be
        # written, the replica goes back into service and the rule decides again.
        while not await self._write_endpoints():
            if loop.time() - t0 >= s.router_wait_s:
                r.phase, r.last = ACTIVE, None
                self.log("kept", replica=r.name, instance=r.instance_id,
                         why="llm-d's endpoints file could not be written",
                         waited_s=round(loop.time() - t0, 2))
                return
            await asyncio.sleep(s.drain_poll_s)
        left = loop.time()
        base = await self._scrape(r)  # what it holds as it leaves the file
        self.log("drain", replica=r.name, load=r.load())
        await asyncio.sleep(s.drain_grace_s)
        # Empty is not enough: between two requests a replica the router still uses is
        # empty too. It must also have been sent nothing for drain_quiet_s. Requests that
        # reached it since it left the file: those it finished, plus the change in what it
        # holds. The highest count seen is kept, as its gauges and its counter are not
        # updated at the same instant.
        idle = failures = 0
        arrived, last_new = 0.0, left
        empty: bool | None = False
        while loop.time() - t0 < s.drain_timeout_s:
            now = await self._scrape(r)
            if now is None:
                # Not read, which says nothing about the replica: the reads go through this
                # controller's own tunnel, not the way the router's requests take. So the
                # wait goes on (a machine that is gone is seen by _watch, which ends it),
                # with a new tunnel after three failed reads, and again every 30 more.
                failures, idle = failures + 1, 0
                if failures % 30 == 3 and r.reopen is not None:
                    await self._reopen(r)
            else:
                failures = 0
                if base is None:
                    base = now
                came = ((now.finished - base.finished) + (now.waiting + now.running)
                        - (base.waiting + base.running))
                if came > arrived:
                    arrived, last_new = came, loop.time()
                idle = idle + 1 if now.waiting + now.running == 0 else 0
                if idle >= 2 and loop.time() - last_new >= s.drain_quiet_s:
                    empty = True
                    break
            await asyncio.sleep(s.drain_poll_s)
        if not empty and failures:
            empty = None  # it could not be read at the end: not known
        waited = round(loop.time() - t0, 2)
        self.log("drained", replica=r.name, empty=empty, waited_s=waited,
                 arrived=round(arrived) if base is not None else None,
                 last_arrival_s=round(last_new - left, 2) if arrived > 0 else None)
        if empty is not True and arrived > 0 and loop.time() - last_new < s.drain_quiet_s:
            # The time is up and requests still reach it: the router has not applied the
            # file. Stopped now, its machine would fail them. Back into service, as when
            # the file could not be written. Also when the last reads failed (empty is
            # None) less than drain_quiet_s after a request was seen to arrive.
            r.phase, r.last = ACTIVE, None
            await self._write_endpoints()
            self.log("kept", replica=r.name, instance=r.instance_id,
                     why="requests were still being sent to it", waited_s=waited)
            return
        await self._stop_machine(r, "scale in")

    async def _stop_machine(self, r: Replica, why: str) -> None:
        """Take the replica out of the router, stop its machine, watch it stop."""
        assert r.instance_id is not None
        r.phase = STOPPING
        if r.boot_task is not None and not r.boot_task.done():
            r.boot_task.cancel()
        await self._write_endpoints()
        if r.tunnel is not None:
            await r.tunnel.close()
            r.tunnel = None
        self.log("stop", replica=r.name, instance=r.instance_id, why=why)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 900.0
        while r.instance_id in self.cloud.starting and loop.time() < deadline:
            await asyncio.sleep(0.2)  # a stop sent before a start lands would be undone
        # "stopped" is final only once EC2 has accepted a stop. It refuses one while the
        # machine is pending, and just after an accepted start its reads can still say
        # "stopped" (boot_timer.py allows 20 s for that): a refused stop followed by such
        # a read would leave the machine to start and run outside the fleet. EC2 also
        # accepts a stop in those seconds, so until they are over (_settled) "stopped"
        # counts only after a read that said "stopping".
        accepted = await self._ec2_stop(r.instance_id)
        last_stop = loop.time()
        state, moved = "", False  # read it at least once after the stop
        while (not (accepted and state == "stopped" and (moved or self._settled(r.instance_id)))
               and loop.time() < deadline and self.fatal is None):
            await asyncio.sleep(self.settings.boot_poll_s)
            try:
                inst = await asyncio.to_thread(self.cloud.state, r.instance_id)
            except AuthError as e:
                self._fail(f"AWS sign-in: {e}")
                return
            except CloudError as e:
                self.log("error", what="describe", instance=r.instance_id, message=str(e)[:300])
                continue
            self._observe(inst)
            state = inst.state
            moved = moved or (accepted and state == STOPPING)
            # A start request still in flight when the stop was sent can start it again.
            again = state in ("pending", "running") or not accepted
            if again and loop.time() - last_stop > self.settings.stop_again_s:
                accepted = await self._ec2_stop(r.instance_id)
                last_stop = loop.time()
                state, moved = "", False  # only a read made after this stop counts
        r.address, r.last = None, None
        if accepted and state == "stopped":
            r.phase = STOPPED
            self.log("removed", replica=r.name, instance=r.instance_id, why=why)
        else:
            self.log("error", what="stop", instance=r.instance_id,
                     message=(f"still {state}" if accepted else
                              f"EC2 accepted no stop (last read: {state or 'none'})")
                     + "; left out of the fleet")

    def _settled(self, instance_id: str) -> bool:
        """False while a "stopped" read of the machine may be an old one: for
        start_grace_s after its last start request that EC2 may have accepted."""
        at = self.cloud.start_at.get(instance_id)
        return at is None or time.monotonic() - at >= self.settings.start_grace_s

    async def _ec2_stop(self, instance_id: str) -> bool:
        for attempt in range(3):
            try:
                await asyncio.to_thread(self.cloud.stop, instance_id)
                self.log("ec2_call", op="stop", instance=instance_id, ok=True)
                return True
            except AuthError as e:
                self.log("ec2_call", op="stop", instance=instance_id, ok=False, error=str(e))
                self._fail(f"AWS sign-in: {e}")
                return False
            except CloudError as e:
                self.log("ec2_call", op="stop", instance=instance_id, ok=False,
                         error=str(e)[:300])
                if attempt < 2:
                    await asyncio.sleep(self.settings.stop_retry_s)
        return False

    # ---- watching

    def _observe(self, inst: Instance) -> None:
        r = self._by_id.get(inst.id)
        if r is None:
            return
        if inst.state == "running":
            if inst.public_ip or r.where is None:
                r.where = inst
        elif inst.state in ("pending", "stopped"):
            r.where = None  # its public address changes at every start
        if inst.state == r.ec2:
            return
        self.log("ec2_state", instance=inst.id, replica=r.name, to=inst.state,
                 public_ip=inst.public_ip, private_ip=inst.private_ip, **{"from": r.ec2})
        r.ec2 = inst.state

    async def _watch(self) -> None:
        """Notice a serving machine that stopped by itself (e.g. its power-off timer)."""
        while True:
            await asyncio.sleep(self.settings.ec2_poll_s)
            for r in self.pool:
                if r.phase not in (ACTIVE, DRAINING) or r.instance_id is None:
                    continue
                try:
                    inst = await asyncio.to_thread(self.cloud.state, r.instance_id)
                except AuthError as e:
                    self._fail(f"AWS sign-in: {e}")
                    return
                except CloudError as e:
                    self.log("error", what="describe", instance=r.instance_id,
                             message=str(e)[:300])
                    continue
                self._observe(inst)
                if inst.state != "running" and r.phase in (ACTIVE, DRAINING):
                    self.log("replica_lost", replica=r.name, state=inst.state)
                    if r.task is not None and not r.task.done():
                        r.task.cancel()
                    r.phase = STOPPING
                    r.task = self._spawn(r, "stop", self._stop_machine(r, "lost"))

    async def _reopen(self, r: Replica) -> None:
        """A replica's /metrics has not answered three times: its SSH tunnel may have
        died (the laptop lost its network, say). Open a new one."""
        assert r.reopen is not None
        old, r.tunnel = r.tunnel, None
        if old is not None:
            await old.close()
        try:
            r.tunnel = await r.reopen()
            r.failures = 0
            self.log("tunnel", replica=r.name, reopened=True)
        except (CloudError, OSError) as e:
            self.log("tunnel", replica=r.name, reopened=False, message=str(e)[:300])

    async def _scrape(self, r: Replica) -> Sample | None:
        if r.tunnel is None:
            return None
        return await scrape(r.tunnel.base, self.settings.scrape_timeout_s)

    async def _write_endpoints(self) -> bool:
        """Make llm-d's endpoints file list the active replicas. False if it could not
        be written: it then still has what was last written, and every tick tries again."""
        async with self._ep_lock:
            eps = [Endpoint(r.name, *r.address) for r in self.replicas
                   if r.phase == ACTIVE and r.address is not None]
            text = render_endpoints(eps, self.settings.model)
            if text == self._ep_text:
                return True
            for attempt in range(3):
                try:
                    await self.endpoints.write(text)
                except (CloudError, OSError) as e:
                    self.log("error", what="endpoints", message=str(e)[:300])
                    if attempt < 2:
                        await asyncio.sleep(1.0)
                    continue
                self._ep_text = text
                self.log("endpoints", names=[e.name for e in eps])
                return True
            return False

    # ---- the end

    async def _shutdown(self) -> list[str]:
        """Stop every machine started here. Returns those that may still be running."""
        self._closing = True
        self.log("shutdown", fatal=self.fatal)
        tasks = [t for r in self.pool for t in (r.boot_task, r.task)
                 if t is not None and not t.done()]
        if self._watcher is not None:
            tasks.append(self._watcher)
        tasks += list(self._reopening)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for r in self.pool:
            if r.phase != STOPPED:
                r.phase = STOPPING
        # A start request still in flight would undo a stop sent before it lands, as in
        # _stop_machine: the stops wait for it (an AWS call ends within 90 s).
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 120.0
        while self.cloud.starting and loop.time() < deadline:
            await asyncio.sleep(0.2)
        # Machines first: a slow link to the router must not keep them running.
        failed = await asyncio.to_thread(self.cloud.stop_all)
        self.log("stop_all", failed=failed)
        await self._power_off(failed)
        try:
            await asyncio.wait_for(self._write_endpoints(), 90.0)
        except TimeoutError:
            self.log("error", what="endpoints", message="no answer while shutting down")
        for r in self.replicas:
            if r.tunnel is not None:
                await r.tunnel.close()
                r.tunnel = None
        left = await self._wait_stopped(failed)
        self.log("end")
        self.log("summary", **summarize(self.log.records))
        if left:
            self.log("STILL_RUNNING", instances=left)
            print(f"\n*** {', '.join(left)} may still be running: stop by hand ***\n",
                  file=sys.stderr, flush=True)
        return left

    async def _power_off(self, ids: Iterable[str]) -> None:
        """AWS did not stop these machines (an expired sign-in, most likely): tell each
        over SSH to power itself off, which stops it. Its own power-off timer
        (--poweroff-min) would otherwise be all that is left."""

        async def one(i: str) -> None:
            r = self._by_id.get(i)
            if r is None:
                return
            ok, why = False, "no address seen"
            if r.where is not None:
                try:
                    ok = await asyncio.wait_for(self.host.power_off(r.where), 150.0)
                    why = "" if ok else ("no success reported over SSH; the machine may "
                                         "still have taken the order")
                except (CloudError, OSError, TimeoutError) as e:
                    why = str(e)[:300] or "no answer"
            self.log("power_off", replica=r.name, instance=i, ok=ok,
                     **({} if ok else {"message": why}))

        await asyncio.gather(*(one(i) for i in sorted(ids)))

    async def _wait_stopped(self, refused: Iterable[str] = ()) -> list[str]:
        """Watch every machine started here until EC2 reports it stopped. `refused`: those
        whose stop EC2 has not accepted. For them a "stopped" read proves nothing yet
        (see _stop_machine), so a stop is sent until one is accepted. Nor does it for a
        machine started a moment ago, until a read has said "stopping" or the start's
        grace is over: its start may have landed after the read, or after the stop."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.settings.exit_wait_s
        last: dict[str, str] = {}
        pending = set(self.ever_started)
        unproven = set(refused) & pending
        moved: set[str] = set()  # read "stopping" here, after an accepted stop
        while pending:
            for i in sorted(pending):
                try:
                    inst = await asyncio.to_thread(self.cloud.state, i)
                except AuthError as e:
                    self.log("error", what="describe", instance=i, message=str(e)[:300])
                    return sorted(pending)  # cannot tell, so they may be running
                except CloudError as e:
                    self.log("error", what="describe", instance=i, message=str(e)[:300])
                    continue
                self._observe(inst)
                last[i] = inst.state
                if inst.state == STOPPING and i not in unproven:
                    moved.add(i)
                if inst.state == "stopped" and i not in unproven:
                    if i in moved or self._settled(i):
                        pending.discard(i)
                elif inst.state in ("pending", "running") or i in unproven:
                    moved.discard(i)
                    if await self._ec2_stop(i):
                        unproven.discard(i)
            if not pending or self._hurry or loop.time() >= deadline:
                break
            await asyncio.sleep(self.settings.boot_poll_s)
        return sorted(i for i in pending if i in unproven or i not in moved
                      or last.get(i, "running") in ("pending", "running"))


# ---------------------------------------------------------------- command line

def build_scaler(a: argparse.Namespace) -> Autoscaler:
    if a.rule == "static":
        return Static(a.static)
    if a.rule == "threshold":
        return Threshold(queue_hi=a.queue_hi, util_lo=a.util_lo,
                         cooldown_out_s=a.cooldown_out, stable_in_s=a.stable_in, step=a.step)
    if a.per_replica_rps is None:
        raise SystemExit("--rule predictive needs --per-replica-rps")
    return Predictive(per_replica_rps=a.per_replica_rps, headroom=a.headroom,
                      window_ticks=a.window_ticks, scale_in_delay_s=a.scale_in_delay)


def _pairs(specs: Sequence[str], what: str) -> list[tuple[str, str]]:
    out = []
    for s in specs:
        k, sep, v = s.partition("=")
        if not sep or not k or not v:
            raise SystemExit(f"{what} must look like KEY=VALUE, not {s!r}")
        out.append((k, v))
    return out


DRY = {"period": 0.5, "queue_hi": 4.0, "util_lo": 0.3, "cooldown_out": 2.0, "stable_in": 2.0,
       "scale_in_delay": 2.0, "startup_s": 3.0, "drain_grace": 0.5, "drain_quiet": 0.5,
       "max_instances": 1}
REAL = {"period": 15.0, "queue_hi": 5.0, "util_lo": 0.3, "cooldown_out": 60.0,
        "stable_in": 300.0, "scale_in_delay": 300.0, "startup_s": FleetConfig().startup_s,
        "drain_grace": 5.0, "drain_quiet": 10.0, "max_instances": 1}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("the rule (sim/fleet.py); defaults as in the simulator")
    g.add_argument("--rule", choices=["threshold", "predictive", "static"], default="threshold")
    g.add_argument("--queue-hi", type=float)
    g.add_argument("--util-lo", type=float)
    g.add_argument("--cooldown-out", type=float, help="seconds")
    g.add_argument("--stable-in", type=float, help="seconds")
    g.add_argument("--step", type=int, default=1)
    g.add_argument("--per-replica-rps", type=float)
    g.add_argument("--headroom", type=float, default=1.2)
    g.add_argument("--window-ticks", type=int, default=8)
    g.add_argument("--scale-in-delay", type=float, help="seconds")
    g.add_argument("--static", type=int, default=1, help="fleet size for --rule static")
    g.add_argument("--startup-s", type=float,
                   help="cold-start time the predictive rule looks ahead by")
    g.add_argument("--period", type=float, help="seconds between decisions")
    g.add_argument("--prefill-s-per-token", type=float,
                   help="GPU seconds per new prompt token, for busy_fraction")
    f = p.add_argument_group("the fleet")
    f.add_argument("--fixed", action="append", default=[], metavar="NAME=ADDR@SSH_HOST",
                   help="an always-on replica: its private address, and the host to reach "
                        "it by SSH (repeatable)")
    f.add_argument("--instance", action="append", default=[], metavar="ID=NAME",
                   help="a machine the controller may start and stop (repeatable)")
    f.add_argument("--allow", default="", help="comma-separated instance ids that may be "
                                               "started or stopped; must hold every --instance")
    f.add_argument("--max-instances", type=int, help="never more machines started at once")
    f.add_argument("--min-replicas", type=int, help="default: the fixed replicas, at least 1")
    f.add_argument("--initial", type=int, help="replicas to start before deciding "
                                               "(default: --min-replicas)")
    f.add_argument("--router-host", help="SSH host of the router machine, whose "
                                         "--endpoints-path is rewritten")
    f.add_argument("--endpoints-path", default="/etc/epp/endpoints.yaml")
    f.add_argument("--endpoints-file", type=Path,
                   help="write a local endpoints file instead (controller on the router)")
    m = p.add_argument_group("the machines")
    m.add_argument("--model", default=MODEL)
    m.add_argument("--launcher", default="./start_vllm.sh")
    m.add_argument("--poweroff-min", type=int, default=330,
                   help="each started machine powers itself off after this many minutes")
    m.add_argument("--key", type=Path, default=Path("~/.ssh/cs2430-sim").expanduser())
    m.add_argument("--user", default="ubuntu")
    m.add_argument("--known-hosts", type=Path,
                   default=Path(os.environ["KNOWN_HOSTS"]) if os.environ.get("KNOWN_HOSTS")
                   else None)
    m.add_argument("--private", action="store_true",
                   help="run inside the VPC: SSH and HTTP to private addresses, no tunnels")
    m.add_argument("--region", default=REGION)
    r = p.add_argument_group("the run")
    r.add_argument("--log", type=Path, help="JSON-lines log (required unless --dry-run)")
    r.add_argument("--boot-dir", type=Path, help="write each start's timing files here")
    r.add_argument("--duration", type=float, help="seconds to control, then stop everything")
    r.add_argument("--ready-file", type=Path, help="touched once the initial fleet serves")
    r.add_argument("--drain-grace", type=float, help="seconds")
    r.add_argument("--drain-quiet", type=float,
                   help="seconds without a new request before a removed replica's "
                        "machine is stopped")
    r.add_argument("--drain-timeout", type=float, default=600.0)
    r.add_argument("--start-retry", type=float, default=30.0,
                   help="seconds between start requests while AWS has no capacity")
    r.add_argument("--quiet", action="store_true", help="do not echo events to stderr")
    d = p.add_argument_group("dry run: fake machines and mock replicas, no AWS call")
    d.add_argument("--dry-run", action="store_true")
    d.add_argument("--dry-pool", type=int, default=1, help="fake machines to manage")
    d.add_argument("--dry-load", default="3:2,8:20,12:1",
                   help="load phases, SECONDS:REQUESTS_PER_S,...")
    return p


def _fill_defaults(a: argparse.Namespace) -> None:
    defaults = DRY if a.dry_run else REAL
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)


def _settings(a: argparse.Namespace, n_fixed: int) -> tuple[Settings, FleetConfig]:
    min_r = max(1, n_fixed, a.min_replicas or 0)
    pool = len(a.instance) if not a.dry_run else a.dry_pool
    max_r = n_fixed + min(a.max_instances, pool)
    initial = a.initial if a.initial is not None else min_r
    if not min_r <= initial <= max_r:
        raise SystemExit(f"need --min-replicas ({min_r}) <= --initial ({initial}) <= "
                         f"fixed + min(--max-instances, machines) ({max_r})")
    s = Settings(period_s=a.period, model=a.model, initial=initial, duration_s=a.duration,
                 drain_grace_s=a.drain_grace, drain_quiet_s=a.drain_quiet,
                 drain_timeout_s=a.drain_timeout,
                 start_retry_s=a.start_retry, ready_file=a.ready_file, boot_dir=a.boot_dir)
    if a.prefill_s_per_token is not None:
        s.prefill_s_per_token = a.prefill_s_per_token
    cfg = FleetConfig(initial_replicas=initial, min_replicas=min_r, max_replicas=max_r,
                      startup_s=a.startup_s, tick_s=a.period)
    return s, cfg


def _config_record(a: argparse.Namespace, cfg: FleetConfig, scaler: Autoscaler,
                   fixed: Sequence[Replica], pool: Sequence[Replica]) -> dict[str, object]:
    rule: dict[str, object] = {"name": scaler.name}
    if dataclasses.is_dataclass(scaler):
        rule.update({k: v for k, v in dataclasses.asdict(scaler).items()
                     if not k.startswith("_")})
    return {"argv": sys.argv[1:], "rule": rule,
            "fleet": {"min_replicas": cfg.min_replicas, "max_replicas": cfg.max_replicas,
                      "initial": cfg.initial_replicas, "tick_s": cfg.tick_s,
                      "startup_s": cfg.startup_s},
            "fixed": [r.name for r in fixed],
            "pool": {r.instance_id: r.name for r in pool}}


async def _main_real(a: argparse.Namespace) -> int:
    allow = {i for i in a.allow.split(",") if i}
    pool = [Replica(name, iid) for iid, name in _pairs(a.instance, "--instance")]
    missing = [r.instance_id for r in pool if r.instance_id not in allow]
    if missing:
        raise SystemExit(f"--instance {', '.join(map(str, missing))} not in --allow")
    if not a.log:
        raise SystemExit("--log is required")
    if a.endpoints_file is None and not a.router_host:
        raise SystemExit("give --router-host (or --endpoints-file)")
    fixed_specs = [(name, *spec.partition("@")[::2]) for name, spec in _pairs(a.fixed, "--fixed")]
    scaler = build_scaler(a)
    settings, cfg = _settings(a, len(fixed_specs))
    ssh = Ssh(a.key, a.user, a.known_hosts)
    host = SshHost(ssh, launcher=a.launcher, poweroff_min=a.poweroff_min, private=a.private)
    cloud = Guard(AwsCli(a.region), allow, a.max_instances)
    atexit.register(cloud.stop_all)  # last resort if the loop dies without its clean-up
    endpoints: EndpointsFile = (LocalEndpoints(a.endpoints_file) if a.endpoints_file
                                else RemoteEndpoints(ssh, a.router_host, a.endpoints_path))
    fixed: list[Replica] = []
    try:
        for name, addr, via in fixed_specs:
            r = Replica(name, address=(addr, VLLM_PORT))
            if a.private or not via:
                r.tunnel = DirectTunnel(f"http://{addr}:{VLLM_PORT}")
            else:
                r.reopen = functools.partial(ssh.tunnel, via, VLLM_PORT)
                r.tunnel = await r.reopen()
            fixed.append(r)
    except BaseException:
        for r in fixed:
            if r.tunnel is not None:
                await r.tunnel.close()
        raise
    log = EventLog(a.log, None if a.quiet else sys.stderr)
    log("config", **_config_record(a, cfg, scaler, fixed, pool))
    ctl = Controller(cloud, host, scaler, cfg, fixed, pool, endpoints, log, settings)
    _handle_signals(ctl)
    try:
        return await ctl.run()
    finally:
        log.close()


def _handle_signals(ctl: Controller) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, ctl.request_stop)


async def _main_dry(a: argparse.Namespace) -> int:
    from experiments.fake_cloud import MOCK_MODEL, FakeCloud, FakeHost, drive_load
    from router.mock_backend import MockConfig

    phases = []
    for part in a.dry_load.split(","):
        secs, _, rate = part.partition(":")
        phases.append((float(secs), float(rate)))
    if a.log:  # the fake machines' files go next to the log
        tmp = a.log.parent / f"{a.log.stem}_dry"
        tmp.mkdir(parents=True, exist_ok=True)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="controller-dry-"))
    log_path = a.log or tmp / "controller.jsonl"
    pool_ids = [f"i-fake-{k}" for k in range(1, a.dry_pool + 1)]
    fake = FakeCloud(["i-fake-0", *pool_ids], tmp, pending_s=0.5, stopping_s=0.5)
    host = FakeHost(fake, ssh_s=0.3, delay_s=0.5)
    log = EventLog(log_path, None if a.quiet else sys.stderr)
    try:
        fake.boot_now("i-fake-0")
        host.spawn("i-fake-0")
        addr = host.endpoint(Instance("i-fake-0", "running"))
        base = f"http://{addr[0]}:{addr[1]}"
        from experiments.boot_timer import healthy
        for _ in range(200):
            if await asyncio.to_thread(healthy, base):
                break
            await asyncio.sleep(0.1)
        fixed = [Replica("vllm-0", address=addr, tunnel=DirectTunnel(base))]
        pool = [Replica(f"vllm-{k}", i) for k, i in enumerate(pool_ids, 1)]
        a.model = MOCK_MODEL
        if a.prefill_s_per_token is None:
            a.prefill_s_per_token = MockConfig().prefill_s_per_token
        scaler = build_scaler(a)
        settings, cfg = _settings(a, len(fixed))
        settings.ec2_poll_s, settings.boot_poll_s = 1.0, 0.1
        settings.drain_poll_s, settings.start_retry_s = 0.2, 0.5
        settings.scrape_timeout_s, settings.exit_wait_s = 2.0, 15.0
        settings.start_grace_s = 1.0
        ep_path = tmp / "endpoints.yaml"
        cloud = Guard(fake, pool_ids, a.max_instances)
        log("config", **_config_record(a, cfg, scaler, fixed, pool), dry_run=True,
            load=phases, workdir=str(tmp))
        ctl = Controller(cloud, host, scaler, cfg, fixed, pool, LocalEndpoints(ep_path), log,
                         settings)
        _handle_signals(ctl)

        def endpoints() -> list[tuple[str, str]]:
            try:
                return [(e.name, f"http://{e.address}:{e.port}")
                        for e in parse_endpoints(ep_path.read_text())]
            except OSError:
                return []

        run = asyncio.create_task(ctl.run())
        stats = await drive_load(endpoints, phases)
        ctl.request_stop()
        code = await run
        log("load", sent=stats.sent, ok=stats.ok, failed=stats.failed,
            by_replica=stats.by_replica)
        added = sum(r["event"] == "added" for r in log.records)
        removed = sum(r["event"] == "removed" for r in log.records)
        still = [i for i in pool_ids if fake.state(i).state != "stopped"]
        print(f"dry run: {added} replica(s) added, {removed} removed; requests "
              f"{stats.ok} ok, {stats.failed} failed, by replica {stats.by_replica}; "
              f"machines left running: {still or 'none'}; log {log_path}", file=sys.stderr)
        return code if code else (0 if added and removed and not still else 1)
    finally:
        fake.close()
        log.close()


def main(argv: Sequence[str] | None = None) -> int:
    if sys.version_info < (3, 11):
        raise SystemExit("needs Python 3.11 or later")
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["summary"]:
        if len(args) != 2:
            print("usage: python3 -m experiments.controller summary LOG.jsonl", file=sys.stderr)
            return 2
        print(json.dumps(summarize(read_log(Path(args[1]))), indent=1))
        return 0
    a = _parser().parse_args(args)
    _fill_defaults(a)
    return asyncio.run(_main_dry(a) if a.dry_run else _main_real(a))


if __name__ == "__main__":
    raise SystemExit(main())
