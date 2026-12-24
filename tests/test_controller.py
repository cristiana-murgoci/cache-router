"""The real autoscaler, against fake machines and mock replicas: no AWS call."""

from __future__ import annotations

import asyncio
import http.client
import json
import socket
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from experiments import controller
from experiments.analyze_autoscale_real import removals
from experiments.boot_timer import healthy, time_boot
from experiments.cloud import (AuthError, CloudError, DirectTunnel, Guard, Instance, Ssh,
                               SshHost)
from experiments.controller import (Controller, Endpoint, EndpointsFile, EventLog,
                                    LocalEndpoints, RemoteEndpoints, Replica, Sample, Settings,
                                    _fill_defaults, _parser, _settings, main, parse_endpoints,
                                    parse_metrics, read_log, render_endpoints, running_seconds,
                                    scrape, summarize, tick_stats)
from experiments.fake_cloud import MOCK_MODEL, FakeCloud, FakeHost
from sim.fleet import ACTIVE, DRAINING, STARTING, Autoscaler, FleetConfig, FleetView, Static

REPO = Path(__file__).resolve().parent.parent

METRICS = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen3.5-9B"} 3.0
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen3.5-9B"} 7.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="Qwen/Qwen3.5-9B",reason="capacity"} 7.0
vllm:prefix_cache_queries_total{engine="0",model_name="Qwen/Qwen3.5-9B"} 360610.0
vllm:prefix_cache_queries_created{engine="0",model_name="Qwen/Qwen3.5-9B"} 1.797e+09
vllm:prefix_cache_hits_total{engine="0",model_name="Qwen/Qwen3.5-9B"} 87552.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="Qwen/Qwen3.5-9B"} 2.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="Qwen/Qwen3.5-9B"} 120.0
vllm:request_success_total{engine="0",finished_reason="abort",model_name="Qwen/Qwen3.5-9B"} 1.0
process_cpu_seconds_total 12.5
"""


def test_metrics_are_summed_over_labels() -> None:
    m = parse_metrics(METRICS)
    assert m["vllm:num_requests_running"] == 3 and m["vllm:num_requests_waiting"] == 7
    assert m["vllm:request_success_total"] == 123  # every finish reason
    assert m["process_cpu_seconds_total"] == 12.5
    s = Sample.of(10.0, m)
    assert (s.waiting, s.running, s.finished, s.queried, s.hits) == (7, 3, 123, 360610, 87552)


def test_tick_stats_count_arrivals_and_prompt_time() -> None:
    a = Sample(0.0, waiting=2, running=3, finished=100, queried=10_000, hits=4_000)
    b = Sample(10.0, waiting=5, running=4, finished=110, queried=34_000, hits=16_000)
    st = tick_stats(a, b, s_per_token=1 / 3000)
    assert st is not None
    assert st.arrivals == 10 + (9 - 5)  # finished, plus the growth of what is held
    assert st.busy == pytest.approx(12_000 / 3000 / 10)  # new prompt tokens only
    assert tick_stats(None, b, 1.0) is None
    assert tick_stats(b, a, 1.0) is None  # time went back
    restarted = Sample(20.0, 0, 0, 1, 50, 0)
    assert tick_stats(b, restarted, 1.0) is None
    busy = tick_stats(a, Sample(1.0, 0, 0, 100, 10_000_000, 4_000), 1.0)
    assert busy is not None and busy.busy == 1.0 and busy.arrivals == 0.0


def test_endpoints_file_round_trips_and_reads_the_repo_files(tmp_path: Path) -> None:
    eps = [Endpoint("vllm-0", "172.31.82.116", 8000), Endpoint("vllm-1", "172.31.90.179", 8000)]
    text = render_endpoints(eps, "Qwen/Qwen3.5-9B")
    assert parse_endpoints(text) == eps
    assert '    port: "8000"' in text and "      model: Qwen/Qwen3.5-9B" in text
    for name, n in [("endpoints.yaml", 2), ("endpoints_one.yaml", 1)]:
        assert parse_endpoints((REPO / "experiments" / "llmd" / name).read_text()) == eps[:n]
    assert parse_endpoints(render_endpoints([], "m")) == []
    path = tmp_path / "endpoints.yaml"
    asyncio.run(LocalEndpoints(path).write(text))
    assert path.read_text() == text and [p.name for p in tmp_path.iterdir()] == [path.name]


def test_remote_endpoints_are_written_by_rename_over_ssh(tmp_path: Path, fake_ssh: Path) -> None:
    target = tmp_path / "home" / "endpoints.yaml"
    target.write_text("old\n")
    text = render_endpoints([Endpoint("vllm-0", "10.0.0.1", 8000)], "m")
    asyncio.run(RemoteEndpoints(Ssh(tmp_path / "key"), "1.2.3.4", str(target)).write(text))
    assert target.read_text() == text
    assert not (tmp_path / "home" / "endpoints.yaml.tmp").exists()
    call = fake_ssh.read_text().splitlines()[-1]
    assert "ubuntu@1.2.3.4" in call and f"sudo mv -f {target}.tmp {target}" in call


def rec(t: float, event: str, **kw: Any) -> dict[str, Any]:
    return {"t": t, "event": event, **kw}


def test_running_time_and_gpu_hours_come_from_ec2_states() -> None:
    log = [rec(0, "config", fixed=["vllm-0"]), rec(10, "control_start"),
           rec(20, "ec2_state", instance="i-1", to="pending"),
           rec(50, "ec2_state", instance="i-1", to="running"),
           rec(350, "ec2_state", instance="i-1", to="stopping"),
           rec(400, "ec2_state", instance="i-1", to="stopped"),
           rec(500, "ec2_state", instance="i-1", to="running"),
           rec(3610, "end")]
    assert running_seconds(log) == {"i-1": 300 + 3110}
    assert running_seconds(log, (100, 3000)) == {"i-1": 250 + 2500}
    s = summarize(log)
    assert s["control_s"] == 3600 and s["fixed_replicas"] == 1
    assert s["gpu_hours_window"] == pytest.approx((3600 + 300 + 3110) / 3600, abs=1e-4)


# ---------------------------------------------------------------- with fake machines

class World:
    """A fixed mock replica, fake machines to manage, and a local endpoints file."""

    def __init__(self, tmp: Path, pool: list[str], pending_s: float, stopping_s: float) -> None:
        self.fake = FakeCloud(["i-fixed", *pool], tmp / "machines", pending_s=pending_s,
                              stopping_s=stopping_s)
        self.host = FakeHost(self.fake, ssh_s=0.1, delay_s=0.2)
        self.pool_ids = pool
        self.endpoints = tmp / "endpoints.yaml"
        self.log_path = tmp / "controller.jsonl"
        self.fake.boot_now("i-fixed")
        self.host.spawn("i-fixed")
        addr = self.host.endpoint(Instance("i-fixed", "running"))
        base = f"http://{addr[0]}:{addr[1]}"
        deadline = time.monotonic() + 20
        while not healthy(base) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.fixed = Replica("vllm-0", address=addr, tunnel=DirectTunnel(base))

    def controller(self, scaler: Autoscaler, max_instances: int = 1, host: FakeHost | None = None,
                   endpoints: EndpointsFile | None = None,
                   **settings: Any) -> tuple[Controller, Guard]:
        guard = Guard(self.fake, self.pool_ids, max_instances)
        pool = [Replica(f"vllm-{k}", i) for k, i in enumerate(self.pool_ids, 1)]
        n = 1 + min(max_instances, len(pool))
        cfg = FleetConfig(initial_replicas=1, min_replicas=1, max_replicas=n, startup_s=1.0,
                          tick_s=settings.get("period_s", 0.2))
        s = Settings(model=MOCK_MODEL, period_s=0.2, boot_poll_s=0.05, ec2_poll_s=0.5,
                     drain_grace_s=0.1, drain_poll_s=0.05, drain_quiet_s=0.2,
                     start_retry_s=0.05, start_grace_s=0.5, exit_wait_s=10.0)
        for k, v in settings.items():
            setattr(s, k, v)
        log = EventLog(self.log_path)
        return Controller(guard, host or self.host, scaler, cfg, [self.fixed], pool,
                          endpoints or LocalEndpoints(self.endpoints), log, s), guard

    def close(self) -> None:
        self.fake.close()


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    w = World(tmp_path, ["i-a", "i-b"], pending_s=0.2, stopping_s=0.2)
    yield w
    w.close()


def events(records: list[dict[str, Any]], *names: str) -> list[dict[str, Any]]:
    return [r for r in records if r["event"] in names]


def test_dry_run_scales_out_under_load_and_back_in_when_it_ends(tmp_path: Path) -> None:
    log_path = tmp_path / "dry.jsonl"
    # long enough for a busy computer: the replica serves well before the heavy load
    # ends, and is removed well before the light load does
    code = main(["--dry-run", "--quiet", "--log", str(log_path), "--period", "0.25",
                 "--dry-load", "1:2,8:20,9:1"])
    assert code == 0
    records = read_log(log_path)
    seq = [r["event"] for r in records]
    first = {e: seq.index(e) for e in ("control_start", "added", "drain", "removed", "end")}
    assert first["control_start"] < first["added"] < first["drain"] < first["removed"] < first["end"]
    starts = [r for r in events(records, "decision") if r["action"] == "start"]
    removes = [r for r in events(records, "decision") if r["action"] == "remove"]
    assert len(starts) == 1 and len(removes) == 1
    # Scale-out came from the queue rule, scale-in from low use.
    out = next(r for r in events(records, "tick") if r["action"].startswith("start"))
    assert out["view"]["waiting_per_active"] > 4 and out["target"] == 2
    gone = next(r for r in events(records, "tick") if r["action"].startswith("remove"))
    assert gone["view"]["busy_fraction"] < 0.3 and gone["target"] == 1
    assert all(1 <= r["target"] <= 2 for r in events(records, "tick") if "target" in r)
    # Every EC2 change was logged, and the machine ended stopped.
    states = [r["to"] for r in events(records, "ec2_state")]
    assert states == ["stopped", "pending", "running", "stopping", "stopped"]
    names = [r["names"] for r in events(records, "endpoints")]
    assert names == [["vllm-0"], ["vllm-0", "vllm-1"], ["vllm-0"]]
    boot = events(records, "boot_done")[0]
    assert boot["error"] is None and "first_token" in boot["milestones"]
    summary = events(records, "summary")[0]
    assert 0 < summary["pool_running_s"]["i-fake-1"] < summary["control_s"]
    load = events(records, "load")[0]
    assert load["failed"] == 0 and load["by_replica"]["vllm-1"] > 0
    final = parse_endpoints((tmp_path / "dry_dry" / "endpoints.yaml").read_text())
    assert [e.name for e in final] == ["vllm-0"]


def test_stop_request_during_a_start_stops_the_machine(world: World) -> None:
    ctl, guard = world.controller(Static(2), boot_timeout_s=30.0)
    world.host.delay_s = 3.0  # the replica takes a while to serve

    async def go() -> int:
        run = asyncio.create_task(ctl.run())
        while not any(r["event"] == "ec2_state" and r["to"] == "running"
                      for r in ctl.log.records):
            await asyncio.sleep(0.02)
        ctl.request_stop()  # what Ctrl-C does
        return await run

    assert asyncio.run(go()) == 0
    assert world.fake.state("i-a").state == "stopped"
    assert guard.started == set() and ("stop", "i-a") in world.fake.calls
    assert not events(ctl.log.records, "added")
    assert [e.name for e in parse_endpoints(world.endpoints.read_text())] == ["vllm-0"]


def test_the_cap_and_the_fleet_size_limit_starts(world: World) -> None:
    ctl, guard = world.controller(Static(3), max_instances=1, duration_s=2.5)
    assert asyncio.run(ctl.run()) == 0
    started = {r["instance"] for r in events(ctl.log.records, "decision")
                if r["action"] == "start"}
    assert started == {"i-a"} and ("start", "i-b") not in world.fake.calls
    assert all(r["target"] == 2 for r in events(ctl.log.records, "tick") if "target" in r)
    assert world.fake.state("i-a").state == "stopped"  # stopped on exit


def test_a_start_that_fails_is_stopped(world: World) -> None:
    class Broken(FakeHost):
        def launch_command(self, inst: Instance) -> list[str]:
            return ["sh", "-c", "echo 'no GPU'; exit 8"]

    ctl, _ = world.controller(Static(2), host=Broken(world.fake, ssh_s=0.0), duration_s=1.5)
    assert asyncio.run(ctl.run()) == 0
    failed = events(ctl.log.records, "boot_done")[0]
    assert "exit code 8" in failed["error"]
    removed = events(ctl.log.records, "removed")
    assert removed and removed[0]["why"].startswith("start failed")
    assert world.fake.state("i-a").state == "stopped"


def test_refuses_to_begin_with_a_managed_machine_running(world: World) -> None:
    world.fake.start("i-b")  # started by someone else
    ctl, guard = world.controller(Static(1))
    assert asyncio.run(ctl.run()) == 2
    assert "i-b" in events(ctl.log.records, "error")[0]["message"]
    assert world.fake.calls == [("start", "i-b")]  # nothing started, and not stopped either


def test_victim_is_a_starting_machine_first_then_the_least_loaded(world: World) -> None:
    ctl, _ = world.controller(Static(1), max_instances=2)
    a, b = ctl.pool
    a.phase, a.ready_at, a.last = ACTIVE, 5.0, Sample(0, 3, 1, 0, 0, 0)
    b.phase, b.ready_at, b.last = ACTIVE, 9.0, Sample(0, 0, 2, 0, 0, 0)
    assert ctl._victim() is b  # less work
    b.last = Sample(0, 3, 1, 0, 0, 0)
    assert ctl._victim() is b  # same work: the newer one
    b.phase = STARTING
    assert ctl._victim() is b  # a machine still starting goes first
    b.phase = "stopped"
    ctl.cfg = FleetConfig(min_replicas=2, max_replicas=3)
    assert ctl._victim() is None  # never below the minimum


def test_a_replica_that_starts_serving_during_a_tick_is_still_counted(
        world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tick reads every active replica, which takes a moment. A replica added in that
    moment must not be missing from the view (neither active nor starting): a fixed
    fleet of two would then start a third machine."""
    ctl, _ = world.controller(Static(2), max_instances=2)
    a, b = ctl.pool
    a.phase, b.ec2 = STARTING, "stopped"
    read = ctl._scrape

    async def slow(r: Replica) -> Sample | None:
        a.phase = ACTIVE  # its start ends while replica 0 is being read
        return await read(r)

    monkeypatch.setattr(ctl, "_scrape", slow)
    asyncio.run(ctl._tick())
    (tick,) = events(ctl.log.records, "tick")
    assert (tick["view"]["active"], tick["view"]["starting"]) == (1, 1)
    assert (tick["target"], tick["action"]) == (2, "none")
    assert not events(ctl.log.records, "decision") and b.phase == "stopped"


def test_a_dead_tunnel_is_reopened_after_three_failed_reads(world: World) -> None:
    ctl, _ = world.controller(Static(1))
    good = world.fixed.tunnel
    assert good is not None
    world.fixed.tunnel = DirectTunnel("http://127.0.0.1:9")  # nothing listens there

    async def reopen() -> DirectTunnel:
        return DirectTunnel(good.base)

    world.fixed.reopen = reopen

    async def go() -> None:
        for _ in range(3):
            await ctl._tick()
        await asyncio.gather(*ctl._reopening)
        await ctl._tick()

    asyncio.run(go())
    ticks = events(ctl.log.records, "tick")
    assert [t["action"] for t in ticks[:3]] == ["none: no metrics"] * 3
    assert "view" in ticks[3] and world.fixed.failures == 0
    assert events(ctl.log.records, "tunnel")[0]["reopened"] is True


def test_an_expired_aws_sign_in_ends_the_run(world: World) -> None:
    class Expired(FakeCloud):
        def start(self, instance_id: str) -> None:
            raise AuthError("ExpiredToken (fake)")

    world.fake.__class__ = Expired
    ctl, guard = world.controller(Static(2), duration_s=5.0)
    assert asyncio.run(ctl.run()) == 4
    assert "ExpiredToken" in events(ctl.log.records, "fatal")[0]["message"]
    assert guard.started == set() and world.fake.state("i-a").state == "stopped"


# ---------------------------------------------------------------- scale-in, then out again

class Plan(Autoscaler):
    """Asks for each size in turn, moving on once the fleet has the size asked for and
    nothing is starting or draining; not while `hold` is set, so that a test can get
    ready before the next size is asked for."""

    def __init__(self, *sizes: int, hold: bool = False) -> None:
        self.sizes, self.at, self.hold = sizes, 0, hold

    def desired(self, view: FleetView, cfg: FleetConfig) -> int:
        settled = view.active == self.sizes[self.at] and not view.starting and not view.draining
        if settled and not self.hold and self.at < len(self.sizes) - 1:
            self.at += 1
        return self.sizes[self.at]


async def until(ctl: Controller, event: str, n: int = 1, timeout_s: float = 60.0) -> None:
    """Wait until the controller has logged `event` n times."""
    deadline = time.monotonic() + timeout_s
    while len(events(ctl.log.records, event)) < n and time.monotonic() < deadline:
        await asyncio.sleep(0.01)


def ask(base: str, max_tokens: int = 1) -> int:
    """One request to a replica, as the router sends it: its HTTP status, -1 if it failed.
    The mock replica writes 40 tokens a second."""
    body = json.dumps({"model": MOCK_MODEL, "prompt": "a b c", "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(f"{base}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            r.read()
            return int(r.status)
    except (OSError, http.client.HTTPException):
        return -1


async def run_until(ctl: Controller, done: Any, timeout_s: float = 60.0) -> int:
    """Run the controller until `done(records)` holds, then stop it as Ctrl-C does."""
    run = asyncio.create_task(ctl.run())
    deadline = time.monotonic() + timeout_s
    while not done(ctl.log.records) and not run.done() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    ctl.request_stop()
    return await run


def test_a_drained_replica_is_stopped_and_its_machine_serves_again_later(tmp_path: Path) -> None:
    w = World(tmp_path, ["i-a"], pending_s=0.2, stopping_s=0.2)  # one machine: the same one
    try:
        ctl, guard = w.controller(Plan(2, 1, 2))
        code = asyncio.run(run_until(ctl, lambda rec: len(events(rec, "boot_done")) == 2))
    finally:
        w.close()
    assert code == 0
    mine = [(r["event"], r.get("action", r.get("why", ""))) for r in ctl.log.records
            if r.get("replica") == "vllm-1" and r["event"] in (
                "decision", "added", "drain", "drained", "stop", "removed")]
    assert mine == [("decision", "start"), ("added", ""), ("decision", "remove"), ("drain", ""),
                    ("drained", ""), ("stop", "scale in"), ("removed", "scale in"),
                    ("decision", "start"), ("added", "")]
    assert events(ctl.log.records, "drained")[0]["empty"] is True
    names = [r["names"] for r in events(ctl.log.records, "endpoints")]
    assert names == [["vllm-0"], ["vllm-0", "vllm-1"], ["vllm-0"], ["vllm-0", "vllm-1"],
                     ["vllm-0"]]
    states = [r["to"] for r in events(ctl.log.records, "ec2_state")]
    assert states == ["stopped", "pending", "running", "stopping", "stopped",
                      "pending", "running", "stopping", "stopped"]
    assert [r["name"] for r in events(ctl.log.records, "boot_done")] == ["vllm-1_1", "vllm-1_2"]
    assert all(r["error"] is None for r in events(ctl.log.records, "boot_done"))
    assert guard.started == set() and w.fake.state("i-a").state == "stopped"
    # the analysis reads the same events
    t0 = events(ctl.log.records, "control_start")[0]["t"]
    (gone,) = removals(ctl.log.records, t0)
    assert gone.replica == "vllm-1" and gone.served_s is not None and gone.served_s > 0
    assert gone.empty is True and gone.drain_s is not None
    after = [t for t in (gone.stop_s, gone.left_running_s, gone.removed_s) if t is not None]
    assert len(after) == 3 and gone.decided_s < after[0] <= after[1] <= after[2]


class Strict(FakeCloud):
    """As EC2: a machine that is still pending cannot be stopped."""

    def really(self, instance_id: str) -> str:
        """The machine's state now, whatever a lagging read would say."""
        with self._lock:
            return self._get(instance_id).state

    def stop(self, instance_id: str) -> None:
        if self.really(instance_id) == "pending":
            with self._lock:
                self.calls.append(("stop", instance_id))
            raise CloudError(f"IncorrectInstanceState: {instance_id} is pending (fake)")
        super().stop(instance_id)


class Once(Autoscaler):
    """Two replicas at the first tick, one from then on."""

    asked = False

    def desired(self, view: FleetView, cfg: FleetConfig) -> int:
        first, self.asked = not self.asked, True
        return 2 if first else 1


def test_a_replica_removed_while_its_machine_is_pending_is_stopped_once_ec2_allows(
        tmp_path: Path) -> None:
    w = World(tmp_path, ["i-a"], pending_s=1.0, stopping_s=0.2)
    w.fake.__class__ = Strict
    try:
        ctl, guard = w.controller(Once())
        code = asyncio.run(run_until(ctl, lambda rec: bool(events(rec, "removed"))))
    finally:
        w.close()
    assert code == 0
    assert not events(ctl.log.records, "added") and not events(ctl.log.records, "drain")
    stop = events(ctl.log.records, "stop")[0]
    assert stop["why"] == "scale in while starting"
    calls = [r["ok"] for r in events(ctl.log.records, "ec2_call")]
    assert calls[0] is False and calls[-1] is True  # refused while pending, then accepted
    assert events(ctl.log.records, "removed")[0]["why"] == "scale in while starting"
    assert [r["names"] for r in events(ctl.log.records, "endpoints")] == [["vllm-0"]]
    assert guard.started == set() and w.fake.state("i-a").state == "stopped"
    t0 = events(ctl.log.records, "control_start")[0]["t"]
    (gone,) = removals(ctl.log.records, t0)
    assert gone.served_s is None and gone.drain_s is None and gone.removed_s is not None


def removed_at(ctl: Controller) -> float:
    return float(events(ctl.log.records, "removed")[0]["rel"])


class Lagging(Strict):
    """... and whose reads go on saying "stopped" after a start, until a stop is accepted
    (EC2's reads can lag its writes; here for as long as it takes)."""

    def state(self, instance_id: str) -> Instance:
        if instance_id != "i-fixed" and self.really(instance_id) in ("pending", "running"):
            return Instance(instance_id, "stopped", None, "127.0.0.1")
        return super().state(instance_id)


def test_a_stopped_read_counts_only_once_ec2_has_accepted_a_stop(tmp_path: Path) -> None:
    """EC2 refuses to stop a pending machine, and its reads can still say "stopped" just
    after an accepted start. Taken together as "it is stopped", the machine would start
    and run outside the fleet. Nor does a read made before the accepted stop count."""
    w = World(tmp_path, ["i-a"], pending_s=1.0, stopping_s=0.4)
    w.fake.__class__ = Lagging
    assert isinstance(w.fake, Lagging)
    fake = w.fake
    then: list[str] = []  # the machine's true state when `removed` was logged

    def removed(rec: list[dict[str, Any]]) -> bool:
        if events(rec, "removed") and not then:
            then.append(fake.really("i-a"))
        return bool(then)

    try:
        ctl, guard = w.controller(Once(), stop_retry_s=0.1, stop_again_s=0.3)
        code = asyncio.run(run_until(ctl, removed))
    finally:
        w.close()
    assert code == 0 and then == ["stopped"]
    seen = [r["to"] for r in events(ctl.log.records, "ec2_state") if r["rel"] <= removed_at(ctl)]
    assert seen[-2:] == ["stopping", "stopped"]  # watched after the stop that was accepted
    order = [(r["event"], r.get("ok")) for r in events(ctl.log.records, "ec2_call", "removed")]
    assert order[0] == ("ec2_call", False)  # refused: the machine was pending
    assert order[-2:] == [("ec2_call", True), ("removed", None)]
    assert order.index(("ec2_call", True)) >= 3  # after the three tries of the first stop
    assert guard.started == set() and not events(ctl.log.records, "error")


def test_a_stop_refused_at_shutdown_is_sent_again_whatever_ec2_reads(tmp_path: Path) -> None:
    w = World(tmp_path, ["i-a"], pending_s=4.5, stopping_s=0.2)  # pending through stop_all
    w.fake.__class__ = Strict
    w.fake.stale_reads = 10_000
    assert isinstance(w.fake, Strict)
    try:
        ctl, guard = w.controller(Static(2), stop_retry_s=0.1, boot_timeout_s=30.0)
        code = asyncio.run(run_until(ctl, lambda rec: ("start", "i-a") in w.fake.calls))
        left = w.fake.really("i-a")
    finally:
        w.close()
    assert code == 0 and left == "stopped"
    assert events(ctl.log.records, "stop_all")[0]["failed"].keys() == {"i-a"}
    assert events(ctl.log.records, "ec2_call")[-1]["ok"] is True
    assert guard.started == set() and not events(ctl.log.records, "STILL_RUNNING")


def test_the_quiet_time_before_a_stop_comes_from_the_command_line() -> None:
    def settings(*argv: str) -> Settings:
        args = _parser().parse_args(["--instance", "i-a=vllm-1", *argv])
        _fill_defaults(args)
        return _settings(args, 1)[0]

    real = settings()
    assert (real.drain_grace_s, real.drain_quiet_s, real.drain_timeout_s) == (5.0, 10.0, 600.0)
    assert settings("--drain-quiet", "20").drain_quiet_s == 20.0
    assert settings("--dry-run").drain_quiet_s == 0.5


class Flaky:
    """An endpoints file that cannot be written while `broken` is set."""

    def __init__(self, inner: LocalEndpoints) -> None:
        self.inner, self.broken = inner, False

    async def write(self, text: str) -> None:
        if self.broken:
            raise CloudError("writing /etc/epp/endpoints.yaml on the router: exit 255 (fake)")
        await self.inner.write(text)


def test_a_replica_the_router_cannot_be_told_to_drop_stays_in_service(tmp_path: Path) -> None:
    w = World(tmp_path, ["i-a"], pending_s=0.2, stopping_s=0.2)
    flaky = Flaky(LocalEndpoints(w.endpoints))
    seen: dict[str, Any] = {}

    def listed() -> list[str]:
        return [e.name for e in parse_endpoints(w.endpoints.read_text())]

    plan = Plan(2, 1, hold=True)  # no removal before the file is broken

    async def go(ctl: Controller) -> int:
        run = asyncio.create_task(ctl.run())
        await until(ctl, "added")
        flaky.broken = True  # the router machine cannot be reached from now on
        plan.hold = False
        await until(ctl, "kept")
        seen["kept"] = (listed(), w.fake.state("i-a").state)
        flaky.broken = False
        await until(ctl, "removed")
        seen["removed"] = (listed(), w.fake.state("i-a").state)
        ctl.request_stop()
        return await run

    try:
        ctl, guard = w.controller(plan, endpoints=flaky, router_wait_s=0.5)
        code = asyncio.run(go(ctl))
    finally:
        w.close()
    assert code == 0
    # given up: the router still lists the replica, so its machine keeps running
    assert seen["kept"] == (["vllm-0", "vllm-1"], "running")
    assert seen["removed"] == (["vllm-0"], "stopped")
    mine = [r["event"] for r in ctl.log.records if r.get("replica") == "vllm-1" and r["event"]
            in ("decision", "added", "kept", "drain", "drained", "stop", "removed")]
    assert mine[:4] == ["decision", "added", "decision", "kept"]
    assert mine[-5:] == ["decision", "drain", "drained", "stop", "removed"]
    assert "stop" not in mine[:-2] and "drain" not in mine[:-4]  # never before the file changed
    t0 = events(ctl.log.records, "control_start")[0]["t"]
    gone = removals(ctl.log.records, t0)
    assert [x.kept for x in gone] == [True] * (len(gone) - 1) + [False]
    assert gone[0].removed_s is None and gone[-1].removed_s is not None
    first, last = gone[0].served_s, gone[-1].served_s
    assert first is not None and last is not None and last > first  # it served on meanwhile


def test_a_removed_replica_is_stopped_only_after_requests_stop_reaching_it(
        tmp_path: Path) -> None:
    """A router that applies the removal late still sends requests for a while. Between
    two of them the replica is empty, which must not be taken for the end."""
    w = World(tmp_path, ["i-a"], pending_s=0.2, stopping_s=0.2)
    answers: list[int] = []
    sent_at: list[float] = []
    # held until the start's own first-token request is over: it is not the router's
    plan = Plan(2, 1, hold=True)

    async def go(ctl: Controller) -> int:
        run = asyncio.create_task(ctl.run())
        deadline = time.monotonic() + 60
        await until(ctl, "boot_done")
        plan.hold = False
        await until(ctl, "drain")
        tunnel = ctl.pool[0].tunnel
        assert tunnel is not None
        for _ in range(6):  # the late router: six more requests, with gaps between them
            sent_at.append(ctl.now())
            answers.append(await asyncio.to_thread(ask, tunnel.base))
            await asyncio.sleep(0.1)
        while not events(ctl.log.records, "removed") and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        ctl.request_stop()
        return await run

    try:
        ctl, _ = w.controller(plan, drain_quiet_s=1.0)
        code = asyncio.run(go(ctl))
    finally:
        w.close()
    assert code == 0 and answers == [200] * 6  # none met a stopped machine
    (drained,) = events(ctl.log.records, "drained")
    assert drained["empty"] is True and drained["arrived"] == 6
    assert drained["last_arrival_s"] > 0.5
    (stop,) = events(ctl.log.records, "stop")
    assert stop["rel"] - sent_at[-1] >= 1.0  # a full quiet second after the last one
    t0 = events(ctl.log.records, "control_start")[0]["t"]
    (gone,) = removals(ctl.log.records, t0)
    assert gone.arrived == 6 and gone.last_arrival_s == drained["last_arrival_s"]


def test_a_machine_aws_will_not_stop_is_told_to_power_itself_off(world: World) -> None:
    class Expired(FakeCloud):
        """The AWS sign-in ends: from then on every call is refused."""

        gone = False

        def stop(self, instance_id: str) -> None:
            if self.gone:
                raise AuthError("ExpiredToken (fake)")
            super().stop(instance_id)

        def state(self, instance_id: str) -> Instance:
            if self.gone:
                raise AuthError("ExpiredToken (fake)")
            return super().state(instance_id)

    world.fake.__class__ = Expired
    assert isinstance(world.fake, Expired)
    fake = world.fake
    ctl, guard = world.controller(Static(2), duration_s=60.0)

    async def go() -> int:
        run = asyncio.create_task(ctl.run())
        deadline = time.monotonic() + 60
        while not events(ctl.log.records, "added") and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        fake.gone = True  # the watcher's next read finds out, and the run ends
        return await run

    assert asyncio.run(go()) == 5  # it cannot see the machine stopped
    assert "AWS sign-in" in events(ctl.log.records, "fatal")[0]["message"]
    assert events(ctl.log.records, "stop_all")[0]["failed"].keys() == {"i-a"}
    off = [(r["replica"], r["instance"], r["ok"]) for r in events(ctl.log.records, "power_off")]
    assert off == [("vllm-1", "i-a", True)] and fake.powered_off == ["i-a"]
    assert events(ctl.log.records, "STILL_RUNNING")[0]["instances"] == ["i-a"]
    fake.gone = False
    time.sleep(0.3)
    assert fake.state("i-a").state == "stopped" and fake.state("i-b").state == "stopped"


def test_the_ssh_power_off_is_tried_again_and_reports_what_ssh_said(
        tmp_path: Path, fake_ssh: Path) -> None:
    """The stand-in for ssh refuses every `shutdown` (exit 97), as a machine that cannot
    be reached does: the order is sent `tries` times, and the answer is False."""
    host = SshHost(Ssh(tmp_path / "key"))
    inst = Instance("i-a", "running", "1.2.3.4", "10.0.0.1")
    assert asyncio.run(host.power_off(inst, tries=2, pause_s=0.0)) is False
    calls = fake_ssh.read_text().splitlines()
    assert len(calls) == 2
    assert all("ubuntu@1.2.3.4" in c and c.endswith(" sudo shutdown -h now") for c in calls)
    assert all("ConnectTimeout=10" in c and "BatchMode=yes" in c for c in calls)


# ---------------------------------------------------------------- when something goes wrong

def cut_short_server() -> tuple[socket.socket, str]:
    """A server whose every answer announces 5000 bytes, sends 20 and ends."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)

    def serve() -> None:
        while True:
            try:
                c, _ = srv.accept()
            except OSError:
                return
            c.recv(4096)
            c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                      b"Content-Length: 5000\r\n\r\n# HELP vllm:num_requ")
            c.close()

    threading.Thread(target=serve, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.getsockname()[1]}"


def test_a_metrics_answer_cut_short_counts_as_no_answer() -> None:
    """A tunnel that dies in the middle of an answer: http.client's IncompleteRead, which
    is no OSError. Raised out of a tick it would end the run."""
    srv, base = cut_short_server()
    try:
        assert asyncio.run(scrape(base)) is None
    finally:
        srv.close()


def test_a_drain_that_ends_with_an_unexpected_error_is_logged_and_its_machine_stopped(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = World(tmp_path, ["i-a"], pending_s=0.2, stopping_s=0.2)
    try:
        ctl, guard = w.controller(Plan(2, 1))
        read = ctl._scrape

        async def broken(r: Replica) -> Sample | None:
            if r.phase == DRAINING:
                raise RuntimeError("a bug in the drain (fake)")
            return await read(r)

        monkeypatch.setattr(ctl, "_scrape", broken)
        code = asyncio.run(run_until(ctl, lambda rec: bool(events(rec, "removed"))))
        left = w.fake.state("i-a").state
    finally:
        w.close()
    assert code == 0 and left == "stopped" and guard.started == set()
    (error,) = [r for r in events(ctl.log.records, "error") if r.get("what") == "drain"]
    assert error["replica"] == "vllm-1" and "RuntimeError: a bug in the drain" in error["message"]
    assert events(ctl.log.records, "removed")[0]["why"] == "scale in (the drain failed)"
    # not left draining: later ticks see the fleet as it is
    last = [t for t in events(ctl.log.records, "tick") if "view" in t][-1]
    assert (last["view"]["active"], last["view"]["draining"]) == (1, 0)


def test_a_start_task_that_dies_while_its_replica_drains_leaves_the_drain_to_end(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The error is logged and the drain stops the machine, once. A second stop task next
    to the drain would leave the drain waiting, to stop the replica's next start."""
    w = World(tmp_path, ["i-a"], pending_s=0.2, stopping_s=0.2)  # one machine: the same one
    boots = 0

    async def dies_once(*args: Any, **kw: Any) -> Any:
        nonlocal boots
        boots += 1
        first = boots == 1
        out = await time_boot(*args, **kw)
        deadline = time.monotonic() + 20
        while first and ctl.pool[0].phase != DRAINING and time.monotonic() < deadline:
            await asyncio.sleep(0.005)
        if first:
            raise RuntimeError("a bug after the first token (fake)")
        return out

    async def go() -> int:
        run = asyncio.create_task(ctl.run())
        await until(ctl, "added", 2)
        await asyncio.sleep(1.0)  # a drain left over from the first removal would stop it now
        ctl.request_stop()
        return await run

    monkeypatch.setattr(controller, "time_boot", dies_once)
    try:
        ctl, guard = w.controller(Plan(2, 1, 2), drain_quiet_s=0.5)
        code = asyncio.run(go())
    finally:
        w.close()
    assert code == 0 and guard.started == set() and w.fake.state("i-a").state == "stopped"
    (error,) = events(ctl.log.records, "error")
    assert error["what"] == "boot" and "RuntimeError: a bug after" in error["message"]
    mine = [(r["event"], r.get("action", r.get("why", ""))) for r in ctl.log.records
            if r.get("replica") == "vllm-1" and r["event"] in (
                "decision", "added", "drain", "drained", "stop", "removed")]
    assert mine == [("decision", "start"), ("added", ""), ("decision", "remove"), ("drain", ""),
                    ("drained", ""), ("stop", "scale in"), ("removed", "scale in"),
                    ("decision", "start"), ("added", "")]


@pytest.mark.parametrize("reopens", [True, False])
def test_a_draining_replica_that_cannot_be_read_is_not_stopped_at_once(
        tmp_path: Path, reopens: bool) -> None:
    """The controller reads a replica through its own tunnel, which is not the way the
    router's requests take. When it dies during a drain nothing is known about the
    replica, and an answer under way must not meet a stopped machine: a new tunnel is
    tried, and without one the wait goes on to the drain's time limit."""
    w = World(tmp_path, ["i-a"], pending_s=0.2, stopping_s=0.2)
    plan = Plan(2, 1, hold=True)
    dead = DirectTunnel("http://127.0.0.1:9")  # nothing listens there

    async def no_way() -> DirectTunnel:
        return dead

    async def go(ctl: Controller) -> tuple[int, int]:
        run = asyncio.create_task(ctl.run())
        await until(ctl, "boot_done")
        r = ctl.pool[0]
        assert r.tunnel is not None
        long = asyncio.create_task(asyncio.to_thread(ask, r.tunnel.base, 60))  # 1.5 s
        await asyncio.sleep(0.2)
        plan.hold = False
        await until(ctl, "drain")
        r.tunnel = dead
        if not reopens:
            r.reopen = no_way
        answer = await long
        await until(ctl, "removed")
        ctl.request_stop()
        return await run, answer

    try:
        ctl, _ = w.controller(plan, drain_quiet_s=0.3, drain_timeout_s=4.0)
        code, answer = asyncio.run(go(ctl))
    finally:
        w.close()
    assert code == 0 and answer == 200  # the answer was not cut off
    (drained,) = events(ctl.log.records, "drained")
    (drain,) = events(ctl.log.records, "drain")
    (stop,) = events(ctl.log.records, "stop")
    assert stop["rel"] - drain["rel"] > 1.0  # not at the third failed read
    assert events(ctl.log.records, "tunnel")[0]["reopened"] is True
    if reopens:
        assert drained["empty"] is True and drained["waited_s"] < 4.0
    else:
        assert drained["empty"] is None and drained["waited_s"] >= 4.0  # could not tell
    t0 = events(ctl.log.records, "control_start")[0]["t"]
    (gone,) = removals(ctl.log.records, t0)
    assert gone.empty is drained["empty"] and gone.removed_s is not None


@pytest.mark.parametrize("last_read", [True, False])
def test_a_replica_still_sent_requests_when_its_drain_times_out_stays_in_service(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, last_read: bool) -> None:
    """The file was written, but the router goes on sending (it did not apply it). At
    the drain's time limit the machine is not stopped under those requests: the replica
    goes back into the file, and the rule decides again. Also when the reads just before
    the limit fail: requests were seen to arrive a moment earlier."""
    w = World(tmp_path, ["i-a"], pending_s=0.2, stopping_s=0.2)
    plan = Plan(2, 1, hold=True)
    answers: list[int] = []
    reads: list[float] = []  # of the first drain

    async def fails_at_the_limit(r: Replica) -> Sample | None:
        if r.phase == DRAINING and not events(ctl.log.records, "kept"):
            reads.append(time.monotonic())
            if reads[-1] - reads[0] >= 1.25:  # the last quarter second of the 1.5 s
                return None
        return await read(r)

    async def go(ctl: Controller) -> int:
        run = asyncio.create_task(ctl.run())
        await until(ctl, "boot_done")
        plan.hold = False
        await until(ctl, "drain")
        tunnel = ctl.pool[0].tunnel
        assert tunnel is not None
        deadline = time.monotonic() + 30
        while not events(ctl.log.records, "kept") and time.monotonic() < deadline:
            answers.append(await asyncio.to_thread(ask, tunnel.base))
            await asyncio.sleep(0.1)
        for _ in range(3):  # and it still answers
            answers.append(await asyncio.to_thread(ask, tunnel.base))
        await until(ctl, "removed")  # nothing is sent any more: the next removal ends
        ctl.request_stop()
        return await run

    try:
        ctl, _ = w.controller(plan, drain_quiet_s=0.5 if last_read else 0.8,
                              drain_timeout_s=1.5)
        read = ctl._scrape
        if not last_read:
            monkeypatch.setattr(ctl, "_scrape", fails_at_the_limit)
        code = asyncio.run(go(ctl))
    finally:
        w.close()
    assert code == 0 and len(answers) > 6 and answers == [200] * len(answers)
    (kept,) = events(ctl.log.records, "kept")
    assert kept["why"] == "requests were still being sent to it"
    # until then no stop was sent, and the file's last change put the replica back
    before = ctl.log.records[:ctl.log.records.index(kept)]
    assert not events(before, "stop", "ec2_call")
    assert events(before, "endpoints")[-1]["names"] == ["vllm-0", "vllm-1"]
    first = events(ctl.log.records, "drained")[0]
    assert first["empty"] is (False if last_read else None)  # None: not read at the end
    assert first["arrived"] >= 3 and first["waited_s"] >= 1.5
    mine = [r["event"] for r in ctl.log.records if r.get("replica") == "vllm-1" and r["event"]
            in ("added", "kept", "drain", "drained", "stop", "removed")]
    assert mine == ["added", "drain", "drained", "kept", "drain", "drained", "stop", "removed"]
    t0 = events(ctl.log.records, "control_start")[0]["t"]
    gone = removals(ctl.log.records, t0)
    assert [x.kept for x in gone] == [True, False]
    assert gone[0].kept_why == kept["why"] and gone[0].arrived == first["arrived"]


def test_a_replica_put_back_in_service_during_a_tick_is_still_counted(
        world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """As for a replica that starts serving during a tick's reads: one whose removal is
    given up in that moment was draining before and is active after, and counted as
    neither it would be replaced by a new machine."""
    ctl, _ = world.controller(Static(2), max_instances=2)
    a, b = ctl.pool
    a.phase, b.ec2 = DRAINING, "stopped"
    read = ctl._scrape

    async def slow(r: Replica) -> Sample | None:
        a.phase = ACTIVE  # `kept`, while replica 0 is being read
        return await read(r)

    monkeypatch.setattr(ctl, "_scrape", slow)
    asyncio.run(ctl._tick())
    (tick,) = events(ctl.log.records, "tick")
    view = tick["view"]
    assert (view["active"], view["starting"], view["draining"]) == (1, 1, 0)
    assert (tick["target"], tick["action"]) == (2, "none")
    assert not events(ctl.log.records, "decision") and b.phase == "stopped"


class SlowFile:
    """An endpoints file whose next write takes `wait_s` seconds (a router that is slow
    to answer, or a removal that is trying to write the same file)."""

    def __init__(self, inner: LocalEndpoints) -> None:
        self.inner, self.wait_s = inner, 0.0

    async def write(self, text: str) -> None:
        wait, self.wait_s = self.wait_s, 0.0
        await asyncio.sleep(wait)
        await self.inner.write(text)


def test_a_tick_held_up_by_the_endpoints_file_counts_the_time_that_passed(world: World) -> None:
    """The requests a tick counts arrived until it reads the replicas. Divided by the
    time to a clock read before the wait for the file, four requests in a second looked
    like twenty a second, and the predictive rule would start machines for them."""
    slow = SlowFile(LocalEndpoints(world.endpoints))
    ctl, _ = world.controller(Static(1), endpoints=slow)
    base = world.fixed.tunnel.base if world.fixed.tunnel is not None else ""

    async def go() -> None:
        await ctl._tick()  # the first read of replica 0
        await ctl._tick()
        for _ in range(4):
            assert await asyncio.to_thread(ask, base) == 200
        slow.wait_s, ctl._ep_text = 1.0, None  # this tick has to write the file: 1 s
        await ctl._tick()

    asyncio.run(go())
    tick = events(ctl.log.records, "tick")[-1]
    assert tick["replicas"][0]["arrivals"] == 4
    assert 0 < tick["view"]["arrival_rate"] <= 4.0  # over the second and more that passed


def test_ticks_missed_while_one_was_held_up_are_dropped(world: World) -> None:
    """A tick that takes five periods is not followed by the five it made late, run back
    to back: each would measure a few milliseconds and add a rate of 0 to the history."""
    slow = SlowFile(LocalEndpoints(world.endpoints))
    ctl, _ = world.controller(Static(1), endpoints=slow)

    async def go() -> int:
        run = asyncio.create_task(ctl.run())
        await until(ctl, "tick", 2)
        slow.wait_s, ctl._ep_text = 1.0, None  # the next tick's write takes five periods
        await until(ctl, "endpoints", 2)
        await asyncio.sleep(1.0)
        ctl.request_stop()
        return await run

    assert asyncio.run(go()) == 0
    at = [t["rel"] for t in events(ctl.log.records, "tick")]
    gaps = [b - a for a, b in zip(at, at[1:])]
    late = max(range(len(gaps)), key=lambda k: gaps[k]) + 1  # the tick that was held up
    assert gaps[late - 1] >= 1.0 and len(at) > late + 2
    assert sum(late_s <= at[late] + 0.15 for late_s in at[late + 1:]) <= 1
    assert len(ctl.rates) <= len(at)  # at most one rate per tick, none made up


# ---------------------------------------------------------------- starts and stops that cross

class SlowStart(FakeCloud):
    """A start request that takes a moment to reach EC2, as `aws ec2 start-instances`."""

    def start(self, instance_id: str) -> None:
        time.sleep(1.0)
        super().start(instance_id)


def test_a_start_still_on_its_way_at_shutdown_is_waited_for_and_then_stopped(
        tmp_path: Path) -> None:
    """Ctrl-C (or the window's end) while a start request is in flight. A stop sent at
    once reaches a machine that is still stopped and is accepted; the start then lands,
    and the machine would run with nobody knowing."""
    w = World(tmp_path, ["i-a"], pending_s=0.3, stopping_s=0.2)
    w.fake.__class__ = SlowStart
    try:
        ctl, guard = w.controller(Static(2), boot_timeout_s=30.0)

        async def go() -> int:
            run = asyncio.create_task(ctl.run())
            await until(ctl, "decision")
            await asyncio.sleep(0.2)  # the start request is on its way
            ctl.request_stop()
            return await run

        code = asyncio.run(go())
        time.sleep(0.5)  # a start that landed late would show by now
        left = w.fake.state("i-a").state
    finally:
        w.close()
    assert code == 0 and left == "stopped" and guard.started == set()
    assert w.fake.calls == [("start", "i-a"), ("stop", "i-a")]  # the stop came second
    assert not events(ctl.log.records, "STILL_RUNNING")


class Behind(FakeCloud):
    """Reads that go on saying "stopped" for `lag_s` after a start request, whatever
    happened since (EC2's reads can lag its writes), while a stop is accepted at once."""

    lag_s = 1.0
    asked: dict[str, float] = {}

    def start(self, instance_id: str) -> None:
        super().start(instance_id)
        self.asked[instance_id] = time.monotonic()

    def really(self, instance_id: str) -> str:
        with self._lock:
            return self._get(instance_id).state

    def state(self, instance_id: str) -> Instance:
        at = self.asked.get(instance_id)
        if at is not None and time.monotonic() - at < self.lag_s:
            return Instance(instance_id, "stopped", None, "127.0.0.1")
        return super().state(instance_id)


def test_just_after_a_start_a_stopped_read_counts_only_after_a_stopping_one(
        tmp_path: Path) -> None:
    """A replica removed a moment after its start was accepted: EC2 accepts the stop,
    and its next reads still say "stopped", from before the start. Taken as the end,
    the replica would be logged removed and its machine given out again while it is
    in fact still stopping (or, with a stop that did nothing, starting)."""
    w = World(tmp_path, ["i-a"], pending_s=0.5, stopping_s=1.5)
    w.fake.__class__ = Behind
    assert isinstance(w.fake, Behind)
    fake = w.fake
    fake.asked = {}
    then: list[str] = []  # the machine's true state when `removed` was logged

    def removed(rec: list[dict[str, Any]]) -> bool:
        if events(rec, "removed") and not then:
            then.append(fake.really("i-a"))
        return bool(then)

    try:
        ctl, guard = w.controller(Once(), stop_retry_s=0.1, stop_again_s=0.3,
                                  start_grace_s=5.0)
        code = asyncio.run(run_until(ctl, removed))
    finally:
        w.close()
    assert code == 0 and then == ["stopped"]
    seen = [r["to"] for r in events(ctl.log.records, "ec2_state") if r["rel"] <= removed_at(ctl)]
    assert seen[-2:] == ["stopping", "stopped"]
    accepted = next(r for r in events(ctl.log.records, "ec2_call") if r["ok"])
    assert removed_at(ctl) - accepted["rel"] > 1.0  # not at the first read after the stop
    assert guard.started == set() and not events(ctl.log.records, "error")
