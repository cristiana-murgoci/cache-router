"""The real autoscaler, against fake machines and mock replicas: no AWS call."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from experiments.boot_timer import healthy
from experiments.cloud import DirectTunnel, Guard, Instance, Ssh
from experiments.controller import (Controller, Endpoint, EventLog, LocalEndpoints,
                                    RemoteEndpoints, Replica, Sample, Settings, main,
                                    parse_endpoints, parse_metrics, read_log, render_endpoints,
                                    running_seconds, summarize, tick_stats)
from experiments.fake_cloud import MOCK_MODEL, FakeCloud, FakeHost
from sim.fleet import ACTIVE, STARTING, Autoscaler, FleetConfig, Static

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
                   **settings: Any) -> tuple[Controller, Guard]:
        guard = Guard(self.fake, self.pool_ids, max_instances)
        pool = [Replica(f"vllm-{k}", i) for k, i in enumerate(self.pool_ids, 1)]
        n = 1 + min(max_instances, len(pool))
        cfg = FleetConfig(initial_replicas=1, min_replicas=1, max_replicas=n, startup_s=1.0,
                          tick_s=settings.get("period_s", 0.2))
        s = Settings(model=MOCK_MODEL, period_s=0.2, boot_poll_s=0.05, ec2_poll_s=0.5,
                     drain_grace_s=0.1, drain_poll_s=0.05, start_retry_s=0.05,
                     exit_wait_s=10.0)
        for k, v in settings.items():
            setattr(s, k, v)
        log = EventLog(self.log_path)
        return Controller(guard, host or self.host, scaler, cfg, [self.fixed], pool,
                          LocalEndpoints(self.endpoints), log, s), guard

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
    code = main(["--dry-run", "--quiet", "--log", str(log_path), "--period", "0.25",
                 "--dry-load", "1:2,5:20,6:1"])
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
    from experiments.cloud import AuthError

    class Expired(FakeCloud):
        def start(self, instance_id: str) -> None:
            raise AuthError("ExpiredToken (fake)")

    world.fake.__class__ = Expired
    ctl, guard = world.controller(Static(2), duration_s=5.0)
    assert asyncio.run(ctl.run()) == 4
    assert "ExpiredToken" in events(ctl.log.records, "fatal")[0]["message"]
    assert guard.started == set() and world.fake.state("i-a").state == "stopped"
