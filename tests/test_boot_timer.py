"""The boot timer, against fake machines: the fake host, and the real SSH host with a fake ssh."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from experiments.analyze_boot import load_boots
from experiments.boot_timer import BootTiming, main, time_boot
from experiments.cloud import Guard, Instance, Ssh, SshHost, Tunnel, free_port
from experiments.fake_cloud import MOCK_MODEL, REPO, FakeCloud, FakeHost
from tests.conftest import executable


def order(t: BootTiming) -> list[str]:
    return list(t.milestones())


def test_a_boot_is_timed_from_the_start_request_to_the_first_token(tmp_path: Path) -> None:
    fake = FakeCloud(["i-a"], tmp_path / "w", pending_s=0.2, fail_starts=1)
    host = FakeHost(fake, ssh_s=0.1, delay_s=0.3)
    seen: list[str] = []
    notes: list[str] = []
    calls: list[str] = []

    async def on_healthy(inst: Instance, tunnel: Tunnel) -> None:
        calls.append(tunnel.base)

    async def go() -> tuple[BootTiming, Tunnel | None]:
        return await time_boot(fake, host, "i-a", model=MOCK_MODEL, poll_s=0.05,
                               start_retry_s=0.05, observe=lambda i: seen.append(i.state),
                               note=lambda what, d: notes.append(what), on_healthy=on_healthy)

    try:
        t, tunnel = asyncio.run(go())
    finally:
        fake.close()
    assert t.error is None and tunnel is None  # closed: keep_open was not asked for
    assert t.start_tries == 2 and "no_capacity" in notes  # retried after "no capacity"
    m = t.milestones()
    names = order(t)
    for a, b in [("start_call", "running"), ("running", "ssh"), ("ssh", "launched"),
                 ("launched", "vllm:weights_loaded"), ("vllm:weights_loaded", "healthy"),
                 ("healthy", "first_token")]:
        assert names.index(a) < names.index(b), (a, b, m)
    assert m["start_call"] == 0.0 and m["running"] >= 0.2
    assert {"vllm:weights_load_started", "vllm:graph_capture_done", "vllm:http_ready"} <= set(m)
    assert m["added"] >= m["healthy"]
    assert len(calls) == 1 and seen[0] == "pending" and seen[-1] == "running"
    assert notes[:2] == ["no_capacity", "start_ok"] and "first_token" in notes

    t.write(tmp_path / "out", "fake_1")
    boots = load_boots(tmp_path / "out")  # the files analyze_boot reads
    assert len(boots) == 1
    boot = boots[0]
    assert 0 < boot.to_running < boot.to_ssh <= boot.to_launch < boot.to_ready < boot.to_token
    rec = json.loads((tmp_path / "out" / "fake_1.boot.json").read_text())
    assert rec["milestones"] == m and rec["error"] is None


def test_a_boot_that_never_serves_reports_an_error(tmp_path: Path) -> None:
    fake = FakeCloud(["i-a"], tmp_path, pending_s=0.05)

    class Broken(FakeHost):
        def launch_command(self, inst: Instance) -> list[str]:
            return ["sh", "-c", "echo 'start_vllm: FlashInfer cannot build its kernels'; exit 8"]

    try:
        t, tunnel = asyncio.run(time_boot(fake, Broken(fake, ssh_s=0.0), "i-a",
                                          model=MOCK_MODEL, poll_s=0.05))
    finally:
        fake.close()
    assert tunnel is None and t.error is not None
    assert "exit code 8" in t.error and "FlashInfer" in t.error
    assert "healthy" not in t.milestones() and "ssh" in t.milestones()


def test_command_line_dry_run_starts_and_stops_a_fake_machine(tmp_path: Path) -> None:
    assert main(["--dry-run", "--name", "dry_1", "--out-dir", str(tmp_path)]) == 0
    rec = json.loads((tmp_path / "dry_1.boot.json").read_text())
    assert rec["error"] is None and "first_token" in rec["milestones"]
    assert len(load_boots(tmp_path)) == 1


FAKE_START_VLLM = """#!/bin/sh
# What start_vllm.sh does, with a mock replica instead of vLLM in tmux.
echo "env: fake" > "$HOME/vllm.log"
nohup env PYTHONPATH={repo} {python} -m experiments.fake_cloud replica --port {port} \\
  --delay 0.3 >> "$HOME/vllm.log" 2>&1 < /dev/null &
echo $! > {pidfile}
"""


def test_the_ssh_host_launches_vllm_and_follows_its_log(tmp_path: Path, fake_ssh: Path) -> None:
    fake = FakeCloud(["i-a"], tmp_path / "w", pending_s=0.1)
    port = free_port()
    executable(tmp_path / "home" / "start_vllm.sh",
               FAKE_START_VLLM.format(repo=REPO, python=sys.executable, port=port,
                                      pidfile=fake.pidfile("i-a")))
    host = SshHost(Ssh(tmp_path / "key"), poweroff_min=0, private=True, port=port)
    try:
        t, _ = asyncio.run(time_boot(Guard(fake, ["i-a"], 1), host, "i-a", model=MOCK_MODEL,
                                     poll_s=0.05))
    finally:
        fake.close()
    assert t.error is None, t.error
    m = t.milestones()
    assert m["ssh"] <= m["launched"] < m["vllm:weights_loaded"] < m["healthy"] < m["first_token"]
    assert t.vllm is not None and t.vllm.log[0][1] == "env: fake"  # the log, from its first line
    ssh_calls = fake_ssh.read_text().splitlines()
    assert any(c.endswith("ubuntu@127.0.0.1 true") for c in ssh_calls)
    assert any("./start_vllm.sh || { cat ~/vllm.log; exit 8; }" in c for c in ssh_calls)


def test_a_start_that_aws_accepts_and_then_undoes_is_tried_again(tmp_path: Path) -> None:
    fake = FakeCloud(["i-a"], tmp_path / "w", pending_s=0.1, bounce_starts=1)
    host = FakeHost(fake, ssh_s=0.05, delay_s=0.1)
    notes: list[str] = []

    async def go() -> tuple[BootTiming, Tunnel | None]:
        return await time_boot(fake, host, "i-a", model=MOCK_MODEL, poll_s=0.05,
                               start_retry_s=0.05, start_grace_s=0.2,
                               note=lambda what, d: notes.append(what))

    try:
        t, _ = asyncio.run(go())
    finally:
        fake.close()
    assert t.error is None and t.start_tries == 2
    assert notes[:3] == ["start_ok", "no_capacity", "start_ok"]
    assert [what for what, _ in fake.calls].count("start") == 2


def test_a_late_read_that_still_says_stopped_does_not_end_the_boot(tmp_path: Path) -> None:
    # EC2 accepted the start, but its first read still says "stopped" (as in
    # threshold_stock_2 on 14 Dec, where the controller then stopped the machine).
    fake = FakeCloud(["i-a"], tmp_path / "w", pending_s=0.3, stale_reads=1)
    host = FakeHost(fake, ssh_s=0.05, delay_s=0.1)
    notes: list[str] = []

    async def go() -> tuple[BootTiming, Tunnel | None]:
        return await time_boot(fake, host, "i-a", model=MOCK_MODEL, poll_s=0.05,
                               start_retry_s=0.05, start_grace_s=2.0,
                               note=lambda what, d: notes.append(what))

    try:
        t, _ = asyncio.run(go())
    finally:
        fake.close()
    assert t.error is None and t.start_tries == 1
    assert "no_capacity" not in notes and "first_token" in notes
    assert [what for what, _ in fake.calls] == ["start"]
