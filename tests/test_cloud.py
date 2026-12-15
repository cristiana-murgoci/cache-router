"""The cloud interface: the AWS CLI calls (against a fake `aws`), the guard, SSH commands."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.cloud import (AuthError, AwsCli, CapacityError, CloudError, Guard, Instance,
                               NotAllowed, Ssh, SshHost, SshTunnel, classify_error,
                               remote_launch)
from experiments.fake_cloud import FakeCloud

FAKE_AWS = """#!{python}
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_AWS_LOG"], "a") as f:
    f.write(json.dumps(args) + "\\n")
fail = os.environ.get("FAKE_AWS_FAIL")
if fail:
    print(fail, file=sys.stderr)
    sys.exit(254)
if args[1] == "describe-instances":
    print(json.dumps({{"state": "running", "public": "3.4.5.6", "private": "172.31.0.9"}}))
else:
    print("{{}}")
"""


@pytest.fixture
def fake_aws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[AwsCli, Path]:
    exe = tmp_path / "aws"
    exe.write_text(FAKE_AWS.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_AWS_LOG", str(log))
    monkeypatch.delenv("FAKE_AWS_FAIL", raising=False)
    return AwsCli(aws=str(exe), timeout_s=30), log


def calls(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_aws_cli_makes_the_three_calls_in_us_east_1(fake_aws: tuple[AwsCli, Path]) -> None:
    aws, log = fake_aws
    aws.start("i-1")
    aws.stop("i-1")
    assert aws.state("i-1") == Instance("i-1", "running", "3.4.5.6", "172.31.0.9")
    got = calls(log)
    assert [c[:2] for c in got] == [["ec2", "start-instances"], ["ec2", "stop-instances"],
                                    ["ec2", "describe-instances"]]
    for c in got:
        assert c[c.index("--instance-ids") + 1] == "i-1"
        assert c[c.index("--region") + 1] == "us-east-1"
        assert c[c.index("--output") + 1] == "json"


@pytest.mark.parametrize("message,kind", [
    ("An error occurred (InsufficientInstanceCapacity) when calling StartInstances", CapacityError),
    ("An error occurred (ExpiredToken) when calling the StartInstances operation", AuthError),
    ("Unable to locate credentials. You can configure credentials by running", AuthError),
    ("An error occurred (IncorrectInstanceState) when calling StopInstances", CloudError),
])
def test_aws_errors_are_classified(fake_aws: tuple[AwsCli, Path], monkeypatch: pytest.MonkeyPatch,
                                   message: str, kind: type[CloudError]) -> None:
    aws, _ = fake_aws
    monkeypatch.setenv("FAKE_AWS_FAIL", message)
    with pytest.raises(kind) as e:
        aws.start("i-1")
    assert type(e.value) is kind
    assert type(classify_error(message)) is kind


def test_guard_allow_list_cap_and_stop_all(tmp_path: Path) -> None:
    fake = FakeCloud(["i-a", "i-b", "i-router"], tmp_path)
    g = Guard(fake, ["i-a", "i-b"], max_running=1)
    for call in (g.start, g.stop, g.state):
        with pytest.raises(NotAllowed):
            call("i-router")
    assert fake.calls == []  # refused before reaching the cloud
    g.start("i-a")
    with pytest.raises(NotAllowed):
        g.start("i-b")  # the cap
    g.start("i-a")  # starting it again is not a second machine
    assert g.started == {"i-a"}
    assert g.stop_all() == {} and g.started == set()
    assert fake.calls == [("start", "i-a"), ("start", "i-a"), ("stop", "i-a")]
    g.start("i-b")  # room again


def test_guard_forgets_a_start_that_found_no_capacity(tmp_path: Path) -> None:
    fake = FakeCloud(["i-a"], tmp_path, fail_starts=1)
    g = Guard(fake, ["i-a"], max_running=1)
    with pytest.raises(CapacityError):
        g.start("i-a")
    assert g.started == set()
    g.start("i-a")
    assert g.started == {"i-a"}


def test_remote_launch_runs_the_launcher_then_follows_the_log() -> None:
    cmd = remote_launch("./start_vllm.sh --enable-prompt-tokens-details", 120)
    assert cmd.startswith("sudo shutdown -h +120 > /dev/null 2>&1; ")
    assert "./start_vllm.sh --enable-prompt-tokens-details || { cat ~/vllm.log; exit 8; }" in cmd
    assert cmd.endswith("exec tail -n +1 -F ~/vllm.log")
    assert "shutdown" not in remote_launch("./start_vllm.sh", 0)


def test_ssh_host_commands() -> None:
    ssh = Ssh(Path("/k"), known_hosts=Path("/kh"))
    a = ssh.argv("1.2.3.4")
    assert a[0] == "ssh" and a[-1] == "ubuntu@1.2.3.4"
    assert "BatchMode=yes" in a and "ControlMaster=no" in a and "UserKnownHostsFile=/kh" in a
    inst = Instance("i-1", "running", "3.4.5.6", "172.31.0.9")
    host = SshHost(ssh, poweroff_min=60)
    cmd = host.launch_command(inst)
    assert cmd[:-1] == ssh.argv("3.4.5.6") and "start_vllm.sh" in cmd[-1]
    assert host.endpoint(inst) == ("172.31.0.9", 8000)
    inside = SshHost(ssh, private=True)
    assert inside.launch_command(inst)[-2] == "ubuntu@172.31.0.9"
    with pytest.raises(CloudError):
        host.launch_command(Instance("i-1", "running", None, "172.31.0.9"))


def test_fake_cloud_states_follow_the_clock(tmp_path: Path) -> None:
    import time

    fake = FakeCloud(["i-a"], tmp_path, pending_s=0.05, stopping_s=0.05)
    assert fake.state("i-a").state == "stopped"
    fake.start("i-a")
    assert fake.state("i-a").state == "pending"
    time.sleep(0.08)
    st = fake.state("i-a")
    assert st.state == "running" and st.public_ip is not None
    fake.stop("i-a")
    assert fake.state("i-a").state == "stopping"
    time.sleep(0.08)
    assert fake.state("i-a").state == "stopped"
    with pytest.raises(CloudError):
        fake.state("i-nope")
    assert os.path.isdir(tmp_path)


def test_guard_marks_a_start_request_in_flight(tmp_path: Path) -> None:
    seen: list[set[str]] = []

    class Watched(FakeCloud):
        def start(self, instance_id: str) -> None:
            seen.append(set(g.starting))
            super().start(instance_id)

    g = Guard(Watched(["i-a"], tmp_path), ["i-a"], max_running=1)
    g.start("i-a")
    assert seen == [{"i-a"}] and g.starting == set()


def test_a_tunnel_reads_ssh_messages_so_ssh_never_blocks(tmp_path: Path) -> None:
    # ssh prints a line for every refused connection while vLLM is still starting.
    # Unread, those lines filled the pipe, ssh blocked, and the tunnel froze.
    done = tmp_path / "done"
    code = ("import pathlib, sys, time\n"
            "for i in range(50000):\n"
            "    sys.stderr.write(f'channel {i}: open failed: connect failed: refused\\n')\n"
            "sys.stderr.flush()\n"
            f"pathlib.Path({str(done)!r}).touch()\n"
            "time.sleep(60)\n")

    async def go() -> tuple[bool, list[str]]:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", code, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t = SshTunnel("http://127.0.0.1:1", proc)
        t.start_reading()
        loop = asyncio.get_running_loop()
        end = loop.time() + 20
        while not done.exists() and loop.time() < end:
            await asyncio.sleep(0.05)
        wrote_all = done.exists()
        await asyncio.wait_for(t.close(), 15)
        return wrote_all, list(t.messages)

    wrote_all, kept = asyncio.run(go())
    assert wrote_all  # never blocked on a full pipe
    assert len(kept) == 20 and kept[-1].startswith("channel 49999:")
