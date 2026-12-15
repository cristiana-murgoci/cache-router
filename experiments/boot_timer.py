"""Time a machine start, from the start request to the first token.

    python3 -m experiments.boot_timer --instance i-00ec1466bdb66e095 \
        --allow i-00ec1466bdb66e095 --name stock_ebs_1 --out-dir results/boot_gpu
    python3 -m experiments.boot_timer --dry-run --name fake_1 --out-dir /tmp/boot

The stopped machine is started, and each milestone is timed in seconds after
the start request (or after the autoscaler's decision, when the controller
passes one):

    start_ok       EC2 accepted the start request (after retries for capacity)
    running        EC2 reports the instance running
    ssh            SSH answers
    launched       the vLLM launcher (start_vllm.sh) is run over SSH
    vllm:<stage>   each stage coldstart.parse finds in vLLM's log
    healthy        /health answers 200
    added          (controller only) the replica is in llm-d's endpoints file
    first_token    the first token of one request arrives

One SSH command runs the launcher and then prints ~/vllm.log as it grows. That
command is what coldstart.measure launches, so measure times the log lines,
polls /health and times one first token, exactly as it does for a local
server; the HTTP port is reached through an SSH tunnel, because the security
group lets only SSH in. Log lines are timed when they reach this computer, a
few milliseconds after vLLM writes them.

Files written in --out-dir, NAME being --name:

    NAME.ec2.json   start request, EC2 running, SSH up (epoch seconds)
    NAME.json       coldstart.measure's Timing, with the full timed vLLM log
    NAME.boot.json  all the milestones above

The first two are the files experiments/analyze_boot.py reads. The machine is
stopped again at the end, and on Ctrl-C, unless --keep-running is given.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from experiments.cloud import (REGION, AuthError, AwsCli, CapacityError, Cloud, CloudError,
                               Guard, Host, Instance, Ssh, SshHost, Tunnel)
from experiments.coldstart import Timing, measure

MODEL = "Qwen/Qwen3.5-9B"

Note = Callable[[str, dict[str, object]], None]  # (what happened, details)
OnHealthy = Callable[[Instance, Tunnel], Awaitable[None]]


@dataclass
class BootTiming:
    instance_id: str
    t0_epoch: float  # the decision to start, or the start request
    start_call_epoch: float | None = None  # first start request
    start_ok_epoch: float | None = None  # the request EC2 accepted
    start_tries: int = 0
    running_epoch: float | None = None
    ssh_epoch: float | None = None
    healthy_epoch: float | None = None  # /health answered (seen by the watcher)
    added_epoch: float | None = None  # the on_healthy callback returned
    public_ip: str | None = None
    private_ip: str | None = None
    error: str | None = None
    vllm: Timing | None = None

    def milestones(self) -> dict[str, float]:
        """Seconds after t0 of everything observed, in time order."""
        at: dict[str, float] = {}

        def put(name: str, epoch: float | None) -> None:
            if epoch is not None:
                at[name] = round(epoch - self.t0_epoch, 3)

        put("start_call", self.start_call_epoch)
        put("start_ok", self.start_ok_epoch)
        put("running", self.running_epoch)
        put("ssh", self.ssh_epoch)
        v = self.vllm
        launched = v.launched_epoch if v is not None else None
        if v is not None and launched is not None:
            put("launched", launched)
            for name, s in v.markers.items():
                put(f"vllm:{name}", launched + s)
        # Two observers poll /health: coldstart.measure and the watcher (which then adds
        # the replica). The server was healthy from the first time either saw it, so
        # "added" can never come before "healthy".
        healthy = self.healthy_epoch
        if v is not None and launched is not None and v.ready_s is not None:
            seen = launched + v.ready_s
            healthy = seen if healthy is None else min(healthy, seen)
        put("healthy", healthy)
        put("added", self.added_epoch)
        if v is not None and launched is not None and v.first_token_s is not None:
            put("first_token", launched + v.first_token_s)
        return dict(sorted(at.items(), key=lambda kv: kv[1]))

    def ec2_record(self, name: str) -> dict[str, object]:
        """What experiments/analyze_boot.py reads from NAME.ec2.json."""
        return {"name": name, "start_call_epoch": self.start_call_epoch,
                "start_ok_epoch": self.start_ok_epoch, "start_tries": self.start_tries,
                "running_epoch": self.running_epoch, "ssh_epoch": self.ssh_epoch,
                "decided_epoch": self.t0_epoch, "instance": self.instance_id}

    def record(self, name: str) -> dict[str, object]:
        """Everything but the full vLLM log."""
        v = self.vllm
        return {"name": name, "instance": self.instance_id, "t0_epoch": self.t0_epoch,
                "milestones": self.milestones(), "start_tries": self.start_tries,
                "public_ip": self.public_ip, "private_ip": self.private_ip,
                "error": self.error,
                "vllm_reported": v.reported if v is not None else [],
                "vllm_exit_code": v.exit_code if v is not None else None,
                "first_request_s": v.first_request_s if v is not None else None}

    def write(self, out_dir: Path, name: str) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{name}.ec2.json").write_text(json.dumps(self.ec2_record(name)) + "\n")
        (out_dir / f"{name}.boot.json").write_text(json.dumps(self.record(name), indent=1))
        if self.vllm is not None:
            (out_dir / f"{name}.json").write_text(json.dumps(asdict(self.vllm), indent=1))


def healthy(base: str, timeout_s: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=timeout_s) as r:
            return bool(r.status == 200)
    except (urllib.error.URLError, OSError, ValueError):
        return False


async def wait_state(cloud: Cloud, instance_id: str, want: str, *, timeout_s: float,
                     poll_s: float = 1.0, observe: Callable[[Instance], None] | None = None,
                     ok_on_the_way: Sequence[str] = (), grace_s: float = 0.0,
                     ok_in_grace: Sequence[str] = ()) -> Instance:
    """Poll until EC2 reports `want`. Raises CloudError on timeout or on a state that
    is neither `want` nor in `ok_on_the_way` (nor, during the first `grace_s` seconds,
    in `ok_in_grace`)."""
    loop = asyncio.get_running_loop()
    began = loop.time()
    deadline = began + timeout_s
    while True:
        inst = await asyncio.to_thread(cloud.state, instance_id)
        if observe is not None:
            observe(inst)
        if inst.state == want:
            return inst
        in_grace = inst.state in ok_in_grace and loop.time() - began < grace_s
        if inst.state not in ok_on_the_way and not in_grace:
            raise CloudError(f"{instance_id} is {inst.state}, waiting for {want}")
        if loop.time() >= deadline:
            raise CloudError(f"{instance_id} still {inst.state} after {timeout_s:.0f} s")
        await asyncio.sleep(poll_s)


async def time_boot(cloud: Cloud, host: Host, instance_id: str, *, model: str = MODEL,
                    decided_epoch: float | None = None, poll_s: float = 1.0,
                    start_retry_s: float = 30.0, start_tries: int = 40,
                    start_grace_s: float = 20.0, running_timeout_s: float = 600.0, ssh_timeout_s: float = 600.0,
                    vllm_timeout_s: float = 1800.0,
                    observe: Callable[[Instance], None] | None = None,
                    note: Note | None = None, on_healthy: OnHealthy | None = None,
                    keep_open: bool = False) -> tuple[BootTiming, Tunnel | None]:
    """Start a stopped machine and time it until vLLM serves a first token.

    `observe` sees every EC2 state read, `note` every milestone as it happens.
    `on_healthy` is awaited as soon as /health answers, while coldstart.measure is
    still timing the first token (the controller adds the replica to llm-d there).
    With `keep_open`, a successful boot returns its open tunnel; otherwise the
    tunnel is closed and None is returned. An AuthError is raised; any other
    failure ends the boot with `error` set. The machine is never stopped here.
    """
    t = BootTiming(instance_id, decided_epoch if decided_epoch is not None else time.time())

    def mark(what: str, **details: object) -> None:
        if note is not None:
            note(what, details)

    # 1-2. Start, trying again while AWS has no capacity, until EC2 says running (and
    # the machine has its addresses). AWS can accept a start and then put the machine
    # back to stopped when it finds no capacity: that counts as one more failed try.
    while True:
        while True:
            t.start_tries += 1
            if t.start_call_epoch is None:
                t.start_call_epoch = time.time()
            try:
                await asyncio.to_thread(cloud.start, instance_id)
                break
            except AuthError:
                raise
            except CapacityError as e:
                mark("no_capacity", tries=t.start_tries, message=str(e)[:300])
                if t.start_tries >= start_tries:
                    t.error = f"no capacity after {t.start_tries} tries"
                    return t, None
                await asyncio.sleep(start_retry_s)
            except CloudError as e:
                t.error = f"start failed: {e}"
                return t, None
        t.start_ok_epoch = time.time()
        mark("start_ok", tries=t.start_tries)
        try:
            # EC2's reads can lag its writes: just after an accepted start, a read can
            # still say "stopped" while the machine is already pending. So "stopped"
            # counts as on the way for start_grace_s; only after that is it a start
            # that AWS undid.
            inst = await wait_state(cloud, instance_id, "running", timeout_s=running_timeout_s,
                                    poll_s=poll_s, observe=observe, ok_on_the_way=("pending",),
                                    grace_s=start_grace_s, ok_in_grace=("stopped",))
            break
        except AuthError:
            raise
        except CloudError as e:
            try:
                now = await asyncio.to_thread(cloud.state, instance_id)
            except AuthError:
                raise
            except CloudError:
                now = None
            if now is None or now.state != "stopped" or t.start_tries >= start_tries:
                t.error = str(e)
                return t, None
            if observe is not None:
                observe(now)
            mark("no_capacity", tries=t.start_tries,
                 message="the start was accepted, then the machine went back to stopped")
            await asyncio.sleep(start_retry_s)
    try:
        t.running_epoch = time.time()
        for _ in range(10):
            if inst.public_ip or not inst.private_ip:
                break
            await asyncio.sleep(poll_s)
            inst = await asyncio.to_thread(cloud.state, instance_id)
    except AuthError:
        raise
    except CloudError as e:
        t.error = str(e)
        return t, None
    t.public_ip, t.private_ip = inst.public_ip, inst.private_ip
    mark("running", public_ip=inst.public_ip, private_ip=inst.private_ip)

    # 3. SSH.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + ssh_timeout_s
    try:
        while not await host.reachable(inst):
            if loop.time() >= deadline:
                t.error = f"no SSH after {ssh_timeout_s:.0f} s"
                return t, None
            await asyncio.sleep(poll_s)
    except CloudError as e:
        t.error = str(e)
        return t, None
    t.ssh_epoch = time.time()
    mark("ssh")

    # 4. Launcher and log through coldstart.measure; meanwhile, watch /health.
    try:
        tunnel = await host.open(inst)
    except CloudError as e:
        t.error = str(e)
        return t, None
    ok = False
    try:
        measuring = asyncio.ensure_future(asyncio.to_thread(
            measure, host.launch_command(inst), tunnel.base, model, timeout_s=vllm_timeout_s))
        mark("launched")
        while not measuring.done():
            if await asyncio.to_thread(healthy, tunnel.base):
                await _healthy(t, inst, tunnel, on_healthy, mark)
                break
            await asyncio.wait({measuring}, timeout=0.25)
        timing = await measuring
        t.vllm = timing
        if t.healthy_epoch is None and timing.ready_s is not None:
            await _healthy(t, inst, tunnel, on_healthy, mark)  # measure saw it first
        if t.healthy_epoch is None:
            tail = " | ".join(line for _, line in timing.log[-3:])
            t.error = (f"vLLM never answered /health (launch command exit code "
                       f"{timing.exit_code}): {tail[:300]}")
        else:
            ok = True
            mark("first_token" if timing.first_token_s is not None else "no_first_token",
                 first_request_s=timing.first_request_s)
    finally:
        if not (ok and keep_open):
            await tunnel.close()
    return t, (tunnel if ok and keep_open else None)


async def _healthy(t: BootTiming, inst: Instance, tunnel: Tunnel, on_healthy: OnHealthy | None,
                   mark: Callable[..., None]) -> None:
    t.healthy_epoch = time.time()
    mark("healthy")
    if on_healthy is not None:
        await on_healthy(inst, tunnel)
        t.added_epoch = time.time()


# ---------------------------------------------------------------- command line

async def _run(cloud: Guard, host: Host, a: argparse.Namespace) -> int:
    seen: dict[str, str] = {}

    def observe(inst: Instance) -> None:
        if seen.get(inst.id) != inst.state:
            print(f"{time.strftime('%H:%M:%S')}  EC2 {inst.id}: {inst.state}", flush=True)
            seen[inst.id] = inst.state

    def note(what: str, details: dict[str, object]) -> None:
        print(f"{time.strftime('%H:%M:%S')}  {what} {details or ''}", flush=True)

    first = await asyncio.to_thread(cloud.state, a.instance)
    observe(first)
    if first.state == "stopping":
        await wait_state(cloud, a.instance, "stopped", timeout_s=600, observe=observe,
                         ok_on_the_way=("stopping",))
    elif first.state != "stopped":
        print(f"{a.instance} is {first.state}; it must be stopped to time a start",
              file=sys.stderr)
        return 2
    t: BootTiming | None = None
    try:
        t, _ = await time_boot(cloud, host, a.instance, model=a.model, observe=observe,
                               note=note, vllm_timeout_s=a.timeout,
                               start_retry_s=a.start_retry)
    finally:
        if not a.keep_running:
            failed = await asyncio.to_thread(cloud.stop_all)
            if failed:
                print(f"COULD NOT STOP {failed}; stop it by hand", file=sys.stderr)
            else:
                try:
                    await wait_state(cloud, a.instance, "stopped", timeout_s=600,
                                     observe=observe, ok_on_the_way=("stopping", "pending",
                                                                     "running"))
                except CloudError as e:
                    print(f"after the stop request: {e}", file=sys.stderr)
        if t is not None:
            t.write(a.out_dir, a.name)
    for name, s in t.milestones().items():
        print(f"{s:9.2f} s  {name}")
    if t.error:
        print(f"error: {t.error}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    if sys.version_info < (3, 11):
        raise SystemExit("needs Python 3.11 or later")
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--instance", help="EC2 instance id of the (stopped) machine to start")
    p.add_argument("--allow", default="",
                   help="comma-separated instance ids this tool may start or stop")
    p.add_argument("--name", required=True, help="run name; the output files are NAME.*")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--launcher", default="./start_vllm.sh",
                   help="command run in the machine's home to start vLLM in the background")
    p.add_argument("--poweroff-min", type=int, default=120,
                   help="the machine powers itself off after this many minutes (0: never)")
    p.add_argument("--key", type=Path, default=Path("~/.ssh/cs2430-sim").expanduser())
    p.add_argument("--user", default="ubuntu")
    p.add_argument("--known-hosts", type=Path,
                   default=Path(os.environ["KNOWN_HOSTS"]) if os.environ.get("KNOWN_HOSTS")
                   else None)
    p.add_argument("--private", action="store_true",
                   help="run from inside the VPC: SSH and HTTP to private addresses")
    p.add_argument("--region", default=REGION)
    p.add_argument("--timeout", type=float, default=1800.0,
                   help="seconds from the launch until vLLM must answer /health")
    p.add_argument("--start-retry", type=float, default=30.0,
                   help="seconds between start requests while AWS has no capacity")
    p.add_argument("--keep-running", action="store_true", help="do not stop the machine after")
    p.add_argument("--dry-run", action="store_true",
                   help="a fake machine and a mock vLLM on this computer; no AWS call")
    a = p.parse_args(argv)

    if a.dry_run:
        from experiments.fake_cloud import MOCK_MODEL, FakeCloud, FakeHost

        a.instance = a.instance or "i-fake-boot"
        a.model = MOCK_MODEL
        with tempfile.TemporaryDirectory() as tmp:
            fake = FakeCloud([a.instance], Path(tmp), pending_s=0.5, stopping_s=0.5)
            try:
                return asyncio.run(_run(Guard(fake, [a.instance], 1),
                                        FakeHost(fake, ssh_s=0.3, delay_s=0.5), a))
            finally:
                fake.close()
    if not a.instance:
        p.error("--instance is required (or --dry-run)")
    allow = {i for i in a.allow.split(",") if i}
    if a.instance not in allow:
        p.error(f"--instance {a.instance} is not in --allow")
    host = SshHost(Ssh(a.key, a.user, a.known_hosts), launcher=a.launcher,
                   poweroff_min=a.poweroff_min, private=a.private)
    return asyncio.run(_run(Guard(AwsCli(a.region), allow, 1), host, a))


if __name__ == "__main__":
    raise SystemExit(main())
