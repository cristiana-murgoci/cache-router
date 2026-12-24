"""How the experiments reach EC2 machines: start, stop, look, and SSH.

`Cloud` is the three calls the autoscaler (experiments/controller.py) and the
boot timer (experiments/boot_timer.py) make. `AwsCli` makes them with the AWS
command-line tool, so it uses whatever sign-in the shell has;
experiments/fake_cloud.py makes them against fake machines on this computer.
`Guard` wraps either one. It refuses any call on an instance outside an
allow-list, refuses to have more than `max_running` machines started at once,
and remembers what it started, so that everything can be stopped on exit.

`Host` is how a running machine is used: wait until SSH answers, run the vLLM
launcher, and reach vLLM's HTTP port. `SshHost` does it with ssh. From a
laptop, the security group lets only SSH in, so the HTTP port is reached
through an SSH tunnel; from inside the VPC (`private=True`) it is reached
directly.
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

REGION = "us-east-1"
VLLM_PORT = 8000


@dataclass(frozen=True)
class Instance:
    """What EC2 says about one machine."""

    id: str
    state: str  # pending, running, stopping, stopped, shutting-down, terminated
    public_ip: str | None = None
    private_ip: str | None = None


class CloudError(RuntimeError):
    """A cloud call failed."""


class CapacityError(CloudError):
    """AWS has no capacity for this machine now; trying again later may work."""


class AuthError(CloudError):
    """The AWS sign-in is missing or expired, or may not do this. Not worth retrying."""


class NotAllowed(CloudError):
    """The guard refused the call."""


class Cloud(Protocol):
    def start(self, instance_id: str) -> None: ...

    def stop(self, instance_id: str) -> None: ...

    def state(self, instance_id: str) -> Instance: ...


# Same patterns as classify() in experiments/llmd/gpu_night.sh, plus a few more.
_AUTH = ("expired", "reauthenticate", "ExpiredToken", "AuthFailure", "locate credentials",
         "UnauthorizedOperation", "InvalidClientTokenId", "SSO")


def classify_error(message: str) -> CloudError:
    """The error to raise for the AWS CLI's error output."""
    if "InsufficientInstanceCapacity" in message:
        return CapacityError(message)
    if any(p in message for p in _AUTH):
        return AuthError(message)
    return CloudError(message)


@dataclass
class AwsCli:
    """The real cloud: the `aws ec2` command-line tool."""

    region: str = REGION
    aws: str = "aws"
    timeout_s: float = 90.0

    def _call(self, *args: str) -> str:
        argv = [self.aws, "ec2", *args, "--region", self.region, "--output", "json"]
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout_s)
        except subprocess.TimeoutExpired as e:
            raise CloudError(f"aws ec2 {args[0]}: no answer in {self.timeout_s:.0f} s") from e
        except OSError as e:
            raise CloudError(f"cannot run {self.aws}: {e}") from e
        if p.returncode != 0:
            raise classify_error((p.stderr or p.stdout).strip() or f"exit code {p.returncode}")
        return p.stdout

    def start(self, instance_id: str) -> None:
        self._call("start-instances", "--instance-ids", instance_id)

    def stop(self, instance_id: str) -> None:
        self._call("stop-instances", "--instance-ids", instance_id)

    def state(self, instance_id: str) -> Instance:
        out = self._call("describe-instances", "--instance-ids", instance_id, "--query",
                         "Reservations[0].Instances[0].{state: State.Name, "
                         "public: PublicIpAddress, private: PrivateIpAddress}")
        try:
            d = json.loads(out)
            return Instance(instance_id, str(d["state"]), d.get("public") or None,
                            d.get("private") or None)
        except (ValueError, KeyError, TypeError) as e:
            raise CloudError(f"unexpected describe-instances output: {out[:200]!r}") from e


class Guard:
    """A Cloud that touches only allowed instances and caps how many it has started."""

    def __init__(self, inner: Cloud, allow: Iterable[str], max_running: int) -> None:
        if max_running < 0:
            raise ValueError("max_running must be >= 0")
        self.inner = inner
        self.allow = frozenset(allow)
        self.max_running = max_running
        self.started: set[str] = set()  # started here and not stopped since
        self.starting: set[str] = set()  # a start request is in flight
        # when each machine's last start request that EC2 may have accepted came back
        # (time.monotonic): for a moment after it, EC2's reads can still say "stopped"
        self.start_at: dict[str, float] = {}

    def _check(self, instance_id: str) -> None:
        if instance_id not in self.allow:
            raise NotAllowed(f"{instance_id} is not in the allow-list")

    def start(self, instance_id: str) -> None:
        self._check(instance_id)
        if instance_id not in self.started and len(self.started) >= self.max_running:
            raise NotAllowed(f"{len(self.started)} machines already started "
                             f"(the cap is {self.max_running})")
        # Recorded before the call: if the call times out, the machine may be starting.
        self.started.add(instance_id)
        self.starting.add(instance_id)
        refused = False
        try:
            self.inner.start(instance_id)
        except (CapacityError, AuthError):
            self.started.discard(instance_id)  # it certainly did not start
            refused = True
            raise
        finally:
            if not refused:
                self.start_at[instance_id] = time.monotonic()
            self.starting.discard(instance_id)

    def stop(self, instance_id: str) -> None:
        self._check(instance_id)
        self.inner.stop(instance_id)
        self.started.discard(instance_id)

    def state(self, instance_id: str) -> Instance:
        self._check(instance_id)
        return self.inner.state(instance_id)

    def stop_all(self, tries: int = 3, pause_s: float = 2.0) -> dict[str, str]:
        """Stop every machine started here. Returns those that could not be stopped."""
        failed: dict[str, str] = {}
        for instance_id in sorted(self.started):
            for attempt in range(tries):
                try:
                    self.stop(instance_id)
                    failed.pop(instance_id, None)
                    break
                except CloudError as e:
                    failed[instance_id] = str(e)
                    if isinstance(e, AuthError):
                        break
                    if attempt + 1 < tries:
                        time.sleep(pause_s)
        return failed


class Tunnel(Protocol):
    """HTTP access to one replica's vLLM port."""

    @property
    def base(self) -> str: ...

    async def close(self) -> None: ...


class Host(Protocol):
    """How a machine that EC2 reports running is used."""

    async def reachable(self, inst: Instance) -> bool:
        """True once SSH answers."""
        ...

    async def open(self, inst: Instance) -> Tunnel:
        """HTTP access to the machine's vLLM port (it may not be listening yet)."""
        ...

    def launch_command(self, inst: Instance) -> list[str]:
        """A local command that starts vLLM on the machine, then prints its log until
        killed. Killing the command leaves vLLM running (coldstart.measure kills it)."""
        ...

    def endpoint(self, inst: Instance) -> tuple[str, int]:
        """Address and port the router (llm-d's EPP) uses for this replica."""
        ...

    async def power_off(self, inst: Instance) -> bool:
        """Tell the machine itself to power off, for when the cloud refuses to stop it
        (an expired sign-in). True if it is known to have taken the order."""
        ...


@dataclass
class DirectTunnel:
    """No tunnel needed: the port is reachable as it is."""

    base: str

    async def close(self) -> None:
        return None


@dataclass
class SshTunnel:
    """`ssh -N -L`: a local port forwarded to the machine's vLLM port.

    ssh's messages are read as they come and only the last few are kept. Left
    unread, they fill the pipe (ssh prints a line for each refused connection while
    vLLM is still starting), ssh then blocks writing them and stops forwarding, and
    wait() never returns because the pipe is never read to its end.
    """

    base: str
    proc: asyncio.subprocess.Process
    messages: deque[str] = field(default_factory=lambda: deque(maxlen=20))
    reader: asyncio.Task[None] | None = None

    def start_reading(self) -> None:
        if self.reader is None and self.proc.stderr is not None:
            self.reader = asyncio.ensure_future(self._read(self.proc.stderr))

    async def _read(self, stream: asyncio.StreamReader) -> None:
        while chunk := await stream.read(4096):
            self.messages.extend(line for line in chunk.decode(errors="replace").splitlines()
                                 if line.strip())

    async def close(self) -> None:
        if self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 5.0)
            except TimeoutError:
                self.proc.kill()
                try:
                    await asyncio.wait_for(self.proc.wait(), 5.0)
                except TimeoutError:
                    pass  # killed; never hold the caller up
        if self.reader is not None:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _port_open(port: int) -> bool:
    try:
        _, w = await asyncio.open_connection("127.0.0.1", port)
    except OSError:
        return False
    w.close()
    try:
        await w.wait_closed()
    except OSError:
        pass
    return True


@dataclass
class Ssh:
    """ssh with the options the experiments use. Never multiplexed: a tunnel opened
    through a shared connection would outlive the process that asked for it."""

    key: Path
    user: str = "ubuntu"
    known_hosts: Path | None = None
    connect_timeout_s: int = 10

    def argv(self, host: str, *, connect_timeout_s: int | None = None) -> list[str]:
        a = ["ssh", "-i", str(self.key), "-o", "BatchMode=yes",
             "-o", "StrictHostKeyChecking=accept-new",
             "-o", f"ConnectTimeout={connect_timeout_s or self.connect_timeout_s}",
             "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
             "-o", "ControlMaster=no", "-o", "ControlPath=none"]
        if self.known_hosts is not None:
            a += ["-o", f"UserKnownHostsFile={self.known_hosts}"]
        return a + [f"{self.user}@{host}"]

    async def run(self, host: str, command: str, *, stdin: bytes | None = None,
                  timeout_s: float = 120.0, connect_timeout_s: int | None = None
                  ) -> tuple[int, str]:
        """Run `command` on `host`: (exit code, output). 255 means ssh itself failed."""
        proc = await asyncio.create_subprocess_exec(
            *self.argv(host, connect_timeout_s=connect_timeout_s), command,
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            out, _ = await asyncio.wait_for(proc.communicate(stdin), timeout_s)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return 124, f"no answer in {timeout_s:.0f} s"
        return int(proc.returncode or 0), out.decode(errors="replace")

    async def tunnel(self, host: str, remote_port: int, timeout_s: float = 30.0) -> SshTunnel:
        local = free_port()
        argv = self.argv(host)
        argv[1:1] = ["-N", "-o", "ExitOnForwardFailure=yes", "-o", "LogLevel=ERROR",
                     "-L", f"127.0.0.1:{local}:127.0.0.1:{remote_port}"]
        proc = await asyncio.create_subprocess_exec(
            *argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE)
        t = SshTunnel(f"http://127.0.0.1:{local}", proc)
        t.start_reading()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        try:
            while loop.time() < deadline:
                if proc.returncode is not None:
                    if t.reader is not None:
                        await asyncio.wait({t.reader}, timeout=2.0)
                    raise CloudError(f"ssh tunnel to {host} failed: {' | '.join(t.messages)}")
                if await _port_open(local):
                    return t
                await asyncio.sleep(0.2)
            raise CloudError(f"ssh tunnel to {host}: not up after {timeout_s:.0f} s")
        except BaseException:  # failed or cancelled: leave no ssh process behind
            await t.close()
            raise


def remote_launch(launcher: str, poweroff_min: int) -> str:
    """The shell command run on a machine to start vLLM and then print its log.

    `launcher` is experiments/llmd/start_vllm.sh as copied to the machine's home: it
    starts vLLM in tmux, writing ~/vllm.log, and returns. If it refuses to start
    (exit 8: no FlashInfer kernels), its reason is printed and the command fails.
    With `poweroff_min` > 0 the machine first schedules its own power-off, so it
    stops even if the computer that started it goes away.
    """
    deadman = f"sudo shutdown -h +{poweroff_min} > /dev/null 2>&1; " if poweroff_min > 0 else ""
    return (f"{deadman}{launcher} || {{ cat ~/vllm.log; exit 8; }}; "
            "exec tail -n +1 -F ~/vllm.log")


@dataclass
class SshHost:
    """Real machines, used through ssh."""

    ssh: Ssh
    launcher: str = "./start_vllm.sh"
    poweroff_min: int = 300
    private: bool = False  # run from inside the VPC: SSH and HTTP to private addresses
    port: int = VLLM_PORT

    def address(self, inst: Instance) -> str:
        a = inst.private_ip if self.private else inst.public_ip
        if not a:
            raise CloudError(f"{inst.id} has no {'private' if self.private else 'public'} "
                             "address")
        return a

    async def reachable(self, inst: Instance) -> bool:
        rc, _ = await self.ssh.run(self.address(inst), "true", timeout_s=15.0,
                                   connect_timeout_s=3)
        return rc == 0

    async def open(self, inst: Instance, tries: int = 4, pause_s: float = 5.0) -> Tunnel:
        """Arm the machine's power-off backstop, then open the tunnel to vLLM.

        The backstop comes first, so that a start that fails after this point can
        never leave a machine running unattended (for example when the AWS sign-in
        has expired and it cannot be stopped). Both steps are tried several times:
        right after a boot, sshd can stop answering for a few seconds after it
        first did (seen on 13 Dec 2026)."""
        if self.private:
            return DirectTunnel(f"http://{self.address(inst)}:{self.port}")
        addr = self.address(inst)
        if self.poweroff_min > 0:
            armed = f"sudo shutdown -h +{self.poweroff_min} > /dev/null 2>&1"
            for i in range(tries):
                rc, _ = await self.ssh.run(addr, armed, timeout_s=30.0, connect_timeout_s=10)
                if rc == 0:
                    break
                if i < tries - 1:
                    await asyncio.sleep(pause_s)
        last: CloudError | None = None
        for i in range(tries):
            try:
                return await self.ssh.tunnel(addr, self.port)
            except CloudError as e:
                last = e
                if i < tries - 1:
                    await asyncio.sleep(pause_s)
        assert last is not None
        raise last

    def launch_command(self, inst: Instance) -> list[str]:
        return self.ssh.argv(self.address(inst)) + [remote_launch(self.launcher,
                                                                  self.poweroff_min)]

    def endpoint(self, inst: Instance) -> tuple[str, int]:
        if not inst.private_ip:
            raise CloudError(f"{inst.id} has no private address")
        return inst.private_ip, self.port

    async def power_off(self, inst: Instance, tries: int = 3, pause_s: float = 5.0) -> bool:
        """`sudo shutdown -h now` over SSH, tried a few times as in `open`. The machines'
        shutdown behaviour is "stop", so this stops the instance without an AWS call.
        True if ssh reported success. A session that the shutdown itself cut reports
        none, so False does not prove that the machine is still up."""
        addr = self.address(inst)
        for i in range(tries):
            rc, _ = await self.ssh.run(addr, "sudo shutdown -h now", timeout_s=30.0,
                                       connect_timeout_s=10)
            if rc == 0:
                return True
            if i < tries - 1:
                await asyncio.sleep(pause_s)
        return False
