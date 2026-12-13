"""Shared test helpers: a fake `ssh` that runs commands on this computer."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

FAKE_SSH = """#!{python}
# A stand-in for ssh: runs the remote command here, in $HOME, without sudo.
import os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_SSH_LOG"], "a") as f:
    f.write(" ".join(args) + "\\n")
command = args[-1]
if "-N" in args or "shutdown" in command:
    sys.exit(97)  # no tunnels here, and never let a test power anything off
os.chdir(os.environ["HOME"])
os.execvp("sh", ["sh", "-c", command.replace("sudo ", "")])
"""


def executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def fake_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake `ssh` first on PATH and a fresh $HOME. Returns the file of ssh calls."""
    bin_dir, home = tmp_path / "bin", tmp_path / "home"
    bin_dir.mkdir()
    home.mkdir()
    executable(bin_dir / "ssh", FAKE_SSH.format(python=sys.executable))
    log = tmp_path / "ssh_calls.txt"
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(home))
    return log


