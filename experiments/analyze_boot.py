"""Real boots and brand-new machines, from the accepted EC2 start request to the first token.

Reads what experiments/llmd/gpu_night.sh writes:

    results/boot_gpu/NAME.ec2.json    laptop-side times: first and accepted start request,
                                      EC2 "running", SSH up
    results/boot_gpu/NAME.json        coldstart.py's timing of the vLLM start on that machine
    results/boot_gpu/NAME.download.json   (if any) the helper that downloaded the weights
    results/boot_gpu/port_X.*         the shipped L40S compile caches on another GPU:
                                      port_X.json starts with them, port_X_stock.json is the
                                      same machine after clearing them, port_X.rebuilt.txt
                                      lists the cache files the first start wrote
    results/boot_gpu/failed_14dec/    a first A10G attempt that never became healthy
    results/coldstart3/gpu0/breakdown3/*.json   CPU-side fixes and other models,
                                                page cache dropped

and writes results/boot_gpu/summary.md. Both clocks are NTP-synchronised, so a
remote launch time can be subtracted from a laptop time.

    python3 -m experiments.analyze_boot

With `size`, it instead compares the CPU side of a start across machine sizes
and writes results/size/summary.md. It reads the same cold-start breakdown
(experiments/coldstart_breakdown.sh) run on larger machines,

    results/size/<instance type>/**/*.json   e.g. results/size/g6e.2xlarge/breakdown/

against the g6e.xlarge runs already in results/coldstart2 and results/coldstart3.

    python3 -m experiments.analyze_boot size
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from experiments.analyze_coldstart import ANCHORS, COLD, CONDITIONS, STAGES, cut, reported

ROOT = Path(__file__).resolve().parent.parent
BOOTS = ROOT / "results" / "boot_gpu"
FAILED = BOOTS / "failed_14dec"
CPUFIX = ROOT / "results" / "coldstart3"

# condition -> what it is, in the order of the table
BOOT_CONDITIONS: dict[str, str] = {
    "stock_ebs": "Stock vLLM, model on the network disk (EBS)",
    "shipped_ebs": "Shipped compile caches, model on EBS",
    "shipped_nvmedl": "Shipped caches; vLLM downloads the model to the empty local NVMe",
    "shipped_nvmedl_prefetch": "Shipped caches; a helper downloads the model from launch",
    "best_fresh": "Shipped caches, helper download, text-only, Python files read ahead",
    "best_ebs": "Shipped caches, text-only, Python files then weights read ahead from EBS "
                "(as start_best.sh)",
    "ami_lazy": "New machine from an image, disk loaded lazily from S3",
    "ami_initrate": "New machine from an image, volume initialization at 300 MiB/s",
    "ami_fsr": "New machine from an image, Fast Snapshot Restore",
    "stock_ebsfast": "Side experiment: as stock_ebs, disk throughput raised",
    "best_ebsfast": "Side experiment: as best_ebs, disk throughput raised",
}
# A side experiment, not part of the report's table: drawn last and marked.
SIDE_EXPERIMENT = {"stock_ebsfast", "best_ebsfast"}
# The rows of the report's boot table (report/final.tex, tab:boot) and their condition.
REPORT_ROWS: list[tuple[str, str]] = [
    ("Stopped machine, stock, EBS", "stock_ebs"),
    ("  shipped caches", "shipped_ebs"),
    ("  + download to NVMe by vLLM", "shipped_nvmedl"),
    ("  + download helper from launch", "shipped_nvmedl_prefetch"),
    ("  + text-only, Python read ahead", "best_fresh"),
    ("New machine, image, lazy disk", "ami_lazy"),
    ("  init. rate 300 MiB/s", "ami_initrate"),
    ("  Fast Snapshot Restore", "ami_fsr"),
]
CPUFIX_CONDITIONS: dict[str, str] = {
    "best": "Shipped caches, model on NVMe read in the background",
    "best_textonly": "+ text-only (--language-model-only)",
    "best_textonly_pyprefetch": "+ Python files read ahead",
    "shipped_cold_textonly": "Shipped caches, model on EBS, text-only",
}
# Other models: run-name suffix -> what the start had (experiments/coldstart_breakdown.sh models)
MODEL_KINDS: dict[str, str] = {
    "stock_cold": "no compile caches, page cache dropped",
    "native_cold": "own compile caches, page cache dropped",
    "native_warm": "own compile caches, files in memory",
}
# Starts in breakdown3 that are neither a CPU-side fix nor another model.
PROBES: dict[str, str] = {"filelist_probe": "the start used to list the files a start reads"}
# Runs on other GPUs to see if the L40S compile caches carry over. They answer a
# different question, so they stay out of the boot table.
PORT_PREFIX = "port_"
GPU_OF: dict[str, str] = {"g6e.xlarge": "L40S", "g6.xlarge": "L4", "g5.xlarge": "A10G"}


@dataclass
class Boot:
    # Times count from the start (or launch) request that EC2 accepted. Refused requests
    # before it (no capacity, quota) depend on AWS's luck, not on the boot condition: they
    # are kept apart in accept_wait.
    name: str
    condition: str
    to_running: float  # accepted request -> EC2 says running
    to_ssh: float  # accepted request -> SSH answers
    to_launch: float  # accepted request -> vLLM launched
    to_ready: float  # accepted request -> /health answers
    to_token: float  # accepted request -> first token of one request
    stages: list[float]  # vLLM's own stages, as in analyze_coldstart.STAGES
    download_s: float  # vLLM's own "time spent downloading weights", if any
    accept_wait: float = 0.0  # first request -> the accepted one (0 if there was no retry record)
    tries: int = 1  # start (or launch) requests sent, the accepted one included
    disk_mbps: float | None = None  # provisioned disk throughput, if recorded


def condition_of(name: str) -> str:
    head, _, tail = name.rpartition("_")
    return head if tail.isdigit() else name


def is_port(name: str) -> bool:
    return name.startswith(PORT_PREFIX)


def load_boots(folder: Path = BOOTS, include_ports: bool = False) -> list[Boot]:
    out = []
    for ec2_path in sorted(folder.glob("*.ec2.json")):
        name = ec2_path.name.removesuffix(".ec2.json")
        run_path = folder / f"{name}.json"
        if not run_path.exists() or (is_port(name) and not include_ports):
            continue
        e = json.loads(ec2_path.read_text())
        r = json.loads(run_path.read_text())
        if r.get("ready_s") is None or r.get("launched_epoch") is None:
            continue
        call = float(e["start_call_epoch"])
        t0 = float(e.get("start_ok_epoch") or call)
        launched = float(r["launched_epoch"])
        log = [(float(t), str(line)) for t, line in r["log"]]
        disk = e.get("disk_mbps")
        out.append(Boot(
            name=name, condition=condition_of(name),
            to_running=float(e["running_epoch"]) - t0,
            to_ssh=float(e["ssh_epoch"]) - t0,
            to_launch=launched - t0,
            to_ready=launched + float(r["ready_s"]) - t0,
            to_token=launched + float(r["first_token_s"] or r["ready_s"]) - t0,
            stages=cut(log, float(r["ready_s"])),
            download_s=reported(log, r"Time spent downloading weights[^:]*:"),
            accept_wait=t0 - call,
            tries=int(e.get("start_tries") or 1),
            disk_mbps=float(disk) if disk is not None else None))
    return out


def mean_sd(xs: list[float]) -> str:
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:.1f}"
    return f"{statistics.mean(xs):.1f} ± {statistics.stdev(xs):.1f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def by_condition(boots: list[Boot]) -> dict[str, list[Boot]]:
    by: dict[str, list[Boot]] = {}
    for b in boots:
        by.setdefault(b.condition, []).append(b)
    return by


def boot_order(conditions: set[str]) -> list[str]:
    """Known conditions in table order, then unknown ones, side experiments last."""
    main = [c for c in BOOT_CONDITIONS if c in conditions and c not in SIDE_EXPERIMENT]
    other = sorted(c for c in conditions if c not in BOOT_CONDITIONS)
    side = [c for c in BOOT_CONDITIONS if c in conditions and c in SIDE_EXPERIMENT]
    return main + other + side


def disks(bs: list[Boot]) -> str:
    vals = sorted({b.disk_mbps for b in bs if b.disk_mbps is not None})
    return ", ".join(f"{v:g}" for v in vals) or "-"


def boot_table(boots: list[Boot]) -> str:
    by = by_condition(boots)
    rows = []
    for c in boot_order(set(by)):
        bs = by[c]
        rows.append([f"`{c}`", BOOT_CONDITIONS.get(c, c), str(len(bs)), disks(bs),
                     mean_sd([b.to_running for b in bs]), mean_sd([b.to_ssh for b in bs]),
                     mean_sd([b.to_launch for b in bs]), mean_sd([b.to_ready for b in bs]),
                     mean_sd([b.to_token for b in bs]),
                     mean_sd([b.download_s for b in bs if b.download_s > 0]),
                     mean_sd([b.accept_wait for b in bs])])
    return table(["condition", "what it is", "runs", "disk (MiB/s)", "EC2 running (s)",
                  "SSH up (s)", "vLLM launched (s)", "healthy (s)", "first token (s)",
                  "vLLM download (s)", "AWS accept wait (s), not included"], rows)


def report_table(boots: list[Boot]) -> str:
    """The rows of the report's boot table, in its order, with its columns."""
    by = by_condition(boots)
    rows = []
    for label, c in REPORT_ROWS:
        bs = by.get(c, [])
        rows.append([label.strip(), f"`{c}`", str(len(bs)),
                     mean_sd([b.to_ssh for b in bs]), mean_sd([b.to_ready for b in bs]),
                     mean_sd([b.to_token for b in bs])])
    return table(["row", "condition", "runs", "SSH (s)", "healthy (s)", "1st token (s)"], rows)


def retry_note(boots: list[Boot]) -> str:
    """Which runs needed more than one start (or launch) request."""
    lines = []
    for b in boots:
        if b.tries > 1:
            where = " (other GPUs, not in the boot table)" if is_port(b.name) else ""
            lines.append(f"- `{b.name}`{where}: {b.tries} requests, {b.accept_wait:.1f} s from "
                         "the first to the one EC2 accepted.")
    if not lines:
        lines.append("- No run needed a second request.")
    once = [b.accept_wait for b in boots if b.tries <= 1]
    if once:
        lines.append(f"- Every other run ({len(once)}) was accepted at the first request; its "
                     f"accept wait ({min(once):.1f} to {max(once):.1f} s) is the time the start "
                     "call itself took to return.")
    return "\n".join(lines)


def download_note(folder: Path = BOOTS) -> str:
    """The helper that downloads the model to the empty NVMe: seconds and rate."""
    by: dict[str, list[tuple[float, float]]] = {}
    for path in sorted(folder.glob("*.download.json")):
        d = json.loads(path.read_text())
        name = path.name.removesuffix(".download.json")
        by.setdefault(condition_of(name), []).append((float(d["seconds"]), float(d["bytes"])))
    lines = []
    for c, xs in by.items():
        gb = statistics.mean(b for _, b in xs) / 1e9
        lines.append(f"- `{c}`: {len(xs)} download{'s' if len(xs) > 1 else ''} of {gb:.2f} GB in "
                     f"{mean_sd([s for s, _ in xs])} s, "
                     f"{mean_sd([b / s / 1e6 for s, b in xs])} MB/s.")
    return "\n".join(lines)


def stage_table(names: dict[str, str], runs: dict[str, list[list[float]]]) -> str:
    rows = []
    for c, label in names.items():
        if not runs.get(c):
            continue
        per = list(zip(*runs[c]))
        cpu = [sum(r[:3]) for r in runs[c]]  # the three stages before the weights start loading
        rows.append([f"`{c}`", label, str(len(runs[c]))] + [f"{statistics.mean(s):.1f}" for s in per]
                    + [mean_sd(cpu), mean_sd([sum(r) for r in runs[c]])])
    return table(["condition", "what it is", "runs", *[s for s, _ in STAGES],
                  "CPU side: until weights load", "total"], rows)


def load_cpufix(folder: Path = CPUFIX) -> dict[str, list[list[float]]]:
    runs: dict[str, list[list[float]]] = {}
    for path in sorted(folder.glob("gpu*/breakdown3/*.json")):
        if path.name.count(".") > 1:  # NAME.prefetch.json and other helpers
            continue
        d = json.loads(path.read_text())
        if d.get("ready_s") is None:
            continue
        log = [(float(t), str(line)) for t, line in d["log"]]
        runs.setdefault(condition_of(path.stem), []).append(cut(log, float(d["ready_s"])))
    return runs


def load_commands(folder: Path = CPUFIX) -> dict[str, list[str]]:
    """condition -> the vLLM command of its first run."""
    out: dict[str, list[str]] = {}
    for path in sorted(folder.glob("gpu*/breakdown3/*.json")):
        if path.name.count(".") > 1:
            continue
        d = json.loads(path.read_text())
        out.setdefault(condition_of(path.stem), [str(a) for a in d.get("command") or []])
    return out


def model_kind(condition: str) -> tuple[str, str] | None:
    """('qwen3-8b', 'stock_cold') for 'qwen3-8b_stock_cold', None if it is not a model run."""
    for kind in MODEL_KINDS:
        if condition.endswith("_" + kind):
            return condition.removesuffix("_" + kind), kind
    return None


def option(command: list[str], flag: str) -> str | None:
    return command[command.index(flag) + 1] if flag in command[:-1] else None


def model_names(conditions: list[str], commands: dict[str, list[str]]) -> dict[str, str]:
    """Labels for the other-model table, grouped by model, kinds in MODEL_KINDS order."""
    order = list(MODEL_KINDS)
    keyed = []
    for c in conditions:
        mk = model_kind(c)
        if mk is not None:
            keyed.append((mk[0], order.index(mk[1]), c))
    names = {}
    for _, i, c in sorted(keyed):
        cmd = commands.get(c, [])
        model = cmd[2] if len(cmd) > 2 else c
        maxlen = option(cmd, "--max-model-len")
        names[c] = f"{model}{f' (max len {maxlen})' if maxlen else ''}: {MODEL_KINDS[order[i]]}"
    return names


# ------------------------------------------------------------- other GPUs

@dataclass
class PortStart:
    """One vLLM start on another GPU."""
    file: str
    healthy: bool  # /health answered
    answered: bool  # one request got its first token
    ready_s: float | None  # launch -> healthy
    init_engine_s: float | None  # vLLM's "init engine (profile, create kv cache, warmup model) took"
    weights_s: float | None  # vLLM's "Loading weights took"
    flags: str  # vLLM's options, without the model and port
    error: str  # the first "...Error: ..." line, if the start failed


@dataclass
class PortCase:
    """The shipped L40S caches on another GPU: a start with them, then one without."""
    name: str  # port_g6, or failed_14dec/port_g5
    gpu: str  # "L4 (g6.xlarge)"
    tries: int  # launch requests, the accepted one included
    shipped: PortStart | None  # with the L40S caches from the image
    cleared: PortStart | None  # same machine, caches cleared, page cache dropped
    rebuilt: dict[str, int] | None  # cache directory -> files the first start wrote
    triton_entries: int  # Triton cache entries (one directory each) among them


ERROR_RX = re.compile(r"\b(\w*Error): (.*)")


def first_error(log: list[tuple[float, str]]) -> str:
    for _, line in log:
        m = ERROR_RX.search(line)
        if m:
            return f"{m.group(1)}: {m.group(2).split('. ')[0]}"
    return ""


def vllm_flags(command: list[str]) -> str:
    args, out, i = command[3:], [], 0  # after "vllm serve MODEL"
    while i < len(args):
        if args[i] == "--port":
            i += 2
            continue
        out.append(args[i])
        i += 1
    return " ".join(out)


def load_port_start(path: Path) -> PortStart:
    d = json.loads(path.read_text())
    log = [(float(t), str(line)) for t, line in d.get("log") or []]
    ready = d.get("ready_s")
    return PortStart(
        file=path.name, healthy=ready is not None, answered=d.get("first_token_s") is not None,
        ready_s=float(ready) if ready is not None else None,
        init_engine_s=reported(log, r"init engine[^)]*\) took") or None,
        weights_s=reported(log, r"Loading weights took") or None,
        flags=vllm_flags([str(a) for a in d.get("command") or []]),
        error="" if ready is not None else first_error(log))


def rebuilt_counts(path: Path) -> tuple[dict[str, int] | None, int]:
    """Files listed in a NAME.rebuilt.txt, counted by cache directory (the first two parts
    under the home directory, e.g. ~/.triton/cache), and the Triton cache entries among them."""
    if not path.exists():
        return None, 0
    by: dict[str, int] = {}
    entries: set[str] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        parts = PurePosixPath(line.strip()).parts
        i = next((k for k, p in enumerate(parts) if p.startswith(".")), None)
        if i is None:
            key = str(PurePosixPath(*parts[:-1]))
        else:
            key = "~/" + "/".join(parts[i:i + 2])
            if key == "~/.triton/cache" and len(parts) > i + 3:
                entries.add(parts[i + 2])
        by[key] = by.get(key, 0) + 1
    return by, len(entries)


def load_ports(folders: tuple[Path, ...] = (BOOTS, FAILED)) -> list[PortCase]:
    cases = []
    for k, folder in enumerate(folders):
        for ec2_path in sorted(folder.glob(f"{PORT_PREFIX}*.ec2.json")):
            name = ec2_path.name.removesuffix(".ec2.json")
            e = json.loads(ec2_path.read_text())
            itype = str(e.get("instance_type") or "?")
            # a start that failed is kept as NAME.failed.json
            run = next((p for p in (folder / f"{name}.json", folder / f"{name}.failed.json")
                        if p.exists()), None)
            stock = folder / f"{name}_stock.json"
            rebuilt, entries = rebuilt_counts(folder / f"{name}.rebuilt.txt")
            cases.append(PortCase(
                name=name if k == 0 else f"{folder.name}/{name}",
                gpu=f"{GPU_OF.get(itype, itype)} ({itype})",
                tries=int(e.get("start_tries") or 1),
                shipped=load_port_start(run) if run else None,
                cleared=load_port_start(stock) if stock.exists() else None,
                rebuilt=rebuilt, triton_entries=entries))
    return cases


def pair(a: PortStart | None, b: PortStart | None, field: str) -> str:
    def one(s: PortStart | None) -> str:
        if s is None:
            return "-"
        if field == "healthy":
            return ("yes" if s.answered else "yes, no first token") if s.healthy else "no"
        v = getattr(s, field)
        return "-" if v is None else f"{v:.1f}"
    return f"{one(a)} / {one(b)}"


def port_section(cases: list[PortCase]) -> str:
    rows = [[c.gpu, f"`{c.name}`", pair(c.shipped, c.cleared, "healthy"),
             pair(c.shipped, c.cleared, "init_engine_s"), pair(c.shipped, c.cleared, "weights_s"),
             pair(c.shipped, c.cleared, "ready_s")] for c in cases]
    parts = [table(["GPU", "run", "healthy", "init engine (s)", "load weights (s)",
                    "launch to healthy (s)"], rows), ""]
    for c in cases:
        if c.rebuilt is None:
            files = "not recorded"
        elif not c.rebuilt:
            files = "none"
        else:
            files = ", ".join(f"{d} {n}" + (f" ({c.triton_entries} Triton cache entries)"
                                            if d == "~/.triton/cache" else "")
                              for d, n in sorted(c.rebuilt.items()))
        line = f"- `{c.name}`, {c.gpu}: cache files written by the start with the L40S caches: {files}."
        starts = [s for s in (c.shipped, c.cleared) if s is not None]
        if len({s.flags for s in starts}) == 1:
            line += f" vLLM options of both starts: `{starts[0].flags}`."
        else:
            line += "".join(f" `{s.file}`: `{s.flags}`." for s in starts)
        line += "".join(f" `{s.file}` failed with `{s.error}`." for s in starts if s.error)
        parts.append(line)
    return "\n".join(parts)


# ------------------------------------------------------------- summary

def summary(boots_folder: Path = BOOTS, failed_folder: Path = FAILED,
            cpufix_folder: Path = CPUFIX) -> str:
    every = load_boots(boots_folder, include_ports=True)
    boots = [b for b in every if not is_port(b.name)]
    parts = ["# Real boots: from the accepted EC2 start request to the first token", "",
             "Produced by `python3 -m experiments.analyze_boot`. Times are seconds after the "
             "start (or launch) request that EC2 accepted, mean ± sd over runs. Requests EC2 "
             "refused before it are counted apart, in the last column. Rows marked \"Side "
             "experiment\" ran with the disk throughput raised (see the disk column, the "
             "provisioned throughput of the stopped machine's disk; not recorded for new "
             "machines); they are not part of the report's table. The runs on other GPUs "
             "(`port_*`) are in their own section below.", "", boot_table(boots), "",
             "## Runs with retries", "", retry_note(every), ""]
    dl = download_note(boots_folder)
    if dl:
        parts += ["## Model download to the empty local NVMe (the helper)", "", dl, ""]
    parts += ["## For the report's boot table (seconds after the accepted request)", "",
              report_table(boots), "",
              "## vLLM's own stages in those starts (mean seconds)", "",
              stage_table({c: BOOT_CONDITIONS.get(c, c) for c in boot_order({b.condition for b in boots})},
                          {c: [b.stages for b in boots if b.condition == c]
                           for c in {b.condition for b in boots}}), ""]
    ports = load_ports((boots_folder, failed_folder))
    if ports:
        parts += ["## Other GPUs: the shipped L40S compile caches", "",
                  "Each machine is new, launched from the same image. Each pair is \"with the "
                  "L40S caches from the image / same machine after clearing them\" (page cache "
                  "dropped before the second start). The two starts read a disk in different "
                  "states, so the time to compare is vLLM's \"init engine\" (profile, compile, "
                  "warm-up). \"yes\" under healthy means /health answered and one request got "
                  "its first token; the output itself was not checked.", "",
                  port_section(ports), ""]
    cpufix = load_cpufix(cpufix_folder)
    if cpufix:
        parts += ["## CPU-side fixes (page cache dropped, gpu0; mean seconds per stage)", "",
                  stage_table(CPUFIX_CONDITIONS, cpufix), ""]
    names = model_names(sorted(cpufix), load_commands(cpufix_folder))
    if names:
        parts += ["## Other models (one L40S, model on NVMe; mean seconds per stage)", "",
                  stage_table(names, cpufix), ""]
    left = sorted(c for c in cpufix if c not in CPUFIX_CONDITIONS and c not in names)
    if left:
        parts += ["Left out of both tables: " + "; ".join(
            f"`{c}`, {len(cpufix[c])} start{'s' if len(cpufix[c]) > 1 else ''}"
            + (f", {PROBES[c]}" if c in PROBES else "") for c in left) + ".", ""]
    return "\n".join(parts)


# ------------------------------------------------------------- machine size

SIZE = ROOT / "results" / "size"
COLDSTART2 = ROOT / "results" / "coldstart2"
BASE_TYPE = "g6e.xlarge"  # every other start in the report ran on this type
# vCPUs of each instance type, as AWS lists them.
VCPUS: dict[str, int] = {"g6e.xlarge": 4, "g6e.2xlarge": 8, "g6e.4xlarge": 16}
INSTANCE_TYPE = re.compile(r"^[a-z][a-z0-9-]*\.[a-z0-9]+$")
# The CPU side of a start, cut as in the report's CPU-side table: the first three
# stages of STAGES, with the engine process's own imports ending where it logs
# its configuration. (step, log line that ends it)
_ANCHOR = dict(ANCHORS)
CPU_STEPS: list[tuple[str, str]] = [
    ("API server: Python imports", _ANCHOR["banner"]),
    ("API server: config, tokenizer, processors", _ANCHOR["spawn"]),
    ("Engine process: Python imports", r"Initializing a V1 LLM engine"),
    ("Engine: CUDA context, model object", _ANCHOR["load"]),
]
# The report's three cold starts come first: stock, shipped caches, and the 78 s
# start (shipped caches, model on NVMe read in the background), which is named
# `best` in the cpufix runs and `shipped_cold_nvme_prefetch` in the rest runs.
SIZE_FIRST = ["stock_cold", "shipped_cold", "best", "shipped_cold_nvme_prefetch"]
SIZE_LABELS = {
    "best": "Shipped caches, model on NVMe read in the background (page cache emptied; "
            "`cpufix` runs)",
    "shipped_cold_nvme_prefetch": "The same start as `best` (`rest` runs)",
}


@dataclass
class SizeStart:
    """One timed `vllm serve` start on a machine of a given size."""
    itype: str
    condition: str
    path: Path
    steps: list[float]  # seconds per CPU_STEPS step
    stages: list[float]  # seconds per STAGES stage
    ready_s: float  # launch -> /health
    download_s: float  # vLLM's own "time spent downloading weights", if any


def cpu_steps(log: list[tuple[float, str]]) -> list[float]:
    """Seconds in each CPU_STEPS step. As in analyze_coldstart.cut, a line that never
    appears gives its step 0 s, and the time goes to the next step."""
    out, prev = [], 0.0
    for _, pattern in CPU_STEPS:
        rx = re.compile(pattern)
        t = next((t for t, line in log if rx.search(line)), -1.0)
        if t < prev:
            out.append(0.0)
            continue
        out.append(t - prev)
        prev = t
    return out


def load_size_starts(itype: str, files: Iterable[Path]) -> list[SizeStart]:
    out = []
    for path in files:
        if path.name.count(".") > 1:  # NAME.prefetch.json and other helpers
            continue
        if path.stem.startswith("size_"):
            # The timed launch itself (size_g6e_Nxlarge.json): measured while the disk was
            # still being filled, so not comparable with the breakdown's starts.
            continue
        d = json.loads(path.read_text())
        if not isinstance(d, dict) or d.get("ready_s") is None or "log" not in d:
            continue
        log = [(float(t), str(line)) for t, line in d["log"]]
        ready = float(d["ready_s"])
        out.append(SizeStart(itype, condition_of(path.stem), path, cpu_steps(log),
                             cut(log, ready), ready,
                             reported(log, r"Time spent downloading weights[^:]*:")))
    return out


def load_size(size_folder: Path = SIZE,
              baseline: Sequence[Path] = (COLDSTART2, CPUFIX)) -> dict[str, list[SizeStart]]:
    """instance type -> its starts: g6e.xlarge from the baseline folders, every other
    type from its own folder under size_folder."""
    files = [p for folder in baseline for p in sorted(folder.glob("gpu*/breakdown*/*.json"))]
    by = {BASE_TYPE: load_size_starts(BASE_TYPE, files)}
    if size_folder.is_dir():
        # Only folders named like an instance type: an unfinished run set aside under
        # failed/ is not a machine type.
        for d in sorted(p for p in size_folder.iterdir()
                        if p.is_dir() and INSTANCE_TYPE.match(p.name)):
            by.setdefault(d.name, []).extend(load_size_starts(d.name, sorted(d.rglob("*.json"))))
    return by


def size_label(condition: str) -> str:
    if condition in SIZE_LABELS:
        return SIZE_LABELS[condition]
    if condition in CONDITIONS:
        text, group = CONDITIONS[condition]
        return f"{text} ({'page cache emptied' if group == COLD else 'in memory'})"
    if condition in CPUFIX_CONDITIONS:
        return f"{CPUFIX_CONDITIONS[condition]} (page cache emptied)"
    return condition


def size_order(conditions: set[str]) -> list[str]:
    known = [*SIZE_FIRST, *CONDITIONS, *CPUFIX_CONDITIONS, "plan_save"]
    first = list(dict.fromkeys(c for c in known if c in conditions))
    return first + sorted(conditions - set(first))


def _vcpus(itype: str) -> str:
    return str(VCPUS[itype]) if itype in VCPUS else "?"


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def size_summary(size_folder: Path = SIZE,
                 baseline: Sequence[Path] = (COLDSTART2, CPUFIX)) -> str:
    by = load_size(size_folder, baseline)
    types = sorted(by, key=lambda t: (VCPUS.get(t, 1 << 30), t))
    good = {t: [s for s in by[t] if s.download_s == 0 and s.condition not in PROBES]
            for t in types}
    larger = {s.condition for t in types if t != BASE_TYPE for s in good[t]}
    conds = size_order(larger | {c for t in types for s in good[t]
                                 if (c := s.condition) in SIZE_FIRST})

    def runs(t: str, c: str) -> list[SizeStart]:
        return [s for s in good[t] if s.condition == c]

    def pivot(value: str) -> str:
        rows = []
        for c in conds:
            cells = []
            for t in types:
                rs = runs(t, c)
                xs = [sum(s.steps) if value == "cpu" else s.ready_s for s in rs]
                cells.append(f"{mean_sd(xs)} ({len(xs)})" if xs else "-")
            rows.append([f"`{c}`", size_label(c), *cells])
        return table(["condition", "what it is",
                      *(f"{_vcpus(t)} vCPUs ({t})" for t in types)], rows)

    steps = []
    for c in conds:
        for t in types:
            rs = runs(t, c)
            if not rs:
                continue
            steps.append([f"`{c}`", _vcpus(t), t, str(len(rs)),
                          *(f"{statistics.mean(s.steps[i] for s in rs):.1f}"
                            for i in range(len(CPU_STEPS))),
                          mean_sd([sum(s.steps) for s in rs]),
                          *(f"{statistics.mean(s.stages[i] for s in rs):.1f}"
                            for i in range(3, len(STAGES))),
                          mean_sd([s.ready_s for s in rs])])

    parts = ["# CPU-side start-up by machine size", "",
             "Produced by `python3 -m experiments.analyze_boot size`. Each start is one "
             "`vllm serve` timed by experiments/coldstart_breakdown.sh (vLLM 0.34, "
             "Qwen3.5-9B, one L40S), cut at the same log lines as the report's stage and "
             "CPU-side tables. Seconds from launch, mean ± sd over starts, the number of "
             f"starts in brackets. {VCPUS[BASE_TYPE]} vCPUs ({BASE_TYPE}) are the runs "
             "already in the report; the other sizes are from results/size/. vCPU counts "
             "are AWS's figures for each instance type.", ""]
    if not larger:
        parts += [f"No starts on other machine sizes in {_rel(size_folder)} yet; the tables "
                  f"show {BASE_TYPE} alone.", ""]
    parts += ["## CPU side: launch until the weights start loading", "", pivot("cpu"), "",
              "## Launch until /health answers", "", pivot("ready"), "",
              "## Each step (mean seconds)", "",
              "The four CPU-side steps add up to \"until weights load\"; the stages after it "
              "are as in results/coldstart2/summary.md.", "",
              table(["condition", "vCPUs", "instance type", "starts",
                     *(name for name, _ in CPU_STEPS), "until weights load",
                     *(name for name, _ in STAGES[3:]), "launch to healthy"], steps), "",
              "## Where the starts come from", ""]
    for t in types:
        shown = [s for s in good[t] if s.condition in conds]
        folders: dict[str, int] = {}
        for s in shown:
            key = _rel(s.path.parent)
            folders[key] = folders.get(key, 0) + 1
        where = ", ".join(f"{f} ({n})" for f, n in folders.items()) or "none shown"
        other = len(good[t]) - len(shown)
        parts.append(f"- {t} ({_vcpus(t)} vCPUs): {len(shown)} starts: {where}."
                     + (f" Left out: {other} start{'' if other == 1 else 's'} of conditions "
                        "not run on the other sizes." if other else ""))
    for t in types:
        for s in by[t]:
            if s.download_s > 0:
                parts.append(f"- Left out: `{_rel(s.path)}` downloaded the weights "
                             f"({s.download_s:.1f} s of its {s.ready_s:.1f} s), so it is not a "
                             "model-on-disk start.")
            elif s.condition in PROBES:
                parts.append(f"- Left out: `{_rel(s.path)}`, {PROBES[s.condition]}.")
    return "\n".join(parts) + "\n"

def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        out, text = BOOTS / "summary.md", summary()
    elif args == ["size"]:
        out, text = SIZE / "summary.md", size_summary()
    else:
        raise SystemExit("usage: python3 -m experiments.analyze_boot [size]")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(out.read_text())


if __name__ == "__main__":
    main()
