"""Real boots and brand-new machines, from the EC2 start request to the first token.

Reads what experiments/llmd/gpu_night.sh writes:

    results/boot_gpu/NAME.ec2.json    laptop-side times: start request, EC2 "running", SSH up
    results/boot_gpu/NAME.json        coldstart.py's timing of the vLLM start on that machine
    results/boot_gpu/NAME.download.json   (if any) the helper that downloaded the weights
    results/coldstart3/gpu0/breakdown3/*.json   CPU-side fixes and other models,
                                                page cache dropped

and writes results/boot_gpu/summary.md. Both clocks are NTP-synchronised, so a
remote launch time can be subtracted from a laptop time.

    python3 -m experiments.analyze_boot
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from experiments.analyze_coldstart import STAGES, cut, reported

ROOT = Path(__file__).resolve().parent.parent
BOOTS = ROOT / "results" / "boot_gpu"
CPUFIX = ROOT / "results" / "coldstart3"

# condition -> what it is
BOOT_CONDITIONS: dict[str, str] = {
    "stock_ebs": "Stock vLLM, model on the network disk (EBS)",
    "shipped_ebs": "Shipped compile caches, model on EBS",
    "shipped_nvmedl": "Shipped caches; vLLM downloads the model to the empty local NVMe",
    "shipped_nvmedl_prefetch": "Shipped caches; a helper downloads the model from launch",
    "best_fresh": "Shipped caches, helper download, text-only, Python files read ahead",
    "ami_lazy": "New machine from an image, disk loaded lazily from S3",
    "ami_initrate": "New machine from an image, volume initialization at 300 MiB/s",
    "ami_fsr": "New machine from an image, Fast Snapshot Restore",
}
CPUFIX_CONDITIONS: dict[str, str] = {
    "best": "Shipped caches, model on NVMe read in the background",
    "best_textonly": "+ text-only (--language-model-only)",
    "best_textonly_pyprefetch": "+ Python files read ahead",
    "shipped_cold_textonly": "Shipped caches, model on EBS, text-only",
}


@dataclass
class Boot:
    name: str
    condition: str
    to_running: float  # start request -> EC2 says running
    to_ssh: float  # start request -> SSH answers
    to_launch: float  # start request -> vLLM launched
    to_ready: float  # start request -> /health answers
    to_token: float  # start request -> first token of one request
    stages: list[float]  # vLLM's own stages, as in analyze_coldstart.STAGES
    download_s: float  # vLLM's own "time spent downloading weights", if any


def condition_of(name: str) -> str:
    head, _, tail = name.rpartition("_")
    return head if tail.isdigit() else name


def load_boots(folder: Path = BOOTS) -> list[Boot]:
    out = []
    for ec2_path in sorted(folder.glob("*.ec2.json")):
        name = ec2_path.name.removesuffix(".ec2.json")
        run_path = folder / f"{name}.json"
        if not run_path.exists():
            continue
        e = json.loads(ec2_path.read_text())
        r = json.loads(run_path.read_text())
        if r.get("ready_s") is None or r.get("launched_epoch") is None:
            continue
        t0 = float(e["start_call_epoch"])
        launched = float(r["launched_epoch"])
        log = [(float(t), str(line)) for t, line in r["log"]]
        out.append(Boot(
            name=name, condition=condition_of(name),
            to_running=float(e["running_epoch"]) - t0,
            to_ssh=float(e["ssh_epoch"]) - t0,
            to_launch=launched - t0,
            to_ready=launched + float(r["ready_s"]) - t0,
            to_token=launched + float(r["first_token_s"] or r["ready_s"]) - t0,
            stages=cut(log, float(r["ready_s"])),
            download_s=reported(log, r"Time spent downloading weights[^:]*:")))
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


def boot_table(boots: list[Boot]) -> str:
    by: dict[str, list[Boot]] = {}
    for b in boots:
        by.setdefault(b.condition, []).append(b)
    order = [c for c in BOOT_CONDITIONS if c in by] + sorted(c for c in by if c not in BOOT_CONDITIONS)
    rows = []
    for c in order:
        bs = by[c]
        rows.append([f"`{c}`", BOOT_CONDITIONS.get(c, c), str(len(bs)),
                     mean_sd([b.to_running for b in bs]), mean_sd([b.to_ssh for b in bs]),
                     mean_sd([b.to_launch for b in bs]), mean_sd([b.to_ready for b in bs]),
                     mean_sd([b.to_token for b in bs]),
                     mean_sd([b.download_s for b in bs if b.download_s > 0])])
    return table(["condition", "what it is", "runs", "EC2 running (s)", "SSH up (s)",
                  "vLLM launched (s)", "healthy (s)", "first token (s)", "vLLM download (s)"], rows)


def stage_table(names: dict[str, str], runs: dict[str, list[list[float]]]) -> str:
    rows = []
    for c, label in names.items():
        if c not in runs:
            continue
        per = list(zip(*runs[c]))
        rows.append([f"`{c}`", label, str(len(runs[c]))] + [f"{statistics.mean(s):.1f}" for s in per]
                    + [f"{sum(statistics.mean(s) for s in per):.1f}"])
    return table(["condition", "what it is", "runs", *[s for s, _ in STAGES], "total"], rows)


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


def main() -> None:
    boots = load_boots()
    parts = ["# Real boots: from the EC2 start request to the first token", "",
             "Produced by `python3 -m experiments.analyze_boot`. Times are seconds after the "
             "start (or launch) request, mean ± sd over runs.", "", boot_table(boots), "",
             "## vLLM's own stages in those starts (mean seconds)", "",
             stage_table(BOOT_CONDITIONS, {c: [b.stages for b in boots if b.condition == c]
                                           for c in {b.condition for b in boots}}), ""]
    cpufix = load_cpufix()
    if cpufix:
        parts += ["## CPU-side fixes (page cache dropped, gpu0; mean seconds per stage)", "",
                  stage_table(CPUFIX_CONDITIONS, cpufix), ""]
    models = {c: v for c, v in cpufix.items() if c not in CPUFIX_CONDITIONS}
    if models:
        names = {c: c.replace("_", " ") for c in sorted(models)}
        parts += ["## Other models (model on NVMe; stock = no compile caches; mean seconds per stage)", "",
                  stage_table(names, models), ""]
    out = BOOTS / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    print(out.read_text())


if __name__ == "__main__":
    main()
