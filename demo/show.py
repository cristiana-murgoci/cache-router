"""Print the stored GPU results for the code-review demo. Reads results/ only; writes nothing.

    python3 -m demo.show stages      # cold starts, stock and best, stage by stage (Table 1)
    python3 -m demo.show timeline    # one real autoscaling run, event by event
    python3 -m demo.show events LOG  # the same for any controller log, e.g. a dry run
    python3 -m demo.show scaleout    # the real scale-outs: when replica 1 joined, and slow requests
    python3 -m demo.show autoscale   # one hour of real autoscaling: late requests by phase
    python3 -m demo.show same        # the five summaries behind the report's tables rebuild unchanged

demo/offline_demo.sh runs these in order, with the live steps (fake machines) in between.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def section(text: str, heading: str) -> str:
    """The markdown section that starts with `heading`, up to the next '## ' heading."""
    out: list[str] = []
    for line in text.splitlines():
        if out and line.startswith("## "):
            break
        if out or line.startswith(heading):
            out.append(line)
    return "\n".join(out).rstrip()


def stages() -> None:
    """The report's Table 1: mean seconds per stage over the cold starts of each condition
    (page cache emptied, model on disk, no download)."""
    from experiments import analyze_coldstart as cs

    runs = [r for r in cs.load() if r.downloaded_s == 0]
    stock = [r for r in runs if r.condition == "stock_cold"]
    best = [r for r in runs if r.condition == "shipped_cold_nvme_prefetch"]

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs)

    print(f"Mean of {len(stock)} stock and {len(best)} best starts on two L40S machines "
          f"(results/coldstart2; Table 1)\n")
    print(f"  {'stage':34} {'stock':>8} {'best':>8}")
    for k, (name, _) in enumerate(cs.STAGES):
        print(f"  {name:34} {mean([r.stages[k] for r in stock]):7.1f}s "
              f"{mean([r.stages[k] for r in best]):7.1f}s")
    print(f"  {'ready (vLLM answers /health)':34} {mean([r.ready_s for r in stock]):7.1f}s "
          f"{mean([r.ready_s for r in best]):7.1f}s")
    print("\n  best = compile caches shipped from another machine, model on the local NVMe disk,"
          "\n         read in the background from launch")


def events(path: Path, title: str, per: float = 60.0) -> None:
    """A controller log without the routine ticks, in minutes (per=60) or seconds (per=1)
    since control began. Addresses are left out on purpose."""
    records = [json.loads(line) for line in path.read_text().splitlines()]
    t0 = next((r["rel"] for r in records if r["event"] == "control_start"), 0.0)
    print(f"{title}\n")
    for r in records:
        event, minute = r["event"], (r["rel"] - t0) / per
        if event == "decision":
            print(f"{minute:6.2f}  decision: {r.get('action', '')} {r.get('replica', '')}")
        elif event == "ec2_state":
            print(f"{minute:6.2f}  EC2: {r.get('replica', r['instance'])} "
                  f"{r.get('from')} -> {r['to']}")
        elif event == "boot_done":
            marks = r.get("milestones", {})
            print(f"{minute:6.2f}  boot finished; seconds after the decision:")
            for key, label in (("running", "EC2 says running"), ("ssh", "SSH answers"),
                               ("launched", "vLLM launched"),
                               ("vllm:weights_loaded", "weights loaded"),
                               ("vllm:kv_cache_sized", "profile run and compilation done"),
                               ("healthy", "healthy"), ("first_token", "first token")):
                if isinstance(marks.get(key), (int, float)):
                    print(f"          {marks[key]:7.1f} s  {label}")
        elif event == "added":
            print(f"{minute:6.2f}  {r['replica']} added to llm-d, "
                  f"{r.get('after_s', 0):.1f} s after the decision")
        elif event == "removed":
            print(f"{minute:6.2f}  {r['replica']} removed ({r.get('why', '')})")
        elif event in ("control_start", "shutdown", "end"):
            print(f"{minute:6.2f}  {event}")
        elif event == "load":
            print(f"        requests: {r.get('ok', '?')} answered, {r.get('failed', '?')} failed, "
                  f"by replica {r.get('by_replica', {})}")


def timeline(name: str = "threshold_stock_1") -> None:
    path = RESULTS / "autoscale_1h" / f"{name}.jsonl"
    events(path, f"{path.relative_to(ROOT)}: threshold rule, stock start, run 1 of 2 "
                 f"(minutes since control began).\nThe report's 391 s from decision to serving "
                 f"is the mean of both runs (382.5 and 399.0 s).")


def scaleout() -> None:
    from experiments.analyze_demo import load, summary

    print("Run 1 of 5 of each start: when the autoscaler fired and when replica 1 joined\n"
          "(seconds since the load began; this experiment's own rule: more than 4 requests\n"
          "waiting on replica 0 at two polls in a row)\n")
    for cond in ("stock", "shipped", "best"):
        path = RESULTS / "scaleout_real" / f"timeline_{cond}_1.tsv"
        for line in path.read_text().splitlines()[1:]:
            t, _, _, event = (line.split("\t") + ["", "", "", ""])[:4]
            if event:
                print(f"  {cond:8} {float(t):6.1f} s  {event}")
    print()
    print(section(summary(load()), "## Mean"))


def autoscale() -> None:
    from experiments import analyze_autoscale_real as a

    runs = a.load_runs(a.RUNS)
    text = a.summary_md(a.RUNS, runs, a.pick(runs), a.FIGURE)
    print("Threshold rule over one hour of the Azure trace (mean of 2 runs per start):\n")
    for line in section(text, "## Per rule and start").splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if line.startswith("| Threshold") or line.startswith("| Fixed, 2"):
            label = "two always-on" if cells[0] == "Fixed, 2" else f"threshold, {cells[1]}"
            print(f"  {label:17} GPU-h {cells[3].split()[0]:>6}   late {cells[7].split()[0]:>5}%")
    print()
    part = section(text, "## When the late requests arrived").splitlines()
    print("\n".join(line for line in part if line.startswith(("## ", "|"))))


def same() -> None:
    """Rebuild the five summaries behind the report's tables from the raw run files and
    compare, byte for byte."""
    from experiments import analyze_autoscale_real as aa
    from experiments import analyze_boot, analyze_coldstart, analyze_demo, analyze_routing
    from experiments.validate_sim import load_runs, measured

    def autoscale_text() -> str:
        runs = aa.load_runs(aa.RUNS)
        return aa.summary_md(aa.RUNS, runs, aa.pick(runs), aa.FIGURE)

    def routing_text() -> str:
        analyze_routing.RUNS = RESULTS / "routing_gpu2"  # it also reads queue files from there
        runs = load_runs(analyze_routing.RUNS, None)
        return analyze_routing.summary(runs, {x.tag: measured(x) for x in runs})

    checks: list[tuple[str, Callable[[], str]]] = [
        ("coldstart2", lambda: analyze_coldstart.summary(analyze_coldstart.load())),
        ("boot_gpu", analyze_boot.summary),
        ("scaleout_real", lambda: analyze_demo.summary(analyze_demo.load())),
        ("autoscale_1h", autoscale_text),
        ("routing_gpu2", routing_text),
    ]
    bad = 0
    for folder, build in checks:
        stored = (RESULTS / folder / "summary.md").read_text()
        ok = build().rstrip("\n") == stored.rstrip("\n")
        bad += not ok
        print(f"  results/{folder}/summary.md: {'identical' if ok else 'DIFFERENT'}")
    if bad:
        raise SystemExit(1)


def main() -> None:
    commands = {"stages": stages, "timeline": timeline, "scaleout": scaleout,
                "autoscale": autoscale, "same": same}
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "events":
            events(Path(sys.argv[2]), "The autoscaler on fake machines (seconds since control "
                                      "began)", per=1.0)
        elif len(sys.argv) == 2 and sys.argv[1] in commands:
            commands[sys.argv[1]]()
        else:
            raise SystemExit(f"usage: python3 -m demo.show {{{'|'.join(commands)}}} "
                             "| events LOG")
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
