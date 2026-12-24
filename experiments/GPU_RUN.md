# Running the experiments on the two AWS GPUs

Every GPU result in `results/` comes from the setup below (runs between
21 Nov and 12 Dec 2026). On the GPUs, requests went through llm-d's router.
This project's own router (`router.server`) has been tested against
`router.mock_backend` only, never on a GPU.

## The testbed

| machine | instance | runs |
|---|---|---|
| replica 0 (gpu0) | `g6e.xlarge` (one NVIDIA L40S), us-east-1 | vLLM; llm-d's endpoint picker and Envoy (containers); the load generator |
| replica 1 (gpu1) | `g6e.xlarge` (one NVIDIA L40S), us-east-1 | vLLM |

- vLLM 0.34.0 in `~/vllm-env`, model `Qwen/Qwen3.5-9B`, `--max-model-len 32768`.
  `experiments/llmd/start_vllm.sh` (re)starts it in a tmux session named `vllm`
  and logs to `~/vllm.log`.
- The llm-d set-up, its configuration files and the exact image versions are
  in `experiments/llmd/README.md`. Clients send requests to Envoy on port 8081.
- Between sessions both machines are stopped, with vLLM and the model kept on
  their EBS disks. Their local NVMe disks are wiped at every stop.
- The instance IDs, private addresses and security group are at the top of
  `experiments/llmd/gpu_night.sh`. No credentials are kept in this repo.

## Before a session

1. Sign in to AWS on the laptop with `aws login`. The sign-in lasts only a few
   hours, so do it right before starting. A session that lasts longer (the
   fleet runs below) needs credentials that last: a limited key given as
   `AWS_PROFILE`. Or set `SCALE_UNTIL` to the moment the sign-in ends (seconds
   since 1970), and no run starts that could end after it.
2. The quota "Running On-Demand G and VT instances" must be at least 8 vCPUs
   (each `g6e.xlarge` uses 4; the `fleet` phase runs four machines and needs 16):
   `aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA`
3. The SSH key `~/.ssh/cs2430-sim` must be on the laptop.
4. Keep the laptop plugged in with the lid open. The driver keeps it awake,
   but a closed lid still puts it to sleep. If that happens, each machine
   powers itself off after `MAX_MIN` minutes (default 330).

## Running a session

From the repository root on the laptop:

```bash
ALLOW_IP=1 experiments/llmd/gpu_night.sh
```

`ALLOW_IP=1` adds the laptop's current address to the SSH rule and removes it
at the end. `PHASES` picks phases, for example
`PHASES="routing demo"`. Finished runs are skipped, so a session can be
restarted. Progress is written to `results/gpu_night/driver.log`.

| phase | what runs | raw results | summary (run on the laptop afterwards) |
|---|---|---|---|
| `coldstart` | `experiments/coldstart_breakdown.sh` on both machines: every start timed stage by stage, with the model already on disk | `results/coldstart2/` | `python3 -m experiments.analyze_coldstart` → `results/coldstart2/summary.md` |
| `validation` | one replica behind llm-d at 1 to 6 requests/s | `results/routing_gpu/llmd_r*_s1_n1.csv` | `python3 -m experiments.validate_sim` → `results/sim_validation.md` |
| `routing` | two replicas, llm-d's default against load-only routing, 4 and 7 requests/s, 3 seeds | `results/routing_gpu/` | `python3 -m experiments.analyze_routing` → `results/routing_gpu/summary.md` |
| `demo` | a real scale-out from one replica to two, stock vLLM against shipped compile caches; with `DEMO_BOOT=1` the second machine is really stopped and started by the autoscaler | `results/autoscale_gpu/` (`DEMO_DIR` for a new folder) | `python3 -m experiments.analyze_demo` → `results/autoscale_gpu/summary.md` |
| `fresh` | real boots: gpu1 is stopped and started again for every start it times, from the EC2 start request to the first token; meanwhile gpu0 times the CPU-side fixes and other models | `results/boot_gpu/`, `results/coldstart3/` | `python3 -m experiments.analyze_boot` → `results/boot_gpu/summary.md` |
| `ami` | brand-new machines launched from an image of gpu1: lazily loaded disk, a provisioned volume initialization rate, Fast Snapshot Restore, and other GPU types | `results/boot_gpu/` | `python3 -m experiments.analyze_boot` |
| `scale` | real autoscaling: `experiments/controller.py` starts and stops gpu1 while the load follows real arrival times from the Azure LLM inference trace 2024 | `results/autoscale_real/` | `python3 -m experiments.controller summary LOG` |
| `pool_setup` | the autoscaler's other machines: gpu2 and gpu3 are launched from the image the `ami` phase saved, set up as gpu1 is, and stopped | `results/gpu_night/pool.txt` | |
| `fleet` | `scale` with gpu1, gpu2 and gpu3 as the pool: up to four replicas | `results/autoscale_fleet/` (`SCALE_DIR`) | `python3 -m experiments.analyze_autoscale_real --dir results/autoscale_fleet` → `summary.md` there, and `paper/figures/autoscale_fleet.pdf` and `autoscale_frontier.pdf` |

`ROUTING_DIR`, `VALIDATION_SEEDS` and `ROUTING_SEEDS` choose the results folder
and seeds of the `validation` and `routing` phases (the reruns with FlashInfer
on are in `results/routing_gpu2/`). The `ami` phase stops both test machines,
so it must be the last phase of a session.

To keep the machines running after the last phase (at most `HOLD_MIN`
minutes, default 60), create the file `results/gpu_night/hold` before the
session ends, and delete it when you are done.

## The autoscaling runs: rules, variants and the cost curve

`SCALE_RUNS` (phase `scale`) and `FLEET_RUNS` (phase `fleet`) list the runs,
each `RULE:START` or `RULE:START:REPEAT`:

- `RULE` is `threshold`, `predictive`, or `staticK`: a fixed fleet of K
  replicas, K from 1 to the pool's size plus 1 (`static4` with three pool
  machines).
- `START` is how a pool replica starts: `stock`, or `best` (shipped compile
  caches, text-only, files read ahead).
- `RULE-VARIANT` runs a rule at other settings: one or more of the letters
  below, each with a number, joined by `+`, as in `predictive-h1.0` or
  `threshold-q2+d120`. A setting that does not fit the rule is refused in
  `driver.log` and that run is skipped.

| letter | rule | what it sets | default |
|---|---|---|---|
| `h` | predictive | headroom: capacity kept above the forecast load | 1.2 |
| `r` | predictive | requests/s one replica is counted for | 3.5 (`SCALE_RPS`) |
| `q` | threshold | waiting requests per replica that start a scale-out | 5 |
| `c` | threshold | seconds between two scale-outs | 60 |
| `d` | both | seconds a lower target must hold before a replica is removed | 300 |

A run's files are named `RULE-VARIANT_START_REPEAT`, for example
`predictive-h1.0_best_2.jsonl`; without a variant, `RULE_START_REPEAT` as
before. A run that has its `.done` file is skipped when the session is started
again.

The predictive rule looks ahead by the time a replica takes from the decision
to serving. Give it with `SCALE_LEAD_STOCK` and `SCALE_LEAD_BEST` (seconds), so
that the order of the runs does not matter. Without them the driver takes the
mean over the folder's finished threshold runs with the same start, or 450 and
150 s if there are none; `driver.log` says which it used. That mean changes as
runs finish, and the figure joins only points with the same look-ahead: for a
sweep of headroom, give them.

For a curve of cost against late requests, run each rule at several settings
and with both starts. For example (391 and 236 s are the means measured in
`results/autoscale_1h/summary.md`):

```bash
ALLOW_IP=1 PHASES=fleet SCALE_LEAD_STOCK=391 SCALE_LEAD_BEST=236 \
  FLEET_RUNS="static2:best static3:best static4:best threshold:stock threshold:best \
    threshold-q2:stock threshold-q2:best predictive-h1.0:stock predictive-h1.0:best \
    predictive-h1.4:stock predictive-h1.4:best" experiments/llmd/gpu_night.sh
python3 -m experiments.analyze_autoscale_real --dir results/autoscale_fleet
```

These eleven runs take about a day and a half, far longer than an `aws login`
sign-in: run them with the limited key (`AWS_PROFILE`), or set `SCALE_UNTIL`.
If the sign-in ends during a run, the controller cannot stop its machines
through AWS: it tells each over SSH to power off, the driver ends the session
with `AWS SIGN-IN EXPIRED` in `driver.log` and does the same, and each machine
has its own power-off timer as the last resort. Run the session again after
signing in; finished runs are skipped. One case is not covered: a pool machine
whose start AWS accepted just before the sign-in ended has no address the
driver knows and no timer yet, so check the EC2 console after such an end.

What the driver does when something is missing: a pool machine that finds no
capacity is waited for (the run is prepared again, `POOL_ROUNDS` times in all,
default 4, about an hour) before its run is skipped; a disk read that AWS does
not answer is asked again for half an hour; if gpu0 no longer answers, the
phase ends; a run whose request file could not be copied at its end is marked
(`NAME.uncollected`) and the next session copies the file instead of repeating
the run, unless another folder's run of the same name has started since (it
writes the same file on gpu0). A folder keeps the arrivals it was first given: with another
`SCALE_HOURS`, peak or `SCALE_START` the phase stops and says so.

Choose the window (`SCALE_START`) so that replica 0 alone carries its first
minutes. Every autoscaled run begins with one replica, while a fixed fleet
begins complete. In a 30-minute fleet test on 23 December (a test run, not
stored here) the load was 8 to 9 requests/s from the first minute, and over 94% of the late
requests arrived in the first 8 minutes, before the third pool replica served.
Such a window measures its own start, not the rule. In `summary.md`, "Late
requests while a scale-out was under way" shows how many late requests fell in
those spans and how many outside them.

**Before the long runs, check one scale-in on the real router.** Removing a
replica has only been tested against fake machines. The controller takes the
replica out of llm-d's endpoints file, waits until it holds no request and has
been sent none for 10 s (`--drain-quiet`), and only then stops its machine. Run
one short session that is sure to remove a replica: an hour in which the load
falls, with a short hold before a removal:

```bash
ALLOW_IP=1 PHASES=fleet SCALE_HOURS=1 SCALE_START="<an hour in which the load falls>" \
  SCALE_DIR=autoscale_scalein_check SCALE_LEAD_BEST=236 \
  FLEET_RUNS="threshold-d60:best predictive-d30:best" experiments/llmd/gpu_night.sh
python3 -m experiments.analyze_autoscale_real --dir results/autoscale_scalein_check \
  --figure /tmp/scalein_check.pdf --frontier /tmp/scalein_check_frontier.pdf
```

(The two figure paths keep this check's figures out of `paper/figures/`.)
In its `summary.md`, read `## Every scale-in`. "Sent to it after it left the
file" should be 0, or a few within a second or two; "under way meanwhile"
should be `0 / 0`; and under `## Per run`, "cut off" should be 0 and "no first
token" `0 / 0` (a request sent to a replica just after its machine stopped is
in no scale-in row). Requests that keep reaching a removed replica, answers
cut off, or a note "given up: requests were still being sent to it" (the
replica was kept in service after the 10-minute `--drain-timeout`) mean the
router did not apply the removal: do not start the long runs before that is
understood.

The analysis groups repeats by rule, variant and start. For a fleet it adds to
`summary.md` a table of cost against lateness and one of every scale-in (how
long the replica had served, its drain, the requests still sent to it after it
left the router's file, how long its machine took to stop, and the requests
that arrived or were under way meanwhile). An answer that began but was cut
off, as when a replica's machine stops under it, counts as not answered. It
draws `paper/figures/autoscale_frontier.pdf`: GPU-hours against the share of
requests not answered within 1 s, one point per rule, variant and start, with
a line through the predictive rule's points that differ in headroom alone. It
does not draw it while a start has only one such point.

## Measurements run by hand while the machines are up

- **Engine steps:** `experiments/llmd/engine_probe.py`, run on a GPU machine
  while its vLLM serves nothing else. Results are in `results/engine_probe/`,
  and `python3 -m experiments.analyze_probe` writes
  `results/engine_probe/summary.md`.
- **vLLM's scheduler log under load:** `experiments/llmd/traced_load.sh`, run
  from the laptop. It restarts vLLM on replica 1 with
  `experiments/llmd/sched_trace.py` logging every engine step. Results are in
  `results/engine_trace/`, and `python3 -m experiments.analyze_trace` writes
  `results/engine_trace/summary.md`.

## Things learned on the real runs

- vLLM reports each request's cached tokens only when started with
  `--enable-prompt-tokens-details`. In the first run it was not, so that run's
  hit rate reads 0 (`results/llmd_run1_summary.md`).
- Before 12 Dec 2026, `start_vllm.sh` started vLLM without the virtualenv's
  `bin/` on its path, so FlashInfer found no `ninja` and vLLM disabled its
  FlashInfer kernels. This applies to the routing, validation, demo and
  scheduler-log runs in `results/routing_gpu/`, `results/autoscale_gpu/` and
  `results/engine_trace/`. The cold-start measurements ran with those kernels.
  Since then every start uses `experiments/vllm_env.sh`, `start_vllm.sh`
  refuses to start without what FlashInfer needs, and `gpu_night.sh` rejects
  any run whose vLLM log says FlashInfer is disabled.
- Two cold starts found an incomplete model copy on the wiped NVMe disk and
  downloaded it. They are left out of the cold-start tables
  (`results/coldstart2/summary.md`).

## When done

The driver stops both machines at the end, whatever happened. To check that
nothing is still running:

```bash
aws ec2 describe-instances --region us-east-1 --filters Name=instance-state-name,Values=pending,running --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name]' --output table
```

An empty table means nothing is running. Stopped machines are still charged
for their disks, but not for the GPUs.
