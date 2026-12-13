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
   hours, so do it right before starting.
2. The quota "Running On-Demand G and VT instances" must be at least 8 vCPUs
   (each `g6e.xlarge` uses 4):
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

`ROUTING_DIR`, `VALIDATION_SEEDS` and `ROUTING_SEEDS` choose the results folder
and seeds of the `validation` and `routing` phases (the reruns with FlashInfer
on are in `results/routing_gpu2/`). The `ami` phase stops both test machines,
so it must be the last phase of a session.

To keep the machines running after the last phase (at most `HOLD_MIN`
minutes, default 60), create the file `results/gpu_night/hold` before the
session ends, and delete it when you are done.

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
