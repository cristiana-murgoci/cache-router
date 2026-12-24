# Hot Kernels, Cold Disks: Starting LLM Replicas Fast Enough for Autoscaling

Code, measurements, the CS 2430 final report and a paper draft for a study of
LLM serving replicas on vLLM and llm-d:

- how long a new vLLM replica takes to start, stage by stage, and which steps
  remove which stage;
- what a machine that really boots, or is newly launched, adds to that;
- what a faster start changes for users during a scale-out and for an
  autoscaler under a production trace;
- how much llm-d's cache-aware routing helps compared with routing on queue
  length and KV-cache use alone.

Every result comes from real runs on AWS `g6e.xlarge` machines (one NVIDIA L40S
each) serving `Qwen/Qwen3.5-9B` with vLLM 0.34.0, behind llm-d's endpoint picker
and Envoy. Nothing in the report or the paper is simulated.

![The system and the path of a scale-out: an autoscaler polls replica 0's metrics, starts a second GPU machine through the EC2 API, launches vLLM on it over SSH, and adds it to the router once it is healthy. Orange tags mark what this work changes; the bars compare vLLM's start, stock (376 s) and with shipped caches and the model on local NVMe (78 s).](paper/figures/architecture.png)

*The system and the path of a scale-out (Figure 1 of the paper draft). Solid arrows carry
requests; dashed blue arrows are the autoscaler's steps, in order; orange marks what this
work changes. Requests queue inside each vLLM replica.*

Cristiana Andreea Murgoci, CS 2430 (Advanced Computer Networks), Harvard, Fall 2026.

## What is in this repository

| folder | what it holds |
|---|---|
| `experiments/` | everything that runs or analyses the measurements (see below) |
| `experiments/llmd/` | the llm-d set-up without Kubernetes, the vLLM launchers, and `gpu_night.sh`, the laptop-side driver of every GPU session |
| `results/` | raw results and a `summary.md` per experiment; every number in the report and the paper comes from a file here |
| `report/` | the final report (`final.tex`, `final.pdf`, 6 pages) and the midterm report |
| `paper/` | the longer paper draft (`paper.tex`, `references.bib`, figures) |
| `talk/` | the final presentation |
| `router/` | a prefix-aware HTTP router of this project and a mock vLLM backend (tested against the mock only; the GPU runs use llm-d's router) |
| `sim/` | the simulator of the earlier project phases (no result uses it; its autoscaling rules are reused by the real controller) |
| `tests/` | `pytest` tests, including property-based tests with `hypothesis` |
| `demo/` | a short demo with no GPU and no AWS: stored GPU results, plus the timer and the autoscaler on fake machines |

Main scripts:

| script | what it does |
|---|---|
| `experiments/coldstart.py` | one vLLM start, timed stage by stage from its log |
| `experiments/coldstart_breakdown.sh` | the cold-start conditions on one machine (stock, shipped compile caches, model on local NVMe, full boots, text-only start, Python files read ahead, other models) |
| `experiments/boot_timer.py` | times a machine from the EC2 start request to its first token |
| `experiments/controller.py` | the autoscaler: reads vLLM's metrics, starts and stops EC2 machines, and updates llm-d's endpoints |
| `experiments/loadgen.py` | an open-loop load generator (Poisson arrivals, or real arrival times with `--arrivals`) |
| `experiments/traces.py` | real arrival times from the Azure LLM inference trace 2024 |
| `experiments/llmd/gpu_night.sh` | runs a whole GPU session: starts the machines, runs the chosen phases, collects the results, stops everything |
| `experiments/llmd/autoscale_demo.sh` | one scale-out from one replica to two, with a threshold autoscaler |
| `experiments/analyze_*.py` | turn raw results into the `summary.md` tables |
| `experiments/make_paper_figures.py` | the figures of the report and the paper |

## Main results

| question | result | source |
|---|---|---|
| Cold start, model on disk, page cache emptied | 376 s stock; 78 s with shipped compile caches, the model on local NVMe and a background read | `results/coldstart2/summary.md` |
| The new bottleneck | 44 of the 78 s are CPU-side initialization; starting text-only removes about 4 s of it | `results/boot_gpu/summary.md` (CPU-side fixes) |
| Full boot of a stopped machine, to the first token | 394 s stock, 166 s with the steps above | `results/boot_gpu/summary.md` |
| Brand-new machine from a disk image | 49 minutes with the default disk; 6.3 minutes at a 300 MiB/s initialization rate; 4.1 minutes with Fast Snapshot Restore | `results/boot_gpu/summary.md` |
| Shipped L40S caches on other GPUs | reused on an L4 (engine set-up 33 s against 178 s), rebuilt on an A10G | `results/boot_gpu/summary.md` (Other GPUs) |
| Scale-out from one replica to two (5 runs each) | requests waiting over 1 s: 49% stock, 32% shipped caches, 28% best start | `results/scaleout_real/summary.md` |
| One hour of autoscaling, Azure trace | threshold rule: late requests 4.8% (stock) against 2.7% (best) at the same GPU-hours, 16% below two always-on replicas | `results/autoscale_1h/summary.md` |
| Routing, two replicas | llm-d's cache-aware scorer lowers median TTFT by 8 to 18% | `results/routing_gpu2/summary.md` |

## Running the tests (no GPU needed)

Python 3.11 or newer, from the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install aiohttp pytest hypothesis mypy matplotlib
pytest
mypy --strict experiments tests demo
```

The autoscaler can be tried on fake machines and mock vLLM replicas:

```bash
python3 -m experiments.controller --dry-run --log /tmp/dry.jsonl
```

A walk through the project in about a minute of running time: stored results from the GPU
runs, the boot timer and the autoscaler on fake machines, and a check that the five
summaries behind the report's tables are rebuilt unchanged from the raw run files. It changes nothing in the repository.

```bash
./demo/offline_demo.sh          # Enter between steps; --all runs them without pausing
```

## Re-making the tables and figures from the results

```bash
python3 -m experiments.analyze_coldstart          # results/coldstart2/summary.md
python3 -m experiments.analyze_boot               # results/boot_gpu/summary.md
python3 -m experiments.analyze_demo               # results/scaleout_real/summary.md
python3 -m experiments.analyze_autoscale_real     # results/autoscale_1h/summary.md
python3 -m experiments.analyze_routing            # routing summaries
```

## Reproducing the GPU experiments

`experiments/GPU_RUN.md` describes the testbed and every phase. In short, you
need:

- an AWS account with a quota of at least 8 vCPUs of G instances in us-east-1
  (16 for the larger fleet);
- two `g6e.xlarge` machines from the "Deep Learning OSS Nvidia Driver AMI GPU
  PyTorch 2.7 (Ubuntu 22.04)" image, with vLLM 0.34.0 and the model on each
  (`experiments/coldstart_fresh.sh setup`);
- an SSH key, and the instance IDs and addresses entered at the top of
  `experiments/llmd/gpu_night.sh` and in `experiments/llmd/endpoints.yaml`;
- AWS credentials with permission to start, stop and launch these machines
  (an `aws login` session, or a limited key given as `AWS_PROFILE`).

Then, from the laptop, for example:

```bash
ALLOW_IP=1 PHASES="coldstart routing" experiments/llmd/gpu_night.sh
ALLOW_IP=1 PHASES="fresh ami" experiments/llmd/gpu_night.sh                  # full boots, new machines
ALLOW_IP=1 PHASES=demo DEMO_BOOT=1 DEMO_RUNS=5 DEMO_CONDS="stock shipped best" \
  DEMO_DIR=scaleout_real NREQ=3500 experiments/llmd/gpu_night.sh             # scale-outs
ALLOW_IP=1 PHASES=scale SCALE_HOURS=1 SCALE_START="2024-05-14 13:00" \
  SCALE_DIR=autoscale_1h experiments/llmd/gpu_night.sh                      # autoscaling
```

The larger fleet (phases `pool_setup`, then `fleet`) runs each rule at several
settings and with both starts, for a curve of cost against late requests. A
rule's variant is written after it: `predictive-h1.0` is the predictive rule
with headroom 1.0, `threshold-q2` the threshold rule that scales out above 2
waiting requests per replica, and `static3` a fixed fleet of three. The
letters are listed in `experiments/GPU_RUN.md`.

```bash
ALLOW_IP=1 PHASES=fleet SCALE_LEAD_STOCK=391 SCALE_LEAD_BEST=236 \
  FLEET_RUNS="static2:best static3:best static4:best threshold:stock threshold:best \
    threshold-q2:stock threshold-q2:best predictive-h1.0:stock predictive-h1.0:best \
    predictive-h1.4:stock predictive-h1.4:best" experiments/llmd/gpu_night.sh
python3 -m experiments.analyze_autoscale_real --dir results/autoscale_fleet
```

These runs take about a day and a half, longer than an `aws login` sign-in
lasts: use the limited key (`AWS_PROFILE`). `experiments/GPU_RUN.md` also has
a short run to check a scale-in on the real router first.

The driver runs one session at a time, stops every machine it started when it
ends, whatever happened, and each machine also powers itself off after a time
limit. No credentials are stored in this repository.

## Data and licences

- `Qwen/Qwen3.5-9B` (Apache-2.0) is downloaded from Hugging Face onto the GPU
  machines; it is not in this repository.
- The Azure LLM inference trace 2024 (CC-BY; Stojkovic et al., "DynamoLLM:
  Designing LLM Inference Clusters for Performance and Energy Efficiency", HPCA
  2025) is downloaded onto a GPU machine by `gpu_night.sh`; only the derived
  arrival times are kept in `results/`.
- The llm-d and Envoy container images are pinned by digest in
  `experiments/llmd/README.md`.

## Building the report and the paper

```bash
cd report && latexmk -pdf final.tex
cd paper && latexmk -pdf paper.tex
```

## Use of AI

AI tools (Claude, by Anthropic) were used to help write the code and run and
analyze the experiments. All research decisions were the author's.
