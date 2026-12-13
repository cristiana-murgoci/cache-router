# Where do the minutes go? LLM replica cold start, routing and autoscaling

Code, measurements and paper draft for a study of LLM serving replicas on
vLLM and llm-d:

- how long a new vLLM replica takes to start, stage by stage, and which
  measures remove which stage;
- how much llm-d's cache-aware routing helps compared with routing on load
  alone;
- what a faster start is worth to a real autoscaler.

Every result comes from real runs on two AWS `g6e.xlarge` machines (one NVIDIA
L40S each) serving `Qwen/Qwen3.5-9B` with vLLM 0.34.0, behind llm-d's endpoint
picker and Envoy.

Cristiana Andreea Murgoci, CS 2430 (Advanced Computer Networks), Harvard, Fall 2026.

## What is in this repository

| folder | what it holds |
|---|---|
| `experiments/` | everything that runs or analyses the measurements (see below) |
| `experiments/llmd/` | the llm-d set-up without Kubernetes, the vLLM launchers, and `gpu_night.sh`, the laptop-side driver of every GPU session |
| `results/` | raw results and a `summary.md` per experiment; every number in the paper comes from a file here |
| `router/` | a prefix-aware HTTP router of this project and a mock vLLM backend (tested against the mock only; the GPU runs use llm-d's router) |
| `sim/` | the simulator of the earlier project phases (the final results do not use it; its autoscaling rules are reused by the real controller) |
| `tests/` | `pytest` tests, including property-based tests with `hypothesis` |
| `paper/` | the paper draft (`paper.tex`, `references.bib`, figures) |
| `report/` | the midterm report |
| `talk/` | the final presentation |

Main experiment scripts:

| script | measures |
|---|---|
| `experiments/coldstart.py` | one vLLM start, timed stage by stage from its log |
| `experiments/coldstart_breakdown.sh` | the cold-start conditions on one machine (stock, shipped compile caches, model on local NVMe, real boots, text-only start, Python files read ahead, other models) |
| `experiments/loadgen.py` | an open-loop load generator (Poisson arrivals, or real arrival times with `--arrivals`) |
| `experiments/traces.py` | real arrival times from the Azure LLM inference trace 2024 |
| `experiments/controller.py` | the real autoscaler: reads vLLM's metrics, starts and stops EC2 machines, and updates llm-d's endpoints |
| `experiments/boot_timer.py` | times a machine from the EC2 start request to its first token |
| `experiments/llmd/gpu_night.sh` | runs a whole GPU session: starts the machines, runs the chosen phases, collects the results, stops everything |
| `experiments/analyze_*.py` | turn raw results into the `summary.md` tables |
| `experiments/make_paper_figures.py` | the paper's figures and tables |

## Main results so far

- **Cold start** (`results/coldstart2/summary.md`): with the model already on
  the machine's disk, a stock vLLM start on a newly booted machine takes 376 s.
  Shipped compile caches bring it to 215 s. With the model also on local NVMe
  and read in the background, it takes 78 s. After these measures, CPU-side
  initialization (Python imports, configuration, tokenizer) is the largest
  remaining stage.
- **Real scale-out** (`results/autoscale_gpu/summary.md`): from one replica to
  two under a load step; shipped caches cut the second replica's start from
  147 s to 57 s.
- **Routing** (`results/routing_gpu/summary.md`, and the reruns in
  `results/routing_gpu2/`): llm-d's cache-aware scorer against load-only
  routing on identical arrivals.
- **In progress (December 2026):**
  - real machine boots and brand-new machines (`results/boot_gpu/`);
  - real autoscaling over real Azure arrival times (`results/autoscale_real/`).

## Running the tests (no GPU needed)

Python 3.11 or newer, from the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install aiohttp pytest hypothesis mypy matplotlib
pytest
mypy --strict
```

The real autoscaler can be tried on fake machines and mock vLLM replicas:

```bash
python3 -m experiments.controller --dry-run --log /tmp/dry.jsonl
```

## Reproducing the GPU experiments

`experiments/GPU_RUN.md` describes the testbed and every phase. In short, you
need:

- an AWS account with a quota of at least 8 vCPUs of G instances in us-east-1;
- two `g6e.xlarge` machines from the "Deep Learning OSS Nvidia Driver AMI GPU
  PyTorch 2.7 (Ubuntu 22.04)" image;
- vLLM 0.34.0 and the model on each machine (`experiments/coldstart_fresh.sh setup`);
- an SSH key, and the instance IDs and addresses entered at the top of
  `experiments/llmd/gpu_night.sh` and in `experiments/llmd/endpoints.yaml`.

Then, from the laptop:

```bash
aws login
ALLOW_IP=1 PHASES="coldstart validation routing" experiments/llmd/gpu_night.sh
python3 -m experiments.analyze_coldstart
python3 -m experiments.analyze_routing
```

The driver stops every machine it started when it ends, whatever happened, and
each machine also powers itself off after a time limit. No credentials are
stored in this repository.

## Data and licences

- `Qwen/Qwen3.5-9B` (Apache-2.0) is downloaded from Hugging Face onto the GPU
  machines; it is not in this repository.
- The Azure LLM inference trace 2024 (CC-BY; Stojkovic et al., "DynamoLLM:
  Designing LLM Inference Clusters for Performance and Energy Efficiency", HPCA
  2025) is downloaded onto a GPU machine by `gpu_night.sh`; only the derived
  arrival times are kept in `results/`.
- The llm-d and Envoy container images are pinned by digest in
  `experiments/llmd/README.md`.

## The paper

`paper/paper.tex` is a draft. Build it with:

```bash
cd paper && latexmk -pdf paper.tex
```
