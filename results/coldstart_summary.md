# Cold start of one vLLM replica on a real GPU (night of 2026-11-21 to 22)

Setup: AWS g6e.xlarge (one NVIDIA L40S, 46 GB), Deep Learning AMI (Ubuntu
22.04, driver 580.126.09), vLLM 0.34.0 in a Python 3.12 venv,
`vllm serve Qwen/Qwen3.5-9B --max-model-len 32768`. Timed with
`experiments/coldstart.py`: launch to `/health` 200, then one request.
Raw results with full logs: `results/coldstart/gpu0/` and `gpu1/`.

"gpu0" and "gpu1" are two machines of the same type, image and zone.

## 1. Baseline on gpu0

| Start | Ready after (s) | vLLM "init engine" (s) | File |
|---|---|---|---|
| First ever (includes 152.8 s model download) | 402.3 | 195.9 | coldstart_fetch_1 |
| Second | 73.9 | 34.9 | coldstart_warm_1 |
| Third (debug logging on) | 53.4 | 19.1 | coldstart_warm_debug |
| Fourth to sixth | 53.1, 53.4, 53.2 | 19.0, 19.1, 19.0 | coldstart_stable_1..3 |

Where the stable 53 s goes (from the debug run):

| Stage | Seconds |
|---|---|
| API server process: Python imports | 7.8 |
| API server: building the config (model, tokenizer, processors) | 10.2 |
| Engine process: Python imports again | about 5 |
| Engine: model init and loading 17.6 GiB of weights | about 8 |
| Profile run (vLLM reports "Memory profiling takes 9.63 s") | about 10 |
| CUDA graph capture (51 + 35 graphs; vLLM reports 7 s) | 8.2 |
| Rest (KV cache, HTTP server, first token) | about 2.5 |

The GPU is idle for roughly the first 28 s.

## 2. vLLM's built-in startup plan (`VLLM_ENABLE_STARTUP_PLAN=1`)

This is the idea of Medusa's KV-cache-initialisation materialisation, already
in vLLM 0.34 and off by default.

| Start | Ready after (s) | "init engine" (s) |
|---|---|---|
| Plan saved (coldstart_plan_1) | 53.9 | 19.3 |
| Plan applied (coldstart_plan_2) | 53.0 | 18.6 |

The log confirms the plan was applied ("skipped memory profiling"), yet the
saving is under 1 s: the profile run still executes, because, in the words
of the code comment in `gpu_worker.py`, it "compiles the model for
max_num_batched_tokens". CUDA graph capture, Medusa's other target, is 7 s.

## 3. Shipping the one-time compile caches to another machine (gpu1)

On a machine's first start, vLLM's dependencies compile GPU code once and
keep the result on disk: Triton kernels in `~/.triton` (69 MB, 175 entries)
and a FlashInfer module in `~/.cache/flashinfer` (5 MB). gpu1 already had the
model on disk and had started vLLM before; "wiped" means
`rm -rf ~/.triton ~/.cache/flashinfer ~/.cache/vllm`.

| Condition on gpu1 | Ready after (s) | "init engine" (s) | File |
|---|---|---|---|
| Caches wiped (control) | 254.7 | 179.3 | coldstart_nocache |
| Wiped, then gpu0's caches copied over (74 MB) | 142.1 | 97.0 | coldstart_shipped |
| Same, plus source-file dates set older than the shipped build | 61.3 | 19.1 | coldstart_shipped_fixed |

Why the plain copy only half worked: the Triton cache was reused (no new
entries were written), but FlashInfer rebuilt its module, taking 83 s. Its
build tool (ninja) rebuilds when a source file is newer than the recorded
build, and on gpu1 the package had been installed at 04:29 UTC, after gpu0's
build at 03:51. Setting the modification time of the files under
`site-packages/flashinfer` and `site-packages/tvm_ffi` to an earlier date
made the shipped module acceptable.

## What this does and does not show

- One run per condition in section 3. Sections 1 and 2 have repeats.
- gpu1 was not a brand-new instance: the model was on disk and in the page
  cache, and Python bytecode was already compiled. A truly new instance also
  pays the model download (152.8 s measured on gpu0) and a cold disk.
- Both machines are the same instance type, image, paths and package
  versions. Portability across GPU types or versions was not tested.
- The date change is a workaround applied by hand, not yet a mechanism.
- Correctness was checked only by one successful request after each start.
- Start-up of the instance itself (AWS boot time) is not included anywhere.
