# Cold start of one vLLM replica, stage by stage

Two AWS g6e.xlarge machines (one NVIDIA L40S each), vLLM 0.34.0, Qwen/Qwen3.5-9B, `--max-model-len 32768`. The model is on the machine's disk in every run. Times are from launching `vllm serve` until `/health` answers. Produced by `python3 -m experiments.analyze_coldstart` from `results/coldstart2/`.

## Time to ready (seconds)

| condition | what it is | runs | mean | sd | range |
|---|---|---|---|---|---|
| `stock_cold` | Stock vLLM (page cache emptied) | 4 | 376.2 | 1.0 | 375.3 to 377.6 |
| `shipped_cold` | Shipped compile caches (page cache emptied) | 4 | 215.5 | 0.3 | 215.1 to 215.8 |
| `shipped_cold_prefetch` | + weights read in the background (page cache emptied) | 4 | 209.4 | 0.2 | 209.3 to 209.7 |
| `shipped_cold_nvme` | + model on the local NVMe disk (page cache emptied) | 2 | 119.4 | 0.8 | 118.8 to 119.9 |
| `shipped_cold_nvme_prefetch` | + local NVMe and background read (page cache emptied) | 4 | 78.0 | 0.5 | 77.5 to 78.5 |
| `stock_warm` | Stock vLLM (in memory) | 4 | 219.0 | 0.8 | 218.0 to 219.8 |
| `shipped_warm` | Shipped compile caches (in memory) | 4 | 53.1 | 0.4 | 52.6 to 53.5 |
| `native_warm` | Plain restart (own caches) (in memory) | 2 | 53.2 | 0.1 | 53.2 to 53.3 |
| `plan_apply` | Shipped caches + saved startup plan (in memory) | 4 | 52.4 | 0.3 | 52.1 to 52.7 |
| `shipped_warm_eager` | + no compile, no CUDA graphs (in memory) | 4 | 45.7 | 0.4 | 45.1 to 46.0 |
| `plan_save` | plan_save | 4 | 53.3 | 0.2 | 53.0 to 53.5 |

## Mean seconds per stage

| condition | API server: Python imports | API server: config, tokenizer | Engine process: imports, CUDA | Load weights | Profile run and JIT compilation | CUDA graph capture | Finish: KV cache, HTTP server | total |
|---|---|---|---|---|---|---|---|---|
| `stock_cold` | 21.3 | 26.9 | 10.1 | 145.3 | 151.6 | 13.7 | 7.2 | 376.2 |
| `shipped_cold` | 20.5 | 14.7 | 10.1 | 145.3 | 13.1 | 8.4 | 3.4 | 215.5 |
| `shipped_cold_prefetch` | 157.0 | 12.1 | 10.1 | 5.4 | 13.0 | 8.4 | 3.4 | 209.4 |
| `shipped_cold_nvme` | 21.1 | 12.2 | 10.2 | 50.9 | 13.1 | 8.5 | 3.4 | 119.4 |
| `shipped_cold_nvme_prefetch` | 20.8 | 12.8 | 10.6 | 8.9 | 13.1 | 8.4 | 3.3 | 78.0 |
| `stock_warm` | 10.9 | 23.7 | 9.7 | 5.3 | 149.7 | 13.6 | 6.1 | 219.0 |
| `shipped_warm` | 7.7 | 9.9 | 9.8 | 5.3 | 10.0 | 8.1 | 2.3 | 53.1 |
| `native_warm` | 7.7 | 9.9 | 9.8 | 5.3 | 10.1 | 8.1 | 2.3 | 53.2 |
| `plan_apply` | 7.8 | 9.9 | 9.6 | 5.3 | 0.0 | 17.5 | 2.2 | 52.4 |
| `shipped_warm_eager` | 7.8 | 10.0 | 9.6 | 5.3 | 10.1 | 0.0 | 3.0 | 45.7 |
| `plan_save` | 7.8 | 9.9 | 9.7 | 5.4 | 10.1 | 8.1 | 2.3 | 53.3 |

Two things to know when reading the stage table:

- With the startup plan applied (`plan_apply`), vLLM does not print the line that ends the profile run, so that time is counted under CUDA graph capture.
- With the weights read in the background from the same disk (`shipped_cold_prefetch`), the API server's own imports wait for that disk, so the time moves from "Load weights" to "API server: Python imports".

## Runs left out

These starts downloaded the weights (the copy on the local NVMe disk was incomplete), so they are not model-on-disk starts:

- `shipped_cold_nvme_1` on gpu0: ready after 173.2 s, of which 98.8 s was the download
- `shipped_cold_nvme_1` on gpu1: ready after 172.8 s, of which 98.6 s was the download

## Reading the weight files with nothing in memory

| machine | disk | GB | seconds | MB/s |
|---|---|---|---|---|
| gpu0 | ebs | 19.3 | 146.3 | 132 |
| gpu1 | ebs | 19.3 | 146.4 | 132 |
| gpu0 | nvme (during a start) | 19.3 | 49.5 | 390 |
| gpu0 | nvme (during a start) | 19.3 | 50.3 | 384 |
| gpu1 | nvme (during a start) | 19.3 | 49.5 | 390 |
| gpu1 | nvme (during a start) | 19.3 | 50.3 | 384 |
