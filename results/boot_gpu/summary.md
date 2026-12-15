# Real boots: from the accepted EC2 start request to the first token

Produced by `python3 -m experiments.analyze_boot`. Times are seconds after the start (or launch) request that EC2 accepted, mean ± sd over runs. Requests EC2 refused before it are counted apart, in the last column. Rows marked "Side experiment" ran with the disk throughput raised (see the disk column, the provisioned throughput of the stopped machine's disk; not recorded for new machines); they are not part of the report's table. The runs on other GPUs (`port_*`) are in their own section below.

| condition | what it is | runs | disk (MiB/s) | EC2 running (s) | SSH up (s) | vLLM launched (s) | healthy (s) | first token (s) | vLLM download (s) | AWS accept wait (s), not included |
|---|---|---|---|---|---|---|---|---|---|---|
| `stock_ebs` | Stock vLLM, model on the network disk (EBS) | 3 | 125 | 8.2 ± 1.3 | 17.5 ± 0.7 | 17.3 ± 0.9 | 394.0 ± 1.8 | 394.1 ± 1.8 | - | 1.6 ± 0.2 |
| `shipped_ebs` | Shipped compile caches, model on EBS | 3 | 125 | 7.7 ± 0.6 | 16.5 ± 1.3 | 16.7 ± 0.9 | 232.8 ± 0.9 | 232.9 ± 0.9 | - | 1.6 ± 0.1 |
| `shipped_nvmedl` | Shipped caches; vLLM downloads the model to the empty local NVMe | 3 | 125 | 9.5 ± 0.9 | 17.9 ± 0.2 | 21.8 ± 0.3 | 197.2 ± 0.6 | 197.3 ± 0.6 | 101.0 ± 0.5 | 1.5 ± 0.1 |
| `shipped_nvmedl_prefetch` | Shipped caches; a helper downloads the model from launch | 3 | 125 | 9.4 ± 1.2 | 17.3 ± 1.2 | 21.7 ± 1.2 | 166.2 ± 2.4 | 166.2 ± 2.4 | 55.5 ± 1.5 | 1.8 ± 0.3 |
| `best_fresh` | Shipped caches, helper download, text-only, Python files read ahead | 3 | 125 | 8.8 ± 1.4 | 17.4 ± 1.5 | 20.9 ± 0.5 | 154.8 ± 0.9 | 154.8 ± 0.9 | 52.2 ± 2.3 | 1.7 ± 0.1 |
| `best_ebs` | Shipped caches, text-only, Python files then weights read ahead from EBS (as start_best.sh) | 3 | 125 | 7.9 ± 0.2 | 17.9 ± 0.8 | 18.5 ± 1.0 | 222.7 ± 2.0 | 222.7 ± 2.0 | - | 1.5 ± 0.2 |
| `ami_lazy` | New machine from an image, disk loaded lazily from S3 | 2 | - | 7.5 ± 1.5 | 52.1 ± 2.4 | 62.6 ± 2.3 | 2963.3 ± 149.5 | 2963.3 ± 149.5 | - | 74.6 ± 102.6 |
| `ami_initrate` | New machine from an image, volume initialization at 300 MiB/s | 2 | - | 7.5 ± 0.7 | 44.6 ± 17.9 | 53.0 ± 16.3 | 377.1 ± 24.9 | 377.2 ± 24.9 | - | 2.7 ± 0.1 |
| `ami_fsr` | New machine from an image, Fast Snapshot Restore | 2 | - | 8.6 ± 0.0 | 21.0 ± 3.0 | 22.0 ± 2.4 | 245.3 ± 3.5 | 245.4 ± 3.5 | - | 2.4 ± 0.4 |
| `stock_ebsfast` | Side experiment: as stock_ebs, disk throughput raised | 3 | 750 | 9.2 ± 1.8 | 19.0 ± 1.7 | 18.8 ± 2.3 | 314.5 ± 2.1 | 314.5 ± 2.1 | - | 2.1 ± 0.9 |
| `best_ebsfast` | Side experiment: as best_ebs, disk throughput raised | 3 | 750 | 9.8 ± 1.7 | 17.0 ± 0.7 | 17.6 ± 1.1 | 80.3 ± 1.5 | 80.4 ± 1.5 | - | 1.7 ± 0.1 |

## Runs with retries

- `ami_lazy_1`: 5 requests, 147.2 s from the first to the one EC2 accepted.
- `port_g6` (other GPUs, not in the boot table): 5 requests, 144.7 s from the first to the one EC2 accepted.
- Every other run (30) was accepted at the first request; its accept wait (1.3 to 3.1 s) is the time the start call itself took to return.

## Model download to the empty local NVMe (the helper)

- `best_fresh`: 3 downloads of 19.33 GB in 114.5 ± 1.4 s, 168.8 ± 2.0 MB/s.
- `shipped_nvmedl_prefetch`: 3 downloads of 19.33 GB in 114.9 ± 1.5 s, 168.3 ± 2.1 MB/s.

## For the report's boot table (seconds after the accepted request)

| row | condition | runs | SSH (s) | healthy (s) | 1st token (s) |
|---|---|---|---|---|---|
| Stopped machine, stock, EBS | `stock_ebs` | 3 | 17.5 ± 0.7 | 394.0 ± 1.8 | 394.1 ± 1.8 |
| shipped caches | `shipped_ebs` | 3 | 16.5 ± 1.3 | 232.8 ± 0.9 | 232.9 ± 0.9 |
| + download to NVMe by vLLM | `shipped_nvmedl` | 3 | 17.9 ± 0.2 | 197.2 ± 0.6 | 197.3 ± 0.6 |
| + download helper from launch | `shipped_nvmedl_prefetch` | 3 | 17.3 ± 1.2 | 166.2 ± 2.4 | 166.2 ± 2.4 |
| + text-only, Python read ahead | `best_fresh` | 3 | 17.4 ± 1.5 | 154.8 ± 0.9 | 154.8 ± 0.9 |
| New machine, image, lazy disk | `ami_lazy` | 2 | 52.1 ± 2.4 | 2963.3 ± 149.5 | 2963.3 ± 149.5 |
| init. rate 300 MiB/s | `ami_initrate` | 2 | 44.6 ± 17.9 | 377.1 ± 24.9 | 377.2 ± 24.9 |
| Fast Snapshot Restore | `ami_fsr` | 2 | 21.0 ± 3.0 | 245.3 ± 3.5 | 245.4 ± 3.5 |

## vLLM's own stages in those starts (mean seconds)

| condition | what it is | runs | API server: Python imports | API server: config, tokenizer | Engine process: imports, CUDA | Load weights | Profile run and JIT compilation | CUDA graph capture | Finish: KV cache, HTTP server | CPU side: until weights load | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `stock_ebs` | Stock vLLM, model on the network disk (EBS) | 3 | 20.8 | 26.9 | 10.2 | 145.2 | 152.4 | 13.8 | 7.3 | 58.0 ± 0.4 | 376.7 ± 1.0 |
| `shipped_ebs` | Shipped compile caches, model on EBS | 3 | 20.6 | 14.9 | 10.2 | 145.4 | 13.2 | 8.4 | 3.4 | 45.7 ± 0.2 | 216.1 ± 0.3 |
| `shipped_nvmedl` | Shipped caches; vLLM downloads the model to the empty local NVMe | 3 | 20.6 | 13.0 | 10.1 | 106.5 | 13.4 | 8.4 | 3.5 | 43.7 ± 0.6 | 175.5 ± 0.7 |
| `shipped_nvmedl_prefetch` | Shipped caches; a helper downloads the model from launch | 3 | 32.3 | 12.9 | 12.0 | 62.2 | 13.3 | 8.4 | 3.4 | 57.2 ± 0.8 | 144.4 ± 1.2 |
| `best_fresh` | Shipped caches, helper download, text-only, Python files read ahead | 3 | 46.2 | 6.9 | 9.9 | 57.2 | 3.0 | 8.1 | 2.6 | 62.9 ± 1.6 | 133.8 ± 0.6 |
| `best_ebs` | Shipped caches, text-only, Python files then weights read ahead from EBS (as start_best.sh) | 3 | 44.9 | 7.8 | 9.7 | 129.0 | 2.5 | 8.0 | 2.3 | 62.5 ± 0.7 | 204.2 ± 1.2 |
| `ami_lazy` | New machine from an image, disk loaded lazily from S3 | 2 | 166.6 | 39.3 | 16.5 | 2570.8 | 77.4 | 13.3 | 16.9 | 222.3 ± 0.5 | 2900.6 ± 151.8 |
| `ami_initrate` | New machine from an image, volume initialization at 300 MiB/s | 2 | 93.0 | 26.2 | 10.9 | 168.7 | 13.3 | 8.4 | 3.5 | 130.2 ± 42.0 | 324.2 ± 8.6 |
| `ami_fsr` | New machine from an image, Fast Snapshot Restore | 2 | 27.3 | 13.6 | 10.3 | 145.3 | 13.9 | 8.6 | 4.2 | 51.2 ± 0.2 | 223.3 ± 1.1 |
| `stock_ebsfast` | Side experiment: as stock_ebs, disk throughput raised | 3 | 20.8 | 27.1 | 10.0 | 64.9 | 151.6 | 13.8 | 7.5 | 57.9 ± 0.1 | 295.7 ± 0.8 |
| `best_ebsfast` | Side experiment: as best_ebs, disk throughput raised | 3 | 21.1 | 10.3 | 9.4 | 9.0 | 2.5 | 8.0 | 2.3 | 40.9 ± 1.5 | 62.8 ± 1.3 |

## Other GPUs: the shipped L40S compile caches

Each machine is new, launched from the same image. Each pair is "with the L40S caches from the image / same machine after clearing them" (page cache dropped before the second start). The two starts read a disk in different states, so the time to compare is vLLM's "init engine" (profile, compile, warm-up). "yes" under healthy means /health answered and one request got its first token; the output itself was not checked.

| GPU | run | healthy | init engine (s) | load weights (s) | launch to healthy (s) |
|---|---|---|---|---|---|
| A10G (g5.xlarge) | `port_g5` | yes / yes | 216.4 / 213.5 | 185.8 / 142.9 | 525.5 / 423.2 |
| L4 (g6.xlarge) | `port_g6` | yes / yes | 32.9 / 178.0 | 177.4 / 142.7 | 332.2 / 383.8 |
| A10G (g5.xlarge) | `failed_14dec/port_g5` | no / no | - / - | 2539.2 / 142.7 | - / - |

- `port_g5`, A10G (g5.xlarge): cache files written by the start with the L40S caches: ~/.cache/flashinfer 9, ~/.triton/cache 1326 (171 Triton cache entries). vLLM options of both starts: `--max-model-len 4096 --gpu-memory-utilization 0.95 --max-num-seqs 16`.
- `port_g6`, L4 (g6.xlarge): cache files written by the start with the L40S caches: ~/.triton/cache 16 (2 Triton cache entries). vLLM options of both starts: `--max-model-len 4096 --gpu-memory-utilization 0.95 --max-num-seqs 16`.
- `failed_14dec/port_g5`, A10G (g5.xlarge): cache files written by the start with the L40S caches: ~/.cache/flashinfer 9, ~/.triton/cache 982 (128 Triton cache entries). vLLM options of both starts: `--max-model-len 4096 --gpu-memory-utilization 0.95`. `port_g5.failed.json` failed with `ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (72)`. `port_g5_stock.json` failed with `ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (72)`.

## CPU-side fixes (page cache dropped, gpu0; mean seconds per stage)

| condition | what it is | runs | API server: Python imports | API server: config, tokenizer | Engine process: imports, CUDA | Load weights | Profile run and JIT compilation | CUDA graph capture | Finish: KV cache, HTTP server | CPU side: until weights load | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `best` | Shipped caches, model on NVMe read in the background | 3 | 20.3 | 12.6 | 10.0 | 10.0 | 13.2 | 8.4 | 3.4 | 43.0 ± 0.1 | 78.0 ± 0.6 |
| `best_textonly` | + text-only (--language-model-only) | 3 | 20.6 | 8.3 | 9.7 | 14.8 | 5.5 | 8.4 | 3.4 | 38.6 ± 0.1 | 70.7 ± 0.0 |
| `best_textonly_pyprefetch` | + Python files read ahead | 3 | 44.8 | 6.2 | 8.9 | 4.8 | 2.5 | 8.0 | 2.2 | 59.9 ± 0.0 | 77.5 ± 0.0 |
| `shipped_cold_textonly` | Shipped caches, model on EBS, text-only | 3 | 20.3 | 8.0 | 9.3 | 138.2 | 5.5 | 8.3 | 3.4 | 37.7 ± 0.2 | 193.2 ± 0.2 |

## Other models (one L40S, model on NVMe; mean seconds per stage)

| condition | what it is | runs | API server: Python imports | API server: config, tokenizer | Engine process: imports, CUDA | Load weights | Profile run and JIT compilation | CUDA graph capture | Finish: KV cache, HTTP server | CPU side: until weights load | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `qwen3-8b_stock_cold` | Qwen/Qwen3-8B (max len 32768): no compile caches, page cache dropped | 2 | 20.9 | 12.1 | 9.8 | 47.2 | 102.9 | 8.7 | 7.3 | 42.8 ± 0.4 | 209.0 ± 1.8 |
| `qwen3-8b_native_cold` | Qwen/Qwen3-8B (max len 32768): own compile caches, page cache dropped | 2 | 20.5 | 2.7 | 9.9 | 44.9 | 7.1 | 8.2 | 7.2 | 33.0 ± 0.1 | 100.4 ± 0.2 |
| `qwen3-8b_native_warm` | Qwen/Qwen3-8B (max len 32768): own compile caches, files in memory | 2 | 7.7 | 2.6 | 8.1 | 4.5 | 1.9 | 7.4 | 2.3 | 18.4 ± 0.0 | 34.6 ± 0.1 |
| `qwen3_5-27b-fp8_stock_cold` | Qwen/Qwen3.5-27B-FP8 (max len 16384): no compile caches, page cache dropped | 2 | 20.7 | 27.1 | 9.6 | 83.1 | 153.3 | 26.8 | 7.4 | 57.5 ± 0.3 | 328.1 ± 0.2 |
| `qwen3_5-27b-fp8_native_cold` | Qwen/Qwen3.5-27B-FP8 (max len 16384): own compile caches, page cache dropped | 2 | 20.9 | 12.6 | 9.6 | 82.6 | 15.8 | 21.3 | 3.7 | 43.1 ± 0.0 | 166.4 ± 0.3 |
| `qwen3_5-27b-fp8_native_warm` | Qwen/Qwen3.5-27B-FP8 (max len 16384): own compile caches, files in memory | 2 | 15.2 | 11.6 | 9.6 | 55.5 | 13.2 | 21.1 | 2.9 | 36.3 ± 0.2 | 129.0 ± 0.2 |
| `qwen3_5-35b-a3b-fp8_stock_cold` | Qwen/Qwen3.5-35B-A3B-FP8 (max len 8192): no compile caches, page cache dropped | 2 | 20.7 | 27.0 | 9.6 | 100.0 | 154.5 | 27.4 | 7.4 | 57.3 ± 0.4 | 346.6 ± 1.6 |
| `qwen3_5-35b-a3b-fp8_native_cold` | Qwen/Qwen3.5-35B-A3B-FP8 (max len 8192): own compile caches, page cache dropped | 2 | 21.0 | 12.8 | 9.7 | 99.6 | 15.1 | 16.9 | 3.6 | 43.4 ± 0.3 | 178.6 ± 0.0 |
| `qwen3_5-35b-a3b-fp8_native_warm` | Qwen/Qwen3.5-35B-A3B-FP8 (max len 8192): own compile caches, files in memory | 2 | 16.8 | 11.8 | 9.5 | 90.8 | 15.1 | 16.9 | 3.6 | 38.1 ± 0.2 | 164.5 ± 0.6 |

Left out of both tables: `filelist_probe`, 1 start, the start used to list the files a start reads.
