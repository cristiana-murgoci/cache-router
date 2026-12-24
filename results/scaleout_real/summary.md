# Real scale-out from one replica to two

The load generator sends 1.5 requests/s for 60 s, then 5 requests/s, 3500 requests in all. A threshold autoscaler polls replica 0's queue (vLLM's waiting requests) about every 2 s and starts replica 1 when more than 2 requests wait at two polls in a row; llm-d gets replica 1 once it answers /health. Replica 1's machine was stopped before every run, and the autoscaler's decision starts it through EC2 (BOOT=1), so its start includes the EC2 start, the boot, and an empty page cache. Times are seconds after the load started. "Slow" means time to first token (TTFT) above 1 s, among answered requests; failed requests are counted apart. "Joined" is when the autoscaler wrote replica 1 into llm-d's endpoints file (older runs: when it answered). The longest queue is the most requests waiting on replica 0 at any poll. Produced by `python3 -m experiments.analyze_demo`.

Waiting counts that an earlier version of the poll script recorded doubled are shown corrected, and so is the rule's limit, which that script applied to the doubled count.

## Every run

| run | replica 1 | autoscaler fired | replica 1 joined | decision to healthy (s) | back under the SLO | slow requests | slow: sent before / after joining | failed | TTFT p50 (s) | TTFT p99 (s) | longest queue | served by replica 0 / 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `stock_1` | Stock vLLM | 75 | 474 | 399 | 479 | 1849 of 3500 (53%) | 1837 of 2187 (84%) / 12 of 1313 (1%) | 0 | 1.21 | 10.9 | 53 | 2858 / 642 |
| `stock_2` | Stock vLLM | 75 | 471 | 396 | 471 | 1599 of 3500 (46%) | 1595 of 2169 (74%) / 4 of 1331 (0%) | 0 | 0.82 | 6.8 | 33 | 2857 / 643 |
| `stock_3` | Stock vLLM | 75 | 470 | 395 | 470 | 1800 of 3500 (51%) | 1800 of 2164 (83%) / 0 of 1336 (0%) | 0 | 1.10 | 8.8 | 43 | 2844 / 656 |
| `stock_4` | Stock vLLM | 75 | 472 | 398 | 472 | 1657 of 3500 (47%) | 1653 of 2178 (76%) / 4 of 1322 (0%) | 0 | 0.84 | 6.3 | 34 | 2856 / 644 |
| `stock_5` | Stock vLLM | 75 | 472 | 397 | 472 | 1747 of 3500 (50%) | 1746 of 2176 (80%) / 1 of 1324 (0%) | 0 | 1.00 | 8.9 | 42 | 2844 / 656 |
| `shipped_1` | Shipped compile caches | 76 | 314 | 238 | 314 | 1038 of 3500 (30%) | 1038 of 1408 (74%) / 0 of 2092 (0%) | 0 | 0.41 | 7.0 | 38 | 2450 / 1050 |
| `shipped_2` | Shipped compile caches | 76 | 314 | 239 | 314 | 1065 of 3499 (30%) | 1065 of 1410 (76%) / 0 of 2089 (0%) | 1 | 0.42 | 6.7 | 32 | 2438 / 1061 |
| `shipped_3` | Shipped compile caches | 75 | 312 | 236 | 312 | 1153 of 3500 (33%) | 1152 of 1396 (83%) / 1 of 2104 (0%) | 0 | 0.42 | 7.2 | 35 | 2435 / 1065 |
| `shipped_4` | Shipped compile caches | 75 | 312 | 237 | 312 | 1146 of 3500 (33%) | 1142 of 1399 (82%) / 4 of 2101 (0%) | 0 | 0.43 | 6.7 | 34 | 2433 / 1067 |
| `shipped_5` | Shipped compile caches | 76 | 313 | 238 | 313 | 1154 of 3500 (33%) | 1152 of 1404 (82%) / 2 of 2096 (0%) | 0 | 0.43 | 7.0 | 35 | 2442 / 1058 |
| `best_1` | Shipped caches, text-only, files read ahead | 75 | 301 | 225 | 300 | 896 of 3500 (26%) | 896 of 1328 (67%) / 0 of 2172 (0%) | 0 | 0.38 | 4.6 | 22 | 2408 / 1092 |
| `best_2` | Shipped caches, text-only, files read ahead | 75 | 303 | 228 | 303 | 863 of 3500 (25%) | 861 of 1336 (64%) / 2 of 2164 (0%) | 0 | 0.40 | 4.0 | 18 | 2397 / 1103 |
| `best_3` | Shipped caches, text-only, files read ahead | 75 | 298 | 223 | 298 | 947 of 3500 (27%) | 946 of 1320 (72%) / 1 of 2180 (0%) | 0 | 0.40 | 5.0 | 26 | 2385 / 1115 |
| `best_4` | Shipped caches, text-only, files read ahead | 75 | 299 | 223 | 299 | 1073 of 3500 (31%) | 1064 of 1321 (81%) / 9 of 2179 (0%) | 0 | 0.41 | 7.3 | 36 | 2380 / 1120 |
| `best_5` | Shipped caches, text-only, files read ahead | 76 | 300 | 224 | 305 | 1048 of 3500 (30%) | 1033 of 1327 (78%) / 15 of 2173 (1%) | 0 | 0.41 | 8.0 | 40 | 2397 / 1103 |

## Mean ± sd per condition

Over the runs of each condition; sd is the sample standard deviation (n - 1). Shares of slow requests are worked out per run, then averaged.

| replica 1 | runs | decision to healthy (s) | slow | slow, sent before joining | slow, sent after joining | TTFT p99 (s) | longest queue | failed per run |
|---|---|---|---|---|---|---|---|---|
| Stock vLLM | 5 | 397.0 ± 1.4 | 49.4 ± 2.9% | 79.4 ± 4.5% | 0.3 ± 0.4% | 8.35 ± 1.84 | 41.0 ± 8.1 | 0.0 ± 0.0 |
| Shipped compile caches | 5 | 237.4 ± 1.0 | 31.8 ± 1.6% | 79.1 ± 4.1% | 0.1 ± 0.1% | 6.90 ± 0.23 | 34.8 ± 2.2 | 0.2 ± 0.4 |
| Shipped caches, text-only, files read ahead | 5 | 224.7 ± 1.9 | 27.6 ± 2.6% | 72.4 ± 6.8% | 0.2 ± 0.3% | 5.80 ± 1.75 | 28.4 ± 9.3 | 0.0 ± 0.0 |

## Where replica 1's start-up time went: machine and vLLM

Seconds, from boot_<run>.json (laptop clock) and the events file. The four parts add up to the decision-to-healthy time.

* EC2 start request → running: from just before the first EC2 start request (refused requests are retried and count here) to the first EC2 status poll, about once a second, that said running.
* running → SSH: to the first SSH login that worked (tried about once a second).
* SSH → vLLM launched: to when the SSH command that launches vLLM in the background came back ("best" also starts its read-ahead there).
* vLLM launched → healthy: the rest of the decision-to-healthy time, up to the autoscaler's first /health poll that got an answer (polled every 2-3 s). It also holds the short gap between the decision and the first EC2 request, whose clock time was not saved (a few local commands, well under a second).

| run | replica 1 | EC2 start request → running | running → SSH | SSH → vLLM launched | vLLM launched → healthy | decision to healthy |
|---|---|---|---|---|---|---|
| `stock_1` | Stock vLLM | 9.7 | 10.7 | 1.2 | 377.3 | 398.9 |
| `stock_2` | Stock vLLM | 8.5 | 11.0 | 1.0 | 375.9 | 396.5 |
| `stock_3` | Stock vLLM | 9.8 | 8.5 | 1.7 | 375.0 | 395.0 |
| `stock_4` | Stock vLLM | 8.4 | 9.7 | 1.6 | 377.9 | 397.7 |
| `stock_5` | Stock vLLM | 8.4 | 10.6 | 0.6 | 377.5 | 397.1 |
| `shipped_1` | Shipped compile caches | 11.3 | 7.7 | 1.5 | 217.3 | 237.7 |
| `shipped_2` | Shipped compile caches | 9.9 | 12.2 | 0.2 | 216.6 | 238.9 |
| `shipped_3` | Shipped compile caches | 9.8 | 8.0 | 1.6 | 216.9 | 236.3 |
| `shipped_4` | Shipped compile caches | 10.0 | 9.1 | 1.8 | 215.8 | 236.7 |
| `shipped_5` | Shipped compile caches | 9.8 | 10.7 | 0.3 | 216.9 | 237.6 |
| `best_1` | Shipped caches, text-only, files read ahead | 9.6 | 9.5 | 1.1 | 205.1 | 225.3 |
| `best_2` | Shipped caches, text-only, files read ahead | 10.1 | 11.4 | 1.3 | 205.0 | 227.8 |
| `best_3` | Shipped caches, text-only, files read ahead | 8.1 | 9.0 | 1.8 | 204.1 | 223.0 |
| `best_4` | Shipped caches, text-only, files read ahead | 8.4 | 9.0 | 1.9 | 204.1 | 223.3 |
| `best_5` | Shipped caches, text-only, files read ahead | 8.2 | 9.1 | 1.5 | 205.5 | 224.3 |

Mean ± sd per condition:

| replica 1 | runs | EC2 start request → running | running → SSH | SSH → vLLM launched | vLLM launched → healthy | decision to healthy |
|---|---|---|---|---|---|---|
| Stock vLLM | 5 | 9.0 ± 0.7 | 10.1 ± 1.0 | 1.2 ± 0.5 | 376.7 ± 1.2 | 397.0 ± 1.4 |
| Shipped compile caches | 5 | 10.1 ± 0.7 | 9.5 ± 1.9 | 1.1 ± 0.8 | 216.7 ± 0.5 | 237.4 ± 1.0 |
| Shipped caches, text-only, files read ahead | 5 | 8.9 ± 0.9 | 9.6 ± 1.1 | 1.5 ± 0.3 | 204.8 ± 0.6 | 224.7 ± 1.9 |

## Where replica 1's start-up time went: stages of its vLLM log

Seconds, from replica 1's own vLLM log (whole seconds, so stages can be off by one); stage lengths are differences within that one log. The first three columns are the machine's part (previous section). "vLLM launch, imports and health poll" is the rest of the start that the log does not cover: launching the process, importing Python modules before vLLM's first stamped log line, and the time until the autoscaler's health poll noticed the server.

| run | replica 1 | total | EC2 start | boot to SSH | launch over SSH | vLLM launch, imports and health poll | API server set-up | load weights | compile and profile the model | KV cache and CUDA graphs | warm-up and HTTP server |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `stock_1` | Stock vLLM | 399 | 10 | 11 | 1 | 22 | 34 | 148 | 152 | 14 | 7 |
| `stock_2` | Stock vLLM | 396 | 8 | 11 | 1 | 22 | 33 | 149 | 152 | 13 | 7 |
| `stock_3` | Stock vLLM | 395 | 10 | 8 | 2 | 23 | 33 | 149 | 150 | 13 | 7 |
| `stock_4` | Stock vLLM | 398 | 8 | 10 | 2 | 24 | 34 | 148 | 152 | 14 | 6 |
| `stock_5` | Stock vLLM | 397 | 8 | 11 | 1 | 24 | 34 | 148 | 151 | 14 | 7 |
| `shipped_1` | Shipped compile caches | 238 | 11 | 8 | 1 | 23 | 21 | 149 | 13 | 8 | 3 |
| `shipped_2` | Shipped compile caches | 239 | 10 | 12 | 0 | 22 | 22 | 149 | 13 | 8 | 3 |
| `shipped_3` | Shipped compile caches | 236 | 10 | 8 | 2 | 22 | 22 | 149 | 13 | 8 | 3 |
| `shipped_4` | Shipped compile caches | 237 | 10 | 9 | 2 | 21 | 22 | 148 | 13 | 9 | 3 |
| `shipped_5` | Shipped compile caches | 238 | 10 | 11 | 0 | 23 | 22 | 148 | 13 | 8 | 3 |
| `best_1` | Shipped caches, text-only, files read ahead | 225 | 10 | 10 | 1 | 46 | 14 | 133 | 2 | 8 | 2 |
| `best_2` | Shipped caches, text-only, files read ahead | 228 | 10 | 11 | 1 | 46 | 14 | 132 | 3 | 8 | 2 |
| `best_3` | Shipped caches, text-only, files read ahead | 223 | 8 | 9 | 2 | 45 | 14 | 132 | 3 | 8 | 2 |
| `best_4` | Shipped caches, text-only, files read ahead | 223 | 8 | 9 | 2 | 46 | 14 | 132 | 3 | 8 | 1 |
| `best_5` | Shipped caches, text-only, files read ahead | 224 | 8 | 9 | 1 | 47 | 15 | 131 | 3 | 8 | 2 |

None of these 15 logs of replica 1 says that FlashInfer's kernels are disabled.
