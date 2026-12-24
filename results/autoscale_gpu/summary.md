# Real scale-out from one replica to two

Load steps up after 60 s; a threshold autoscaler watching replica 0 starts vLLM on replica 1 and adds it to llm-d once it answers. Times are seconds after the load started. "Slow" means time to first token above 1 s. Produced by `python3 -m experiments.analyze_demo`.

Waiting counts that an earlier version of the poll script recorded doubled are shown corrected.

| run | replica 1 | autoscaler fired | replica 1 ready | start-up (s) | back under the SLO | slow requests | failed | TTFT p50 (s) | TTFT p99 (s) | longest queue | served by replica 0 / 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `shipped_1` | Shipped compile caches | 76 | 133 | 57 | 133 | 72 of 2200 (3%) | 0 | 0.34 | 1.3 | 6 | 1349 / 851 |
| `shipped_2` | Shipped compile caches | 77 | 133 | 56 | 133 | 153 of 2200 (7%) | 0 | 0.34 | 1.5 | 5 | 1343 / 857 |
| `stock_1` | Stock vLLM | 76 | 223 | 147 | 223 | 461 of 2200 (21%) | 0 | 0.41 | 3.1 | 15 | 1570 / 630 |
| `stock_2` | Stock vLLM | 76 | 223 | 147 | 228 | 482 of 2200 (22%) | 0 | 0.43 | 3.3 | 14 | 1568 / 632 |

## Where replica 1's start-up time went

Seconds, from replica 1's own vLLM log (whole seconds, so stages can be off by one). The first column is the time from the autoscaler's decision to vLLM's first log line plus the time until the health check noticed the server: starting the process over SSH and importing Python modules.

| run | replica 1 | total | launch and imports | API server set-up | load weights | compile and profile the model | KV cache and CUDA graphs | warm-up and HTTP server |
|---|---|---|---|---|---|---|---|---|
| `shipped_1` | Shipped compile caches | 57 | 11 | 18 | 8 | 10 | 8 | 2 |
| `shipped_2` | Shipped compile caches | 56 | 9 | 19 | 8 | 10 | 9 | 1 |
| `stock_1` | Stock vLLM | 147 | 9 | 29 | 8 | 79 | 21 | 1 |
| `stock_2` | Stock vLLM | 147 | 10 | 28 | 8 | 79 | 20 | 2 |

In these runs vLLM ran without FlashInfer's sampling kernels (its log says they are disabled because no compiler is on the server's path), on every replica and in the routing runs too. The separate cold-start measurements ran with them, and there a stock start also compiles those kernels, so the stock start-up here is shorter than in that breakdown.
