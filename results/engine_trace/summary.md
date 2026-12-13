# vLLM's scheduler log against the simulator

vLLM ran with a scheduler that logs every request it receives, every step it plans and when each step's results come back (experiments/llmd/sched_trace.py; scheduling itself is unchanged). One replica, the load generator sending straight to it, same workload as the one-replica validation runs. The rates in the headings are the load generator's settings; with this seed the requests arrive somewhat faster (480 and 600 requests in about 100 s).

## 4 requests/s (480 requests, 976 engine steps)

**Rule.** The simulator's planner, fed the log's events in order:

- steps planned identically (every request gets the same tokens): 974 of 976 (99.8%)
- requests whose prompt is cut into the same chunks: 479 of 480 (99.8%)
- requests that reuse the same number of cached tokens: 480 of 480 (100.0%)

First differences:

- request 443: vLLM [1152, 1728, 126] after 0 cached, simulator [1728, 1152, 126] after 0 cached

**Step time.** A step's time is taken from when the GPU could start it (it was planned, or the previous step came back) to when its results came back.

| | vLLM | simulator's formula |
|---|---|---|
| GPU time in all steps | 102.6 s | 101.1 s (-1.5%) |
| - in steps with a prefill chunk | 90.7 s | 90.2 s (-0.5%) |
| median decode-only step (24 sequences) | 32.8 ms | 31.5 ms |
| share of the run the GPU was in a step | 100% | |

**Time to first token** (after the warm-up tenth; the simulator is given the moments the requests reached the real scheduler):

| | vLLM p50 | simulator p50 | vLLM p99 | simulator p99 |
|---|---|---|---|---|
| client's time to first token | 1.17 s | 956 ms | 3.52 s | 2.77 s |
| inside the engine (reached scheduler to first token) | 1.05 s | 945 ms | 3.43 s | 2.76 s |
| - of which waiting to be planned | 506 ms | 345 ms | 2.71 s | 2.07 s |
| outside the engine (the rest) | 76 ms | 11 ms | 186 ms | 11 ms |

## 5 requests/s (600 requests, 743 engine steps)

**Rule.** The simulator's planner, fed the log's events in order:

- steps planned identically (every request gets the same tokens): 619 of 743 (83.3%)
- requests whose prompt is cut into the same chunks: 567 of 600 (94.5%)
- requests that reuse the same number of cached tokens: 597 of 600 (99.5%)

First differences:

- request 422: vLLM [576, 576, 1728, 126] after 0 cached, simulator [576, 1728, 576, 126] after 0 cached
- request 443: vLLM [576, 576, 1728, 126] after 0 cached, simulator [576, 1728, 576, 126] after 0 cached
- request 520: vLLM [1152, 1728, 126] after 0 cached, simulator [1728, 1152, 126] after 0 cached
- request 537: vLLM [1152, 576, 126] after 1152 cached, simulator [1152, 1728, 126] after 0 cached
- request 538: vLLM [1152, 576, 126] after 1152 cached, simulator [1728, 126] after 1152 cached

**Step time.** A step's time is taken from when the GPU could start it (it was planned, or the previous step came back) to when its results came back.

| | vLLM | simulator's formula |
|---|---|---|
| GPU time in all steps | 118.5 s | 115.1 s (-2.9%) |
| - in steps with a prefill chunk | 115.8 s | 112.4 s (-2.9%) |
| median decode-only step (37 sequences) | 36.0 ms | 36.5 ms |
| share of the run the GPU was in a step | 100% | |

**Time to first token** (after the warm-up tenth; the simulator is given the moments the requests reached the real scheduler):

| | vLLM p50 | simulator p50 | vLLM p99 | simulator p99 |
|---|---|---|---|---|
| client's time to first token | 9.24 s | 6.93 s | 15.23 s | 11.99 s |
| inside the engine (reached scheduler to first token) | 9.16 s | 6.92 s | 15.17 s | 11.98 s |
| - of which waiting to be planned | 8.52 s | 6.31 s | 14.47 s | 11.29 s |
| outside the engine (the rest) | 105 ms | 11 ms | 196 ms | 11 ms |

## Which cache rules the agreement depends on

The pool size and the number of layer groups are not fitted: vLLM prints both when it starts. Changing either makes the planner disagree with the log, so the log confirms them.

| planner | 4 req/s: identical steps | same cached tokens | 5 req/s: identical steps | same cached tokens |
|---|---|---|---|---|
| as used: vLLM's pool size and layer groups | 99.8% | 480 of 480 | 83.3% | 597 of 600 |
| no block pool (keep everything until the whole KV cache is rewritten) | 77.3% | 466 of 480 | 44.3% | 576 of 600 |
| pool with 2 Mamba groups instead of 3 | 78.8% | 474 of 480 | 47.5% | 591 of 600 |
| pool with 4 Mamba groups instead of 3 | 83.6% | 477 of 480 | 31.2% | 582 of 600 |
| pool 10% smaller | 93.6% | 478 of 480 | 31.2% | 588 of 600 |

## Step time measured on the log

Least squares over the 1,719 steps of all runs above: 21.2 ms + 67.7 us per prompt token (14,769 tokens/s) + 0.53 ms per decoding sequence. The simulator's constants, fitted to client latencies of other runs: 22.4 ms + 69.3 us (14,425 tokens/s) + 0.38 ms.

## The same workload on the other machine

The one-replica validation runs sent exactly these requests to replica 0 (through the router); the logged runs sent them to replica 1. Once a replica is saturated, a few percent of speed become tens of percent of waiting, which bounds how closely any model can predict latency there.

| req/s | all requests done, replica 0 | replica 1 (logged) | TTFT p50, replica 0 | replica 1 (logged) |
|---|---|---|---|---|
| 4 | 102.8 s | 102.7 s (-0.2%) | 0.98 s | 1.06 s (+9%) |
| 5 | 115.2 s | 118.5 s (+2.9%) | 6.75 s | 8.28 s (+23%) |

