# Simulator against the real testbed

Produced by `python3 -m experiments.validate_sim`. Each real run is replayed with the same arrival times, applications and prompt lengths. TTFT and decode numbers leave out the first 10% of each run. "Decode" is the time from the first token to the last. "Same hit or miss" is the share of requests for which the simulator and vLLM agree on whether cached prompt tokens were reused.

## Engine-step model (sim/stepengine.py)

| run | setup | req/s | requests | TTFT p50 real (s) | sim | error | TTFT p99 real (s) | sim | error | decode p50 real (s) | sim | cached tokens real | sim | same hit or miss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `llmd_r1_s1_n1` (fitted) | 1 replica | 1 | 108 | 0.256 | 0.252 | -2% | 0.473 | 0.470 | -1% | 1.84 | 1.81 | 26.3% | 26.3% | 100% |
| `llmd_r2_s1_n1` (fitted) | 1 replica | 2 | 216 | 0.317 | 0.316 | -0% | 0.643 | 0.658 | +2% | 2.41 | 2.40 | 31.9% | 31.9% | 100% |
| `llmd_r3_s1_n1` (fitted) | 1 replica | 3 | 324 | 0.371 | 0.375 | +1% | 1.033 | 1.061 | +3% | 3.22 | 3.33 | 33.7% | 33.7% | 100% |
| `llmd_r4_s1_n1` (fitted) | 1 replica | 4 | 432 | 1.065 | 0.994 | -7% | 3.592 | 2.798 | -22% | 7.75 | 7.67 | 34.1% | 34.1% | 100% |
| `llmd_r5_s1_n1` (fitted) | 1 replica | 5 | 540 | 7.100 | 6.968 | -2% | 12.081 | 12.030 | -0% | 10.86 | 10.89 | 34.3% | 34.1% | 100% |
| `llmd_r6_s1_n1` (fitted) | 1 replica | 6 | 648 | 19.622 | 20.874 | +6% | 26.176 | 28.478 | +9% | 10.74 | 10.88 | 34.6% | 34.2% | 99% |
| `llmd_r4_s1_n2` | 2 replicas, llm-d | 4 | 432 | 0.312 | 0.296 | -5% | 0.799 | 0.647 | -19% | 2.32 | 2.32 | 34.2% | 34.1% | 96% |
| `llmd_r4_s2_n2` | 2 replicas, llm-d | 4 | 432 | 0.255 | 0.237 | -7% | 0.650 | 0.682 | +5% | 2.26 | 2.20 | 33.8% | 34.2% | 96% |
| `llmd_r4_s3_n2` | 2 replicas, llm-d | 4 | 432 | 0.238 | 0.231 | -3% | 0.780 | 0.666 | -15% | 2.03 | 2.01 | 34.3% | 34.7% | 97% |
| `llmd_r7_s1_n2` | 2 replicas, llm-d | 7 | 756 | 0.472 | 0.477 | +1% | 1.575 | 1.383 | -12% | 3.61 | 3.63 | 34.5% | 34.2% | 91% |
| `llmd_r7_s2_n2` | 2 replicas, llm-d | 7 | 756 | 0.391 | 0.436 | +11% | 1.098 | 1.137 | +4% | 3.51 | 3.55 | 34.7% | 33.8% | 90% |
| `llmd_r7_s3_n2` | 2 replicas, llm-d | 7 | 756 | 0.389 | 0.419 | +8% | 1.151 | 1.243 | +8% | 3.25 | 3.26 | 34.6% | 34.4% | 92% |
| `loadonly_r4_s1_n2` | 2 replicas, load-only | 4 | 432 | 0.337 | 0.348 | +3% | 0.876 | 0.905 | +3% | 2.35 | 2.28 | 31.8% | 32.0% | 93% |
| `loadonly_r4_s2_n2` | 2 replicas, load-only | 4 | 432 | 0.341 | 0.349 | +2% | 0.783 | 0.835 | +7% | 2.22 | 2.17 | 31.4% | 31.1% | 93% |
| `loadonly_r4_s3_n2` | 2 replicas, load-only | 4 | 432 | 0.305 | 0.287 | -6% | 0.762 | 0.889 | +17% | 1.99 | 1.94 | 31.4% | 31.8% | 91% |
| `loadonly_r7_s1_n2` | 2 replicas, load-only | 7 | 756 | 0.453 | 0.486 | +7% | 1.464 | 1.432 | -2% | 3.45 | 3.65 | 34.1% | 33.8% | 90% |
| `loadonly_r7_s2_n2` | 2 replicas, load-only | 7 | 756 | 0.464 | 0.472 | +2% | 1.447 | 1.173 | -19% | 3.72 | 3.57 | 33.7% | 33.2% | 93% |
| `loadonly_r7_s3_n2` | 2 replicas, load-only | 7 | 756 | 0.421 | 0.459 | +9% | 1.233 | 1.306 | +6% | 3.22 | 3.27 | 34.2% | 33.5% | 92% |
| `run1` | 2 replicas, llm-d | 2 | 216 | 0.209 | 0.213 | +2% | 0.429 | 0.501 | +17% | 0.36 | 0.35 | 29.2% | 29.5% |  |

Over the 13 runs this model was not fitted to: median absolute error 5% for the p50 (worst 11%), 8% for the p99 (worst 19%); cached-token share off by 0.4 points at the median (worst 1.0).

## Inside the engine: vLLM's own counters against the simulator

Mean seconds per request, over every request of the run. "Waiting" is the time from when the engine sees a request (when the step in progress returns) until its scheduler first gives it budget, "prefill" from then to the first token, "decode" from the first token to the last (vLLM's `request_queue_time`, `request_prefill_time` and `request_decode_time`).

| run | setup | req/s | waiting real (s) | sim | prefill real (s) | sim | decode real (s) | sim |
|---|---|---|---|---|---|---|---|---|
| `llmd_r1_s1_n1` (fitted) | 1 replica | 1 | 0.004 | 0.005 | 0.252 | 0.264 | 1.87 | 1.84 |
| `llmd_r2_s1_n1` (fitted) | 1 replica | 2 | 0.012 | 0.012 | 0.285 | 0.287 | 2.47 | 2.48 |
| `llmd_r3_s1_n1` (fitted) | 1 replica | 3 | 0.035 | 0.037 | 0.342 | 0.354 | 3.57 | 3.71 |
| `llmd_r4_s1_n1` (fitted) | 1 replica | 4 | 0.667 | 0.543 | 0.528 | 0.517 | 7.34 | 7.49 |
| `llmd_r5_s1_n1` (fitted) | 1 replica | 5 | 6.460 | 6.388 | 0.646 | 0.643 | 10.22 | 10.21 |
| `llmd_r6_s1_n1` (fitted) | 1 replica | 6 | 15.332 | 16.513 | 0.636 | 0.649 | 10.34 | 10.46 |
| `llmd_r4_s1_n2` | 2 replicas, llm-d | 4 | 0.011 | 0.009 | 0.281 | 0.281 | 2.37 | 2.39 |
| `llmd_r4_s2_n2` | 2 replicas, llm-d | 4 | 0.005 | 0.006 | 0.263 | 0.259 | 2.28 | 2.23 |
| `llmd_r4_s3_n2` | 2 replicas, llm-d | 4 | 0.006 | 0.004 | 0.258 | 0.251 | 2.12 | 2.09 |
| `llmd_r7_s1_n2` | 2 replicas, llm-d | 7 | 0.101 | 0.085 | 0.392 | 0.399 | 4.35 | 4.21 |
| `llmd_r7_s2_n2` | 2 replicas, llm-d | 7 | 0.037 | 0.046 | 0.353 | 0.367 | 3.68 | 3.67 |
| `llmd_r7_s3_n2` | 2 replicas, llm-d | 7 | 0.042 | 0.049 | 0.344 | 0.353 | 3.44 | 3.45 |
| `loadonly_r4_s1_n2` | 2 replicas, load-only | 4 | 0.021 | 0.022 | 0.311 | 0.318 | 2.41 | 2.38 |
| `loadonly_r4_s2_n2` | 2 replicas, load-only | 4 | 0.012 | 0.016 | 0.308 | 0.313 | 2.25 | 2.19 |
| `loadonly_r4_s3_n2` | 2 replicas, load-only | 4 | 0.009 | 0.011 | 0.283 | 0.282 | 2.09 | 2.03 |
| `loadonly_r7_s1_n2` | 2 replicas, load-only | 7 | 0.082 | 0.088 | 0.388 | 0.408 | 4.05 | 4.24 |
| `loadonly_r7_s2_n2` | 2 replicas, load-only | 7 | 0.070 | 0.057 | 0.386 | 0.385 | 3.75 | 3.71 |
| `loadonly_r7_s3_n2` | 2 replicas, load-only | 7 | 0.058 | 0.066 | 0.361 | 0.375 | 3.37 | 3.42 |

## Engine steps: vLLM's own count against the simulator

vLLM counts every engine step that produced a token. "Finishing a prefill" are the steps in which some request got its first token. No constant was fitted to these counts: the timing constants were fitted to latencies only, so this checks that the simulated engine does the same amount of work in the same number of steps.

| run | setup | req/s | steps real | sim | error | finishing a prefill real | sim |
|---|---|---|---|---|---|---|---|
| `llmd_r1_s1_n1` (fitted) | 1 replica | 1 | 3,063 | 3,059 | -0.1% | 120 | 120 |
| `llmd_r2_s1_n1` (fitted) | 1 replica | 2 | 2,677 | 2,673 | -0.1% | 240 | 240 |
| `llmd_r3_s1_n1` (fitted) | 1 replica | 3 | 2,004 | 1,956 | -2.4% | 360 | 360 |
| `llmd_r4_s1_n1` (fitted) | 1 replica | 4 | 1,045 | 1,001 | -4.2% | 480 | 480 |
| `llmd_r5_s1_n1` (fitted) | 1 replica | 5 | 739 | 741 | +0.3% | 600 | 600 |
| `llmd_r6_s1_n1` (fitted) | 1 replica | 6 | 848 | 853 | +0.6% | 720 | 720 |
| `llmd_r4_s1_n2` | 2 replicas, llm-d | 4 | 5,352 | 5,336 | -0.3% | 480 | 480 |
| `llmd_r4_s2_n2` | 2 replicas, llm-d | 4 | 6,133 | 6,242 | +1.8% | 480 | 480 |
| `llmd_r4_s3_n2` | 2 replicas, llm-d | 4 | 7,867 | 7,990 | +1.6% | 480 | 480 |
| `llmd_r7_s1_n2` | 2 replicas, llm-d | 7 | 3,602 | 3,623 | +0.6% | 840 | 840 |
| `llmd_r7_s2_n2` | 2 replicas, llm-d | 7 | 4,138 | 4,067 | -1.7% | 840 | 840 |
| `llmd_r7_s3_n2` | 2 replicas, llm-d | 7 | 4,864 | 4,825 | -0.8% | 840 | 840 |
| `loadonly_r4_s1_n2` | 2 replicas, load-only | 4 | 5,259 | 5,236 | -0.4% | 480 | 480 |
| `loadonly_r4_s2_n2` | 2 replicas, load-only | 4 | 5,971 | 5,999 | +0.5% | 480 | 480 |
| `loadonly_r4_s3_n2` | 2 replicas, load-only | 4 | 7,812 | 8,000 | +2.4% | 480 | 480 |
| `loadonly_r7_s1_n2` | 2 replicas, load-only | 7 | 3,725 | 3,572 | -4.1% | 840 | 840 |
| `loadonly_r7_s2_n2` | 2 replicas, load-only | 7 | 3,969 | 4,007 | +1.0% | 840 | 840 |
| `loadonly_r7_s3_n2` | 2 replicas, load-only | 7 | 4,842 | 4,695 | -3.0% | 840 | 840 |

Over these 18 runs the simulator's step count is off by 0.9% at the median (worst 4.2%).

Constants: one step costs 22.4 ms plus prompt tokens / 14,425 per s plus 0.38 ms per sequence decoding. Outside the engine a request spends 11 ms. Scheduler: 2,048 tokens per step, at most 256 sequences, prefill chunks end on 576-token boundaries, a prefix is reused only from a kept checkpoint (so from the third request that shares it), a checkpoint can be reused once the step that computes it has returned, cached blocks live in a pool of 1,263 blocks (one attention and 3 Mamba layer groups) and the ones freed longest ago are overwritten first, and the next step is planned while the current one runs. The router sees each replica's queue length and KV-cache usage as of that replica's last finished step, which is when vLLM publishes them.

Only the four timing constants are fitted, and only to the one-replica runs. The scheduler rules are read from vLLM 0.34's source. The rule about what the router sees was added after a first comparison with the two-replica runs showed the simulator's tail was too short; it has no constant to fit. The block pool and the rule about when a checkpoint can be reused were added after comparing the simulator's planner with vLLM's own scheduler log on two further one-replica runs (results/engine_trace/summary.md); the pool's size and layer groups are printed by vLLM when it starts, and the constants were then fitted again.

## One prefill at a time (sim/engine.py, cost model fitted to run 1)

| run | setup | req/s | requests | TTFT p50 real (s) | sim | error | TTFT p99 real (s) | sim | error | decode p50 real (s) | sim | cached tokens real | sim | same hit or miss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `llmd_r1_s1_n1` | 1 replica | 1 | 108 | 0.256 | 0.194 | -24% | 0.473 | 0.446 | -6% | 1.84 | 1.54 | 26.3% | 31.6% | 85% |
| `llmd_r2_s1_n1` | 1 replica | 2 | 216 | 0.317 | 0.218 | -31% | 0.643 | 0.782 | +22% | 2.41 | 1.54 | 31.9% | 35.1% | 90% |
| `llmd_r3_s1_n1` | 1 replica | 3 | 324 | 0.371 | 0.396 | +7% | 1.033 | 1.370 | +33% | 3.22 | 1.54 | 33.7% | 36.6% | 91% |
| `llmd_r4_s1_n1` | 1 replica | 4 | 432 | 1.065 | 4.501 | +323% | 3.592 | 8.411 | +134% | 7.75 | 1.54 | 34.1% | 37.1% | 91% |
| `llmd_r5_s1_n1` | 1 replica | 5 | 540 | 7.100 | 16.369 | +131% | 12.081 | 26.621 | +120% | 10.86 | 1.54 | 34.3% | 37.5% | 91% |
| `llmd_r6_s1_n1` | 1 replica | 6 | 648 | 19.622 | 32.203 | +64% | 26.176 | 48.773 | +86% | 10.74 | 1.54 | 34.6% | 37.7% | 91% |
| `llmd_r4_s1_n2` | 2 replicas, llm-d | 4 | 432 | 0.312 | 0.202 | -35% | 0.799 | 0.581 | -27% | 2.32 | 1.54 | 34.2% | 35.6% | 89% |
| `llmd_r4_s2_n2` | 2 replicas, llm-d | 4 | 432 | 0.255 | 0.198 | -22% | 0.650 | 0.501 | -23% | 2.26 | 1.54 | 33.8% | 35.4% | 89% |
| `llmd_r4_s3_n2` | 2 replicas, llm-d | 4 | 432 | 0.238 | 0.194 | -18% | 0.780 | 0.544 | -30% | 2.03 | 1.54 | 34.3% | 36.0% | 90% |
| `llmd_r7_s1_n2` | 2 replicas, llm-d | 7 | 756 | 0.472 | 0.364 | -23% | 1.575 | 1.835 | +16% | 3.61 | 1.54 | 34.5% | 36.9% | 89% |
| `llmd_r7_s2_n2` | 2 replicas, llm-d | 7 | 756 | 0.391 | 0.300 | -23% | 1.098 | 0.837 | -24% | 3.51 | 1.54 | 34.7% | 36.5% | 90% |
| `llmd_r7_s3_n2` | 2 replicas, llm-d | 7 | 756 | 0.389 | 0.307 | -21% | 1.151 | 1.611 | +40% | 3.25 | 1.54 | 34.6% | 37.1% | 90% |
| `loadonly_r4_s1_n2` | 2 replicas, load-only | 4 | 432 | 0.337 | 0.202 | -40% | 0.876 | 0.560 | -36% | 2.35 | 1.54 | 31.8% | 35.3% | 88% |
| `loadonly_r4_s2_n2` | 2 replicas, load-only | 4 | 432 | 0.341 | 0.198 | -42% | 0.783 | 0.501 | -36% | 2.22 | 1.54 | 31.4% | 34.8% | 88% |
| `loadonly_r4_s3_n2` | 2 replicas, load-only | 4 | 432 | 0.305 | 0.194 | -36% | 0.762 | 0.475 | -38% | 1.99 | 1.54 | 31.4% | 35.3% | 89% |
| `loadonly_r7_s1_n2` | 2 replicas, load-only | 7 | 756 | 0.453 | 0.369 | -18% | 1.464 | 1.920 | +31% | 3.45 | 1.54 | 34.1% | 36.9% | 91% |
| `loadonly_r7_s2_n2` | 2 replicas, load-only | 7 | 756 | 0.464 | 0.297 | -36% | 1.447 | 1.018 | -30% | 3.72 | 1.54 | 33.7% | 36.6% | 90% |
| `loadonly_r7_s3_n2` | 2 replicas, load-only | 7 | 756 | 0.421 | 0.306 | -27% | 1.233 | 1.611 | +31% | 3.22 | 1.54 | 34.2% | 37.0% | 91% |
| `run1` (fitted) | 2 replicas, llm-d | 2 | 216 | 0.209 | 0.183 | -12% | 0.429 | 0.337 | -21% | 0.36 | 0.38 | 29.2% | 31.5% |  |

Over the 18 runs this model was not fitted to: median absolute error 29% for the p50 (worst 323%), 31% for the p99 (worst 134%); cached-token share off by 2.9 points at the median (worst 5.3).

Constants: 20 ms + prompt tokens / 12,200 per s per prefill, decode 24 ms per token, +2% prefill time per request decoding.
