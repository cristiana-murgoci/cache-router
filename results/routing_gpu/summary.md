# Routing on the real testbed

Two g6e.xlarge machines (one L40S each), vLLM 0.34.0, Qwen/Qwen3.5-9B, llm-d's endpoint picker and Envoy on replica 0. Workload: 3,000-word prompts, half of each a prefix shared within one of 32 applications, 64 output tokens, Poisson arrivals. A run sends 120 requests times its rate setting; "arrived" is the rate at which they actually came, which depends on the seed. Produced by `python3 -m experiments.analyze_routing`.

## Two replicas: llm-d's default scorers against load-only

Mean over seeds, with the range in brackets.

| req/s setting | arrived (req/s) | routing | runs | TTFT p50 (s) | TTFT p99 (s) | cached tokens |
|---|---|---|---|---|---|---|
| 4 | 4.3 (3.6 to 4.8) | llm-d default | 3 | 0.268 (0.238 to 0.312) | 0.743 (0.650 to 0.799) | 34.1 (33.8 to 34.3)% |
| 4 | 4.3 (3.6 to 4.8) | load-only | 3 | 0.328 (0.305 to 0.341) | 0.807 (0.762 to 0.876) | 31.6 (31.4 to 31.8)% |
| 7 | 7.4 (6.9 to 7.8) | llm-d default | 3 | 0.417 (0.389 to 0.472) | 1.275 (1.098 to 1.575) | 34.6 (34.5 to 34.7)% |
| 7 | 7.4 (6.9 to 7.8) | load-only | 3 | 0.446 (0.421 to 0.464) | 1.381 (1.233 to 1.464) | 34.0 (33.7 to 34.2)% |

## One replica: how much load it takes

Waiting counts that an earlier version of the poll script recorded doubled are shown corrected.

| req/s setting | arrived (req/s) | requests | TTFT p50 (s) | TTFT p99 (s) | cached tokens | waiting, mean | waiting, max | running, mean |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.2 | 108 | 0.256 | 0.473 | 26.3% | 0.0 | 0 | 2.3 |
| 2 | 2.3 | 216 | 0.317 | 0.643 | 31.9% | 0.0 | 1 | 6.2 |
| 3 | 3.5 | 324 | 0.371 | 1.033 | 33.7% | 0.1 | 2 | 13.0 |
| 4 | 4.8 | 432 | 1.065 | 3.592 | 34.1% | 3.1 | 14 | 35.7 |
| 5 | 5.8 | 540 | 7.100 | 12.081 | 34.3% | 33.1 | 61 | 54.9 |
| 6 | 6.7 | 648 | 19.622 | 26.176 | 34.6% | 80.9 | 142 | 57.1 |
