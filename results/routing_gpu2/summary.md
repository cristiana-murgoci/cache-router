# Routing on the real testbed

Two g6e.xlarge machines (one L40S each), vLLM 0.34.0, Qwen/Qwen3.5-9B, llm-d's endpoint picker and Envoy on replica 0. Workload: 3,000-word prompts, half of each a prefix shared within one of 32 applications, 64 output tokens, Poisson arrivals. A run sends 120 requests times its rate setting; "arrived" is the rate at which they actually came, which depends on the seed. Produced by `python3 -m experiments.analyze_routing`.

## Two replicas: llm-d's default scorers against load-only

Mean over seeds, with the range in brackets.

| req/s setting | arrived (req/s) | routing | runs | TTFT p50 (s) | TTFT p99 (s) | cached tokens |
|---|---|---|---|---|---|---|
| 4 | 4.2 (3.6 to 4.8) | llm-d default | 5 | 0.270 (0.239 to 0.324) | 0.704 (0.643 to 0.806) | 34.2 (33.9 to 34.8)% |
| 4 | 4.2 (3.6 to 4.8) | load-only | 5 | 0.330 (0.306 to 0.349) | 0.810 (0.692 to 1.032) | 31.5 (31.1 to 31.9)% |
| 7 | 7.2 (6.7 to 7.8) | llm-d default | 5 | 0.415 (0.366 to 0.491) | 1.275 (0.988 to 1.632) | 34.6 (34.3 to 35.0)% |
| 7 | 7.2 (6.7 to 7.8) | load-only | 5 | 0.449 (0.424 to 0.487) | 1.328 (1.094 to 1.557) | 34.0 (33.4 to 34.3)% |

## One replica: how much load it takes

Waiting counts that an earlier version of the poll script recorded doubled are shown corrected.

| req/s setting | arrived (req/s) | requests | TTFT p50 (s) | TTFT p99 (s) | cached tokens | waiting, mean | waiting, max | running, mean |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.2 | 108 | 0.232 | 0.454 | 26.3% | 0.0 | 0 | 2.3 |
| 1 | 1.0 | 108 | 0.250 | 0.516 | 27.0% | 0.0 | 0 | 1.9 |
| 1 | 0.8 | 108 | 0.223 | 0.438 | 27.0% | 0.0 | 0 | 1.6 |
| 2 | 2.3 | 216 | 0.321 | 0.656 | 31.9% | 0.0 | 2 | 6.2 |
| 2 | 2.1 | 216 | 0.330 | 0.849 | 31.4% | 0.0 | 2 | 5.4 |
| 2 | 1.7 | 216 | 0.233 | 0.683 | 32.1% | 0.0 | 2 | 3.8 |
| 3 | 3.5 | 324 | 0.388 | 1.018 | 33.6% | 0.2 | 2 | 13.4 |
| 3 | 3.4 | 324 | 0.419 | 1.163 | 33.4% | 0.1 | 3 | 12.0 |
| 3 | 2.6 | 324 | 0.317 | 1.016 | 33.4% | 0.0 | 1 | 7.6 |
| 4 | 4.8 | 432 | 0.779 | 2.481 | 34.2% | 1.9 | 10 | 33.0 |
| 4 | 4.4 | 432 | 0.613 | 1.595 | 34.1% | 0.6 | 6 | 26.3 |
| 4 | 3.6 | 432 | 0.357 | 1.475 | 34.7% | 0.2 | 5 | 14.0 |
| 5 | 5.8 | 540 | 6.743 | 13.205 | 34.3% | 33.2 | 65 | 54.8 |
| 5 | 5.4 | 540 | 7.143 | 9.807 | 33.8% | 24.6 | 47 | 54.0 |
| 5 | 4.7 | 540 | 0.705 | 2.238 | 34.7% | 1.1 | 9 | 30.4 |
| 6 | 6.7 | 648 | 23.020 | 30.115 | 34.6% | 92.3 | 162 | 57.1 |
| 6 | 6.4 | 648 | 17.810 | 25.947 | 34.0% | 72.7 | 135 | 56.2 |
| 6 | 5.8 | 648 | 4.803 | 12.773 | 34.8% | 19.9 | 66 | 54.1 |
