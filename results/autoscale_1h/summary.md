# Real autoscaling over one hour of real arrival times

Written by `python3 -m experiments.analyze_autoscale_real` from results/autoscale_1h; every number below comes from the files there.

## The window

- Trace: azure_code_1week.csv (Azure LLM inference trace 2024, code service).
- Window: 2024-05-14 13:00 UTC, 1.0 hour.
- Requests in the window: 173371; each kept with probability 0.0915 (seed 1), 15726 kept.
- Busiest 5 minutes: 65.567 requests/s in the trace, 6.09 after thinning (target 6.0).
- Mean rate after thinning: 4.368 requests/s.
- Per minute after thinning: 2.53 to 6.62 requests/s (first minute 3.43, last 5.23). Every run sent the same 15726 requests at the same offsets.

## Runs

Used: `static1_stock_1`, `static2_best_1`, `threshold_stock_1`, `threshold_stock_2`, `threshold_best_1`, `threshold_best_2`, `predictive_stock_1`, `predictive_stock_2`, `predictive_best_1`, `predictive_best_2`.

Not used (other attempts, kept in their own folders):

- `best_hf_download/`: first threshold_best_1, with the earlier best start that downloaded the model from Hugging Face; redone after start_best.sh changed.
- `broken_signin_expired/`: first predictive_stock_1: the AWS sign-in expired after 54 min and the controller stopped (exit 5); redone.
- `broken_stale_read/`: first threshold_stock_2: two scale-outs failed because EC2 still read 'stopped' right after the start was accepted (a bug in the start-up code, since fixed), so replica 1 served only from minute 55; redone.
- `broken_test_mistake/`: second threshold_stock_2: a local test of the driver stopped both machines 15 min in; redone.

## Per run

GPU-h counts replica 0 for the whole controlled window and replica 1's machine for its EC2 running time inside it. TTFT is over all requests of the hour. Late: TTFT over 1 s.

| Run | GPU-h | GPU-h, controller's record | window (s) | replica 1 running in window (s) | replica 1 running in all (s) | requests | p50 TTFT (s) | p99 TTFT (s) | late | within 1 s | no first token (503 / other) | scale-outs | scale-ins | decision to serving (s) | AWS refusals | poll interval (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `static1_stock_1` | 1.083 | 1.0834 | 3900.1 | 0.0 | 0.0 | 15726 | 0.642 | 54.809 | 5590 (35.55%) | 64.45% | 0 / 0 | 0 | 0 | -- | 0 | 15 (measured 15.00, 14.91 to 15.10) |
| `static2_best_1` | 2.167 | 2.2517 | 3900.2 | 3900.2 | 4049.3 | 15726 | 0.298 | 0.764 | 27 (0.17%) | 99.83% | 0 / 0 | 0 | 0 | -- | 0 | 15 (measured 15.00, 14.95 to 15.06) |
| `threshold_stock_1` | 1.825 | 1.9104 | 3900.2 | 2671.6 | 2674.1 | 15726 | 0.346 | 2.021 | 804 (5.11%) | 94.89% | 0 / 0 | 1 | 0 | 382.5 | 0 | 15 (measured 15.00, 14.85 to 15.16) |
| `threshold_stock_2` | 1.827 | 1.9115 | 3900.1 | 2675.8 | 2678.6 | 15726 | 0.340 | 1.822 | 713 (4.53%) | 95.47% | 0 / 0 | 1 | 0 | 399.0 | 0 | 15 (measured 15.00, 14.63 to 15.37) |
| `threshold_best_1` | 1.827 | 1.9115 | 3900.1 | 2675.7 | 2678.6 | 15726 | 0.340 | 1.509 | 439 (2.79%) | 97.21% | 0 / 0 | 1 | 0 | 228.4 | 0 | 15 (measured 15.00, 14.84 to 15.14) |
| `threshold_best_2` | 1.820 | 1.9040 | 3900.1 | 2650.2 | 2652.5 | 15726 | 0.335 | 1.361 | 421 (2.68%) | 97.32% | 1 / 0 | 1 | 0 | 243.9 | 1 | 15 (measured 15.00, 14.84 to 15.17) |
| `predictive_stock_1` | 2.160 | 2.2448 | 3900.1 | 3876.6 | 3878.8 | 15726 | 0.307 | 0.844 | 62 (0.39%) | 99.61% | 0 / 0 | 1 | 0 | 378.5 | 0 | 15 (measured 15.00, 14.83 to 15.17) |
| `predictive_stock_2` | 2.160 | 2.2445 | 3900.2 | 3875.0 | 3877.2 | 15726 | 0.311 | 0.805 | 56 (0.36%) | 99.64% | 1 / 0 | 1 | 0 | 378.1 | 0 | 15 (measured 15.00, 14.82 to 15.17) |
| `predictive_best_1` | 2.160 | 2.2447 | 3900.1 | 3876.2 | 3878.3 | 15726 | 0.300 | 0.818 | 55 (0.35%) | 99.65% | 0 / 0 | 1 | 0 | 227.5 | 0 | 15 (measured 15.00, 14.90 to 15.09) |
| `predictive_best_2` | 2.160 | 2.2453 | 3900.2 | 3875.3 | 3880.6 | 15726 | 0.301 | 0.836 | 68 (0.43%) | 99.57% | 0 / 0 | 1 | 0 | 241.9 | 0 | 15 (measured 15.00, 14.90 to 15.09) |

## Per rule and start

The mean over repeats; each repeat's value in brackets, in repeat order.

| Rule | Start | repeats | GPU-h | p50 TTFT (s) | p99 TTFT (s) | late (count) | late (%) | within 1 s (%) | no first token | scale-outs | scale-ins | decision to serving (s) | poll interval (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed, 1 | stock | 1 | 1.083 | 0.642 | 54.81 | 5590 | 35.55 | 64.45 | 0 | 0 | 0 | -- | 15.00 |
| Fixed, 2 | best | 1 | 2.167 | 0.298 | 0.76 | 27 | 0.17 | 99.83 | 0 | 0 | 0 | -- | 15.00 |
| Threshold | stock | 1, 2 | 1.826 (1.825, 1.827) | 0.343 (0.346, 0.340) | 1.92 (2.02, 1.82) | 758.5 (804, 713) | 4.82 (5.11, 4.53) | 95.18 (94.89, 95.47) | 0 (0, 0) | 1 (1, 1) | 0 (0, 0) | 390.8 (382.5, 399.0) | 15.00 (15.00, 15.00) |
| Threshold | best | 1, 2 | 1.823 (1.827, 1.820) | 0.338 (0.340, 0.335) | 1.44 (1.51, 1.36) | 430 (439, 421) | 2.73 (2.79, 2.68) | 97.26 (97.21, 97.32) | 0.5 (0, 1) | 1 (1, 1) | 0 (0, 0) | 236.1 (228.4, 243.9) | 15.00 (15.00, 15.00) |
| Predictive | stock | 1, 2 | 2.160 (2.160, 2.160) | 0.309 (0.307, 0.311) | 0.82 (0.84, 0.80) | 59 (62, 56) | 0.38 (0.39, 0.36) | 99.62 (99.61, 99.64) | 0.5 (0, 1) | 1 (1, 1) | 0 (0, 0) | 378.3 (378.5, 378.1) | 15.00 (15.00, 15.00) |
| Predictive | best | 1, 2 | 2.160 (2.160, 2.160) | 0.301 (0.300, 0.301) | 0.83 (0.82, 0.84) | 61.5 (55, 68) | 0.39 (0.35, 0.43) | 99.61 (99.65, 99.57) | 0 (0, 0) | 1 (1, 1) | 0 (0, 0) | 234.7 (227.5, 241.9) | 15.00 (15.00, 15.00) |

## When the late requests arrived

Runs with a scale-out. Minutes since control_start; requests by arrival time.

| Run | decision (min) | serving (min) | rate seen (req/s) | waiting per replica seen | late before the decision | late while replica 1 starts | late after it serves | all late or failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `threshold_stock_1` | 20.3 | 26.6 | 5.333 | 7.0 | 369 | 413 | 22 | 804 |
| `threshold_stock_2` | 20.3 | 26.9 | 5.332 | 6.0 | 312 | 375 | 26 | 713 |
| `threshold_best_1` | 20.3 | 24.1 | 5.333 | 6.0 | 339 | 55 | 45 | 439 |
| `threshold_best_2` | 20.3 | 24.3 | 5.266 | 6.0 | 329 | 58 | 35 | 422 |
| `predictive_stock_1` | 0.3 | 6.6 | 3.133 | 0.0 | 1 | 39 | 22 | 62 |
| `predictive_stock_2` | 0.3 | 6.6 | 3.133 | 0.0 | 1 | 41 | 15 | 57 |
| `predictive_best_1` | 0.3 | 4.0 | 3.133 | 0.0 | 1 | 33 | 21 | 55 |
| `predictive_best_2` | 0.3 | 4.3 | 3.2 | 0.0 | 1 | 37 | 30 | 68 |

The rules' settings, from each log's `config` event (`startup_s` is the look-ahead the predictive rule was given):

- `threshold_stock_1`: queue_hi 5.0, util_lo 0.3, cooldown_out_s 60.0, stable_in_s 300.0, step 1
- `threshold_stock_2`: queue_hi 5.0, util_lo 0.3, cooldown_out_s 60.0, stable_in_s 300.0, step 1
- `threshold_best_1`: queue_hi 5.0, util_lo 0.3, cooldown_out_s 60.0, stable_in_s 300.0, step 1
- `threshold_best_2`: queue_hi 5.0, util_lo 0.3, cooldown_out_s 60.0, stable_in_s 300.0, step 1
- `predictive_stock_1`: per_replica_rps 3.5, headroom 1.2, window_ticks 8, scale_in_delay_s 300.0, startup_s 383.0
- `predictive_stock_2`: per_replica_rps 3.5, headroom 1.2, window_ticks 8, scale_in_delay_s 300.0, startup_s 380.0
- `predictive_best_1`: per_replica_rps 3.5, headroom 1.2, window_ticks 8, scale_in_delay_s 300.0, startup_s 228.0
- `predictive_best_2`: per_replica_rps 3.5, headroom 1.2, window_ticks 8, scale_in_delay_s 300.0, startup_s 236.0

Starts before control began (the fixed fleet of two): `static2_best_1` decision to serving 157.9 s.

## Check against the load generator's own summary

The load generator leaves out the first 10% of requests; the tables above do not.

| Run | requests kept | p50 (s) | p99 (s) | 503 | other errors | p99 over all requests (s) |
| --- | --- | --- | --- | --- | --- | --- |
| `static1_stock_1` | 14154 | 0.712 | 54.885 | 0 | 0 | 54.809 |
| `static2_best_1` | 14154 | 0.311 | 0.774 | 0 | 0 | 0.764 |
| `threshold_stock_1` | 14154 | 0.346 | 2.034 | 0 | 0 | 2.021 |
| `threshold_stock_2` | 14154 | 0.340 | 1.833 | 0 | 0 | 1.822 |
| `threshold_best_1` | 14154 | 0.340 | 1.418 | 0 | 0 | 1.509 |
| `threshold_best_2` | 14154 | 0.335 | 1.290 | 1 | 0 | 1.361 |
| `predictive_stock_1` | 14154 | 0.305 | 0.767 | 0 | 0 | 0.844 |
| `predictive_stock_2` | 14154 | 0.308 | 0.752 | 1 | 0 | 0.805 |
| `predictive_best_1` | 14154 | 0.303 | 0.772 | 0 | 0 | 0.818 |
| `predictive_best_2` | 14154 | 0.303 | 0.780 | 0 | 0 | 0.836 |

## Rows for the report's table

Rule & Start & GPU-h & within 1 s & p99 (s) & scale-outs, means over repeats:

```latex
Fixed, 1 & --- & 1.08 & 64.5\% & 54.81 & 0 \\
Fixed, 2 & --- & 2.17 & 99.8\% & 0.76 & 0 \\
Threshold & stock & 1.83 & 95.2\% & 1.92 & 1 \\
Threshold & best & 1.82 & 97.3\% & 1.44 & 1 \\
Predictive & stock & 2.16 & 99.6\% & 0.82 & 1 \\
Predictive & best & 2.16 & 99.6\% & 0.83 & 1 \\
```

## Notes

- GPU-hours: the controller's record (`summary.json`) runs to its `end` event. In the runs that started replica 1 that came about 300 s after `shutdown`, because the controller waits up to 300 s to see the machine stopped and replica 0 counts meanwhile; there the record is 0.084 to 0.085 GPU-h above the count used here, which ends at `shutdown` in every run. In `static1_stock_1` (no machine started) the two agree.
- No run scaled in. The load rises through the hour, and after the last arrival the controller ran only 300 s more; the rules want 300 s of low load before they remove a replica.
- Fixed, 2 (`static2_best_1`) started replica 1 before control began, with the earlier best start (model downloaded from Hugging Face; results/gpu_night/driver.log, 20:32:22). That start-up is outside the window, so it changes none of its numbers here. The other best runs read the model from the machine's own disk.
- The load generator is started over SSH right after the controller touches its ready file, so the load begins a few seconds after `control_start`. Minutes in the figure and in the late-request table count from `control_start` for the controller and from the load's start for requests.
- `threshold_best_2`: AWS accepted the start of replica 1 and then undid it 1 time(s) (no capacity); the controller asked again. Its decision to serving includes that wait.
- Figure (paper/figures/autoscale_real.pdf): `threshold_stock_1` and `threshold_best_1`.
