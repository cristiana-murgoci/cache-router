# Autoscaling simulator against the real scale-out

Produced by `python3 -m experiments.validate_fleet`. Each real scale-out run is replayed in `sim/fleet.py` with the engine model fitted to the one-replica runs; nothing is fitted to these runs. "Worst window" is the highest median TTFT of any 20 s window. "Late" is the share of requests whose first token took more than 1 s. "Recovered" is the first moment after the second replica joined from which a 20 s window has 90% of requests within 1 s.

## Same trigger: the second replica starts and joins when the real one did

| run | what | TTFT p50 (s) | p99 (s) | worst window (s) | late | recovered at (s) |
|---|---|---|---|---|---|---|
| `shipped_1` | real | 0.34 | 1.3 | 0.9 | 3% | 133 |
| | simulated | 0.35 | 1.3 | 0.9 | 3% | 133 |
| | error | +2% | +2% | +3% | -0 points | +0 s |
| `shipped_2` | real | 0.34 | 1.5 | 1.1 | 7% | 133 |
| | simulated | 0.35 | 1.3 | 0.9 | 3% | 133 |
| | error | +1% | -12% | -19% | -4 points | +0 s |
| `stock_1` | real | 0.41 | 3.1 | 2.6 | 21% | 223 |
| | simulated | 0.41 | 3.0 | 2.3 | 19% | 223 |
| | error | +1% | -3% | -10% | -2 points | +0 s |
| `stock_2` | real | 0.43 | 3.3 | 2.4 | 22% | 228 |
| | simulated | 0.43 | 2.9 | 2.3 | 19% | 223 |
| | error | -2% | -12% | -5% | -3 points | -5 s |

## Own rule: the simulator decides when to scale out

| run | rule fired, real (s) | simulated (s) | joined, real (s) | simulated (s) | late, real | simulated |
|---|---|---|---|---|---|---|
| `shipped_1` | 76 | 74 | 133 | 131 | 3% | 3% |
| `shipped_2` | 77 | 74 | 133 | 131 | 7% | 3% |
| `stock_1` | 76 | 74 | 223 | 221 | 21% | 19% |
| `stock_2` | 76 | 74 | 223 | 221 | 22% | 19% |
