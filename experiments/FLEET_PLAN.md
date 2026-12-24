# The fleet autoscaling runs: what was fixed before them

Written on 24 December 2026 and committed while run 1 (a fixed fleet of four)
was in progress, before any run of an autoscaling rule in this experiment. The
commit's date is the record. Nothing below may be changed after a result is
seen; a change that proves necessary is added at the end with its date and
reason.

## The question

Does a faster replica start change what an autoscaled fleet costs and how late
its answers are, on real arrival times, when replicas are both added and
removed? The one-hour runs (`results/autoscale_1h`) had one pool machine and no
removal.

## The window

- Azure LLM inference trace 2024, code service: Saturday 11 May 2024, 09:30 to
  14:00 UTC (4.5 hours), every request kept. 89,972 requests, mean 5.55
  requests/s, busiest 5 minutes 12.21 requests/s.
- Prompts and output lengths are those of the earlier runs, not the trace's own.
- It was chosen from the trace's load shape: it starts within one replica's
  capacity and rises past the capacity of two, three and four. The choice also
  used counts of scale-outs and scale-ins in the planning simulator
  (`sim/fleet.py`). It did not use any measured difference between the two
  starts. Simulator numbers are a planning aid and are not results.

## The fleet

Replica 0 is always on. Three pool machines are started and stopped by the
autoscaler (`experiments/controller.py`), each with the stock start or the best
start. The predictive rule's look-ahead is fixed at 391 s (stock) and 236 s
(best), the mean decision-to-serving times of the one-hour runs.

The four machines are held by an EC2 capacity reservation for the runs. In the
two test runs AWS refused unreserved starts for lack of capacity, up to 20
times for one start, so a start's time measured AWS's spare capacity more than
the machine and vLLM.

## The runs, in this order

```
FLEET_RUNS="static4:best threshold:stock threshold:best threshold:best:2 threshold:stock:2 static3:best threshold-q1:stock threshold-q1:best predictive:best predictive:stock threshold:stock:3 threshold:best:3 threshold-q1:best:2 threshold-q1:stock:2 predictive:stock:2 predictive:best:2 static4:best:2 static3:best:2 threshold-q2:stock threshold-q2:best" SCALE_START="2024-05-11 09:30" SCALE_HOURS=4.5 FLEET_PEAK=20 SCALE_DIR=autoscale_fleet SCALE_LEAD_STOCK=391 SCALE_LEAD_BEST=236
```

- **Headline pair:** the threshold rule with its default settings (those of the
  one-hour runs), stock against best, three runs each.
- **Other points:** the threshold rule with `queue_hi` 1 (two runs each) and 2
  (one run each), the predictive rule (two runs each), fixed fleets of 3 and 4
  (two runs each).
- The order is such that a set cut short is still usable.

## Check on run 1 before the rest

Run 1 is the fixed fleet of four. The other runs follow on the same settings
only if all its requests are answered and 0.15% to 1.5% of them are late. Above
1.5% the window is shortened to 4 hours (`SCALE_HOURS=4`); below 0.15% it
becomes 09:00 to 14:00 (`SCALE_START="2024-05-11 09:00" SCALE_HOURS=5`). Either
change uses a new folder and is recorded here.

## The analysis

- **Per run:** GPU-hours as EC2 bills them, the share of requests late (first
  token after 1 s), the share late or failed (not answered in full with a first
  token within 1 s), p50 and p99 time to first token, scale-outs, scale-ins, the
  decision-to-serving time of every start, and AWS refusals.
- **Headline:** default threshold rule, stock against best, every run shown.
  "Separated" means every best run is below every stock run. Anything else is
  reported as "not separated with three repeats", with the means.
- **Per scale-out:** the late requests that arrive between a scale-out decision
  and that replica serving.
- **The curve:** GPU-hours across, late or failed (%) up; every run as a small
  point, each setting's mean as a marker, the two starts in different colours,
  the fixed fleets as reference points.
- No setting of one start is matched after the fact against another setting of
  the other start. No p-value is computed from three runs.

## When a run is repeated

Only for a cause that has nothing to do with the start: a driver or controller
crash, an expired sign-in, the laptop, the load generator, or a replica that
came up without FlashInfer. A slow start is kept and flagged; if one start took
over 2 minutes longer than its nominal time, the run is repeated when hours
remain. Every attempt is kept and listed.

## What ran before this file

Two test runs, which are not results of this experiment and enter no table:
a 30-minute run on 23 December that added three replicas, and a one-hour run on
24 December (`threshold-q1:best`, the same Saturday from 09:00) that removed
replicas on real machines for the first time. Neither compared the two starts.
