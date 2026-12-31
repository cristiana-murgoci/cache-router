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

## Added on 28 December 2026: 14 more runs, decided after 19 results

Written on 28 December 2026 at about 18:00 EST, while run 20 (`threshold-q2:best`)
was in progress; its request file was not yet copied and its lateness was not
known. The commit's date is the record. If the commit is later than the end of
run 20 (about 19:07 EST), run 20 had finished by then but had not been analysed.
Nothing above is changed, and the headline stays as it came out.

**What is added.** Fourteen runs on the same machines, window and arrivals, one
run each, in this order, after run 20:

```
FLEET_RUNS="threshold-q0.5:best threshold-q0.5:stock predictive-h0.8:best predictive-h0.8:stock threshold-q3:stock threshold-q3:best threshold-q8:best threshold-q8:stock predictive-h0.6:stock predictive-h0.6:best threshold-q0.25:stock threshold-q0.25:best predictive-h1.0:stock predictive-h1.0:best" SCALE_START="2024-05-11 09:30" SCALE_HOURS=4.5 FLEET_PEAK=20 SCALE_DIR=autoscale_fleet SCALE_LEAD_STOCK=391 SCALE_LEAD_BEST=236 SCALE_UNTIL=1798770540
```

The threshold rule then has `queue_hi` 0.25, 0.5, 1, 2, 3, 5 and 8 with each
start, and the predictive rule headroom 0.6, 0.8, 1.0 and 1.2. `queue_hi` 0.25
is the rule's limit with four machines: with one to three replicas active, one
waiting request starts a replica.

**Why.** The curve had eight separate points and did not show how cost and
lateness move with a rule's setting. One setting of each rule is now swept and
its points are joined into a line per start, with the fixed fleets as reference
points. A sweep over the rule's range also answers the worry that the settings
chosen first look tuned.

**The order.** The two starts of a setting run back to back, so that a slow
change of the testbed cancels inside a pair and a list cut short keeps whole
pairs. Which start goes first is balanced: two threshold pairs begin with each
start, the predictive pairs split two and one, each start falls in each of the
five daily run slots once or twice, and no start runs three times in a row.
Eight assignments meet this for this order of pairs; one was drawn with
`random.Random(20261228)`. The pairs are ordered by what a lost slot would
cost: headroom 1.0 is last, because it lies next to the existing 1.2, and is
lost first, as a whole pair; `queue_hi` 0.25 is next. The capacity reservation
ends on 31 December at 18:59 EST; `SCALE_UNTIL` keeps a run from starting after
13:44 that day. The rule for repeating a run is unchanged, and a repeat takes
its hours from the end of the list. No run is added after these without a new
entry here.

**A start that fails.** Two starts so far failed before the replica served (the
launch command's connection timed out). One is in `threshold_stock_3`: the
replica decided at minute 19.5 never served and was stopped at minute 20.1.
Such a start is kept and flagged, like a slow start. Under "When a run is
repeated", `threshold_stock_3` is a candidate for a repeat when hours remain;
the hours before the reservation ends go to the 14 added runs first. The code
that starts a replica is not changed for the added runs.

**What was known when this was decided.** The 19 finished runs (mean GPU-h,
% late): fixed 4: 18.33, 0.36; fixed 3: 13.75, 2.14; threshold with `queue_hi`
5: stock 10.06, 3.83 and best 10.32, 3.38; with `queue_hi` 1: stock 12.24, 1.28
and best 12.13, 0.87; with `queue_hi` 2, stock only: 12.48, 1.55; predictive:
stock 17.99, 0.46 and best 17.04, 0.46. The headline as planned: best run 2
(4.09%) is above every stock run, so "not separated with three repeats"; that
stands. Also known: the planning simulator's predictions of 28 December for
`queue_hi` 0.25, 0.5, 1.5, 3, 4, 8 and 12, headroom 0.6, 0.8 and 1.0, and a
fixed fleet of 2 (`fleet_plan/predictions_before_sweep_2026-12-28.json`,
SHA-256 c4df7f74d9b838b44aeae2750637444d16ba1c4f06280d3bcf140ce076a46efd, a file
that is not tracked here). They are a planning aid and are not results; the added
runs will show how far they were off. The settings were chosen for their
spacing along the curve: 1.5 and 4 lie between neighbours that are already
close, and 12 lies beyond 8. A fixed fleet of 2 (predicted 26% late), a third
pair at `queue_hi` 1 and a second pair at `queue_hi` 2 were considered and left
out.

**What changes in the analysis.**

- The curve: each rule's points of one start are joined in order of the
  setting, not of cost. Every run is its own small point. The 14 added runs are
  marked as added.
- No claim rests on where one single-run point lies. The spread of repeats is
  read from the settings that have repeats.
- Threshold rule, stock against best at the same setting: D = late or failed
  (%) with stock minus with best, means over repeats. Counted: the settings
  whose pair was not complete when this was written, `queue_hi` 0.25, 0.5, 2, 3
  and 8. If the start made no difference, D > 0 at all five would happen once
  in 32 times. Five of five counts for a difference; four of five is "same
  direction, not established"; three or fewer counts against. With fewer than
  five pairs finished it is "not established" whatever the count. `queue_hi` 1
  (D = 0.41) and 5 (D = 0.45) were known; they are shown and not counted. Each
  pair's difference in GPU-h is given next to its D, because a setting moves
  cost and lateness together; a pair more than 0.5 GPU-h apart (the largest
  difference between two repeats so far) is marked as not at equal cost.
- Cost at a level of lateness: for each start, the cheapest autoscaled
  configuration (either rule, any setting, means over repeats) with at most 1%
  late or failed, and the same at 2%. For these two levels only, this replaces
  "no setting of one start is matched after the fact against another setting of
  the other start". The level of 1% was chosen knowing that `queue_hi` 1 gives
  0.87% with best and 1.28% with stock. Known now: at 1%, best 12.13 GPU-h and
  stock 17.99; at 2%, 12.13 and 12.24. Both levels are reported whatever they
  show, with no interpolation between settings.
- Predictive rule: the difference in GPU-h at each headroom, with the
  difference in lateness. It is described and not tested: four pairs cannot
  settle anything by counting, and the rule looks ahead by its start-up time,
  so a lower cost with best is expected.
- Per run, added: the ticks at which the rule asked for a machine and none was
  free (18 and 22 in the predictive runs with best, 8 and 7 with stock, none in
  the threshold runs so far); the time of day the run began; and the median
  time to first token of the requests of the first 3 minutes, when only replica
  0 serves (0.365 to 0.379 s in the 15 autoscaled runs so far). A run outside
  0.35 to 0.40 s is marked, not dropped.

**What will be reported.** All 34 runs, each as its own point; the headline as
planned; the count out of five with every D; both levels; every attempt. No
simulator number is a result.

## Added on 29 December 2026: the simulator as a model, and its test

Written on 29 December 2026 at about 18:40 EST, with 4 of the 14 added runs
finished (`threshold-q0.5` and `predictive-h0.8`, both starts) and the fifth in
progress. None of the 14 had been analysed or compared with its prediction when
this was written. The commit's date is the record.

**What changes.** Above, simulator numbers are a planning aid and not results.
That stays true: a real run is never replaced or corrected by a simulated one.
What is added is one use. The planning simulator (`sim/fleet.py` and
`sim/stepengine.py` as committed on 12 December, wrapped by
`fleet_plan/tool/plan.py`, SHA-256
6e65a41cf9df079c6abd56c87a333602891cdd1deb4b971fba45c2bd59a0541c, not yet
tracked here) may appear in the paper as a model, labelled as simulated
wherever it appears, to the extent that it passes the test below.

**Why.** Real runs are few: 34 runs, four machines, one window. A model that
has been checked against them can show what lies between the measured settings
and what would happen under conditions that were not run. Without the check it
would show nothing.

**The test.** The predictions saved on 28 December, before any added run
(`fleet_plan/predictions_before_sweep_2026-12-28.json`, SHA-256 given above),
are compared with the 14 added runs. For each run: predicted GPU-hours and
predicted late or failed (%), each the median over the four poll phases in the
file, against the measured value. Reported for all 14, whatever they show: each
error, the median and the largest absolute error, whether the measured value
lies inside the range of the four phases, and whether the model has the same
sign as the measurement for the difference between the two starts at each new
setting (lateness for the threshold pairs, GPU-hours for the predictive pairs).

**How it is read.** For GPU-hours the model counts as within the spread of
repeats if its median absolute error over the runs that finish is at most 0.5
GPU-h; for lateness, if it is at most 0.35 points. These are about the largest
differences seen between two repeats of one setting in the first 20 runs (0.52
GPU-h; 0.34 points, leaving out the one pair that differed by 1.19). If both
hold, a simulated line for each rule and start may be drawn behind the measured
points, and model values for conditions that were not run may be reported in a
section of their own, both labelled as simulated and with these errors stated.
If one does not hold, no simulated line is drawn in the figure of cost against
lateness; the comparison is shown either way.

**If the simulator is changed.** It is used as it was on 28 December. If it is
changed after this comparison (for example the time to stop a machine, which
it assumes to be 340 s and which measured 367 to 395 s), the change is
reported with the errors before and after, and a changed simulator is tested
again on runs it has not seen before any claim rests on it.

## Added on 31 December 2026: run 30 lost, and the order of what is left

Written on 31 December 2026 at about 00:30 EST. Run 30 (`predictive-h0.6:best`)
was 2 h 06 min in when the laptop that drives the runs was closed on 30
December at 16:51; the machines then powered themselves off. The run is void
under "When a run is repeated" (the laptop) and its files are kept as an
attempt. Runs 21 to 29 finished normally. Of these, `threshold-q3:best`,
`threshold-q8` (both starts) and `predictive-h0.6:stock` had not been analysed
when this was written.

What is left: `predictive-h0.6:best` (again), `threshold-q0.25` (both starts)
and `predictive-h1.0` (both starts). The laptop is available for about twelve
more hours, which is two runs. They go to `threshold-q0.25:stock` and then
`threshold-q0.25:best`: a whole pair, as the order above intends, and the fifth
of the pairs counted in the comparison fixed on 28 December. The other three
runs are made later from a driver machine in the cloud. Because the place the
driver runs from then changes, `predictive-h0.6:stock` is run again as well, so
that each pair is driven from one place, and both `predictive-h0.6:stock` runs
are reported. That change is entered here before those runs start.

## Added on 31 December 2026: a second interruption, and run 30 from the laptop

Written on 31 December 2026 at about 02:15 EST, before the runs it describes
were started. `threshold-q0.25:stock` began its load at 00:39 and was 1 h 22 min
in when the session that drives the runs ended at 02:02 (the account on the
laptop was signed out). The run is void under "When a run is repeated" (the
driver) and its files are kept as an attempt; nothing of it had been analysed.

The two `threshold-q0.25` runs are started again in the same order. If both
finish, `predictive-h0.6:best` (run 30) is then made again from the laptop,
provided it can begin before 13:44 EST, so that it ends before the reservation
does. That changes the note above in one point: the `predictive-h0.6` pair is
then driven from one place, the laptop, and `predictive-h0.6:stock` is not run
again. If run 30 does not finish, the note above stands as written. The two
`predictive-h1.0` runs are still for the driver machine in the cloud.

## Added on 31 December 2026: the reservation's end moved, and the two `predictive-h1.0` runs from the laptop

Written on 31 December 2026 at 07:51 EST, before the runs it describes
were started. (The note above says it was written at about 02:15 EST; the
file's time shows 02:07, before its runs were started at 02:10.)

`threshold-q0.25:stock` finished at 07:03 EST and its controller ended
normally. Of its result only the line the driver prints at the end had been
seen (requests answered, cache hit rate, time to first token); its lateness and
GPU-hours had not been computed. `threshold-q0.25:best` began its load at 07:12
and was in progress. `predictive-h0.6:best` (run 30) had not begun.

At 07:39 EST the end of the capacity reservation was moved from 18:59 EST on 31
December to 04:59 EST on 1 January 2027; nothing else about it was changed, and
the four machines are the same. The reason is the two runs of the list that
were still left, `predictive-h1.0:stock` and `predictive-h1.0:best`: they did
not fit before 18:59.

That changes the note above in one point. The two `predictive-h1.0` runs are
not left for a driver machine in the cloud: they are made from the laptop, in
the order fixed on 28 December (stock, then best), in one driver session that
starts by itself when the session of run 30 has ended. It starts only if
`threshold-q0.25:stock`, `threshold-q0.25:best` and `predictive-h0.6:best` are
all finished by then; if one is not, nothing is started by itself, and what is
done instead is entered here first. The settings are those of the 14 added runs
except `SCALE_UNTIL=1798806540`: the driver begins no run after 23:44 EST on 31
December, so that a run of the usual length ends before the reservation does.
If these runs finish, all 34 runs have been driven from the laptop.

Expected times, from the lengths of the finished runs: run 30 from about 12:00
to 16:50 EST, `predictive-h1.0:stock` to about 21:48, and `predictive-h1.0:best`
to about 02:37 on 1 January.

## Added on 31 December 2026: corrections and additions to the note of 07:51

Written on 31 December 2026 at 12:49 EST, during run 30 (its load began at
12:10) and before the two `predictive-h1.0` runs began. The three notes above
were committed unchanged at 12:46 EST, before this one was added. The notes of
00:30 and 02:07 were therefore not committed before their runs began; for them
the launcher's and the driver's logs are the record of the order. Of
`threshold-q0.25:best`, which ended at 11:52, nothing had been seen except
that it finished. No analysis had been run on any result since 29 December.

**Corrections.**

- The note of 07:51 says it changes the note before it in one point. It changes
  three statements. The reservation's end, given as 18:59 EST on 31 December in
  the section of 28 December and in the two notes before, is 04:59 EST on 1
  January. The laptop, which the note of 00:30 gave about twelve more hours,
  drives the runs until they end. The two `predictive-h1.0` runs are made from
  the laptop: with the later end they fit into the chain already running, and
  AWS does not assure a new reservation of the same machines at a later date.
- Its remark on the note before: that note was saved at 02:07 (the file's time
  then, which can no longer be checked); its launcher was started at 02:10:52
  and its driver at 02:11:52. A queue for run 30 from the laptop had been
  started once before, at 00:30:35, while the note of 00:30 left run 30 for a
  driver machine in the cloud. It ended with the session at 02:02 and started
  nothing.
- What was known of `threshold-q0.25:stock` at 07:51: the line that had been
  seen showed every request after the first tenth answered and a 99th
  percentile of the time to first token of 0.89 s. So it was known that at most
  1% of those requests were late.

**Additions.**

- "Finished" means that the driver has written the run's `.done` file: its
  controller ended with exit 0 and its request file was copied from replica 0.
  A run that is finished in this sense and is later found void under "When a
  run is repeated" is repeated by a new entry here.
- The two `predictive-h1.0` runs are started by a queue script,
  `fleet_plan/then_h10.sh` (SHA-256 1e280a55035870de9b7f527f84f750a7b3dc67787b093f79926ddf4c71475a3e,
  started at 07:51:21 EST), which waits for run 30's launcher to end and then
  becomes the launcher `fleet_plan/continue_runs.sh` (SHA-256
  6d245bb6d8c4ed9f0bbf14cacd08337e0df10932345bb4f8382cf4f7e39efb86). Neither
  file is tracked here.
- The limit of 23:44 EST holds for the session of the two `predictive-h1.0`
  runs. Run 30 kept its limit of 13:44 EST, because its queue was started at
  02:11 and was not changed; it began at 12:00.
- If run 30 does not finish, or if only one of the two `predictive-h1.0` runs
  finishes, nothing is started again by itself, and what is done with the runs
  that are left, and from where, is entered here before anything is started.
  The sentence "If run 30 does not finish, the note above stands as written"
  in the note of 02:07 was written for a reservation ending at 18:59 and no
  longer settles that.
- The laptop was on another network from 31 December 00:06 on (the driver's
  log shows another public address). Runs 1 to 29 were driven from the first
  network and the last five from the second, so the two runs of the
  `predictive-h0.6` pair were not driven from the same one. That is reported
  with the runs.
- The balance of the order fixed on 28 December no longer holds for the last
  five runs. The two runs of the `predictive-h0.6` pair lie about 26 hours
  apart, not back to back. Among the finished runs three stock runs follow one
  another (`threshold-q8`, `predictive-h0.6`, `threshold-q0.25`). The runs of
  31 December began at 02:13, 07:03 and 12:00 and are expected to begin at about
  16:58 and 21:48, about two hours later in the day than the slots the order
  was balanced over.
- A `.done` file does not show that the controller could read the replicas
  throughout a run. Before a run is analysed its log is checked for ticks
  without metrics and for a jump between the wall clock and the controller's
  clock (the laptop asleep or off the network), for all 34 runs and the kept
  attempts, and the counts are reported with the runs.
- Of a void attempt the driver keeps the controller's log and the start
  records under a name ending in `.attempt_` and the time of day. Its router
  log and the controller's output file are written anew by the repeat.
