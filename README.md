# Fleet Simulation & Dispatch

**The question:** how much rider wait can batched min-cost assignment buy over
greedy nearest-vehicle dispatch, at what cost in deadhead miles — and which
points on that frontier are actually deployable once the assignment solve has
to finish inside its own batching window?

Discrete-event simulator for a robotaxi fleet, replaying real NYC demand.
Dispatch policy is a pluggable interface so policies can be compared on
identical inputs.

## Status

| Layer | State |
|---|---|
| 1. Request stream | built |
| 2. World model (travel-time matrix) | built, validated on holdout |
| 3. Fleet state | built |
| 4. Event loop | built |
| 5. Dispatch policy | greedy + batched assignment + repositioning; charging next |
| 6. Metrics | built, streaming |
| 7. Experiment harness | built, 2-D sweep |

## Data

NYC TLC High-Volume For-Hire Vehicle records, June 2024, Manhattan-to-Manhattan
weekday trips.

```
20,123,226  raw June 2024 HVFHV trips
 5,246,595  Manhattan origin and destination (67 zones with traffic)
 3,320,853  weekday, valid, non-holiday  <- the cached slice
   2,486,290  train    2024-06-03 .. 06-21
     834,563  holdout  2024-06-24 .. 06-28
```

The slice is written once to a fixed path with a SHA-256 recorded in a
manifest, and every read verifies it. Profiling numbers are meaningless if the
input moves between runs.

Operator mix is 76.5% Uber / 23.5% Lyft. All operators contribute demand and
trip durations; only Uber rows carry observed rider wait, because Lyft does not
report `on_scene_datetime`. See the data gotchas in `CLAUDE.md`.

## Travel-time matrix

`M[origin][destination][hour] -> seconds`, 67 x 67 x 24 = 107,736 cells, 0.4 MB.
This is the entire world model: every ETA, deadhead leg and trip duration in the
simulator is a lookup here.

Fit on the training split as the median observed duration per cell, with a
fallback hierarchy for thin cells. Each cell records which level produced it, so
sparse coverage is visible rather than silently imputed.

### Holdout validation

Fit on weeks 1-3, tested on week 4, which the matrix never saw.

| model | median abs error | Wasserstein | KS statistic | within 5 min |
|---|---|---|---|---|
| **travel-time matrix** | **2.69 min** | **1.94 min** | **0.068** | **74.6%** |
| baseline: hour-of-day median | 5.42 min | 5.90 min | 0.418 | 46.6% |
| baseline: global median | 5.58 min | 7.31 min | 0.518 | 45.3% |

The matrix roughly halves the error of either baseline and cuts distributional
distance threefold, which is what justifies its complexity.

KS *p-values* are deliberately not reported: at n = 834,563 any trivial
difference gives p ~ 0, so the test rejects everything and says nothing. The
statistic (max CDF gap) and Wasserstein distance in minutes are the useful
numbers.

The fallback hierarchy orders correctly by quality, and cell coverage is not
traffic coverage:

| provenance | cells | holdout trips | median abs error |
|---|---|---|---|
| pair + hour | 59.0% | 97.1% | 2.68 min |
| pair, hour-scaled | 32.7% | 2.9% | 3.17 min |
| global fallback | 8.3% | 0.03% | 18.38 min |

![matrix validation](figures/matrix_validation.png)

### Known limitation: under-dispersion

The matrix predicts a *median* per cell, so it cannot reproduce within-cell
variance. It is well centred but too narrow:

| | actual | predicted |
|---|---|---|
| p50 | 14.9 min | 14.1 min |
| p90 | 30.0 min | 25.8 min |
| p99 | 49.5 min | 36.2 min |
| std | 10.0 min | 7.2 min |

Median signed error is -0.40 min, so the centre is unbiased; the matrix captures
71% of the true spread. Consequence for the simulator: trips will be more
uniform than reality, vehicles will free up more predictably, and the tail of
rider wait will be understated. Unresolved — see open decisions.

## v0: greedy baseline

Event loop, greedy nearest-vehicle dispatch, and the KPI table, on one held-out
day (2024-06-24, 150,187 requests). Everything from here is additive to
something that already runs.

| fleet | unserved | wait p50 | wait p90 | wait p99 | deadhead mi/trip | utilization |
|---|---|---|---|---|---|---|
| 1500 | 47.7% | 18.5 min | 22.3 min | 25.0 min | 0.90 | 57.2% |
| 2000 | 33.7% | 14.5 min | 22.0 min | 24.9 min | 0.91 | 55.0% |
| 2500 | 20.7% | 10.3 min | 21.5 min | 25.4 min | 0.93 | 52.8% |
| 3000 | 9.9% | 8.9 min | 20.0 min | 25.2 min | 0.99 | 50.3% |
| 3500 | 3.5% | 8.1 min | 16.5 min | 26.2 min | 1.10 | 46.3% |
| 4000 | 1.1% | 7.7 min | 13.3 min | 24.4 min | 1.05 | 41.5% |
| 5000 | 0.0% | 7.3 min | 11.5 min | 21.2 min | 1.01 | 33.6% |
| 6000 | 0.0% | 7.2 min | 10.9 min | 18.0 min | 0.96 | 28.0% |

![v0 greedy baseline](figures/v0_greedy_baseline.png)

**Greedy is decisively worse than the real dispatcher, which is the point.**
Observed wait on the same day was p50 3.0 min / p90 6.6 min. Greedy converges to
p50 7.2 min / p90 10.9 min even at a fleet so large that 0% of demand goes
unserved and utilization has collapsed to 28%. If greedy had matched the
production dispatcher, the simulator would be wrong rather than good. That gap
is the headroom batched assignment has to close.

Three things worth knowing about these numbers:

- **Deadhead is non-monotone in fleet size**, peaking at 1.10 mi/trip near the
  saturation point (fleet 3500). Below saturation a freed vehicle always has a
  large pending pool to pick its nearest request from, so pickups are short by
  selection. Above it, idle vehicles are plentiful and one is always close.
  In between is the worst of both.
- **The wait tail is structurally capped** by the abandonment rule. A rider
  abandons after 15 minutes *unassigned*, but keeps waiting once a vehicle is
  dispatched, so p99 lands near 15 min plus a pickup leg. That is a modelling
  choice, not an emergent result.
- **Greedy starves riders in supply-poor zones** by design: it always takes the
  nearest waiting request, so a distant rider can be passed over until they
  abandon. Correcting that is exactly what the waiting penalty in policy 2 is
  for, so the baseline has to show it honestly.

## Policy 2: batched min-cost assignment

Requests accumulate over a window of W seconds; each tick solves a bipartite
min-cost assignment over all waiting requests and all idle vehicles, instead of
committing each request the instant it arrives.

    cost[i][j] = eta(vehicle j -> request i) - lam * elapsed_wait(i)

**At W = 20-30s and lam = 0, batching beats greedy on every KPI at once:**

| | greedy | batched (W=30, lam=0) | change |
|---|---|---|---|
| rider wait p50 | 9.46 min | 8.96 min | **-5.3%** |
| deadhead | 0.992 mi/trip | 0.911 mi/trip | **-8.2%** |
| unserved | 9.92% | 9.66% | **-2.6%** |

Push the window further and it becomes a genuine trade rather than a free win:
deadhead falls monotonically to 0.845 mi/trip (-14.8%) at W=300s, while wait
rises past greedy's. **Greedy is worse on deadhead than every batched
configuration tested.**

![frontier](figures/frontier.png)

### Wait is measured over all requests, not just served ones

Every wait figure above counts abandoned riders at the wait they gave up on.
Served-only wait is survivor bias: a policy that abandons more riders scores
better because the riders it failed are missing from its own statistic. At
fleet 3000 that gap is large enough to reverse conclusions, so the frontier is
plotted on the all-requests metric throughout.

### The two dials do different things

**Window** trades wait against deadhead. Deadhead is monotone in W; wait is
U-shaped, minimised near W = 20-30s, because a longer window finds better
matches but makes everyone in it wait for the solve.

**lam** is a fairness dial, not a wait reducer. It rescues riders greedy
starves in supply-poor zones, and the median rider pays: at W=30, going from
lam=0 to lam=1 cuts unserved from 9.66% to 8.17% while median wait rises from
9.0 to 16.9 min. That exchange rate is poor here, but the curve is monotone and
interpretable, and pinning lam at a guessed value would have hidden it.

### lam is provably inert when supply is loose

`cost[i][j]` varies with `lam` only by row. When idle vehicles outnumber waiting
requests every request is matched, so a per-row constant cannot change the
optimal assignment. This is correct -- fairness is moot when nobody is turned
away -- but it means **any lam sweep run in an oversupplied regime silently
produces identical results**, which is how the property was discovered. There
is a regression test pinning it.

### Solve latency does not constrain anything at this scale

The worst observed solve was 86.8 ms against a 300,000 ms window, about 3,500x
headroom; problems peak at 2,766 requests x 602 vehicles. The feasibility
boundary is real in principle but does not bite at Manhattan-with-3000-vehicles.
It would need roughly two orders of magnitude more demand or fleet to matter,
which is the honest version of that result.

### The frontier holds across fleet sizes

Re-run at six fleet sizes from 2000 to 5000, batching improves deadhead at
**every** operating point, by 2.4% to 14.9%:

| fleet | greedy dh | best batched dh | change | best W |
|---|---|---|---|---|
| 2000 | 0.906 | 0.850 | -6.2% | 10s |
| 2500 | 0.931 | 0.847 | -9.0% | 10s |
| 3000 | 0.992 | 0.851 | -14.2% | 30s |
| 3500 | 1.102 | 0.874 | -20.7% | 30s |
| 4000 | 1.047 | 0.868 | -17.1% | 10s |
| 5000 | 1.012 | 0.860 | -15.0% | 10s |

The wait gain is regime-dependent (zero at fleet 2000 and 5000) but the
deadhead gain is universal, and it is largest near saturation where greedy is
worst. The optimal window also shifts with supply: scarce fleets prefer short
windows, because batching cannot find a better match among vehicles that do not
exist.

## Policy 3: repositioning

Min-cost flow from idle vehicles to forecast demand, run against a deliberately
dumb forecast (historical mean by zone-hour) and against an oracle that reads
the simulated day's realised demand.

**It is a bad trade, and that is the result.** At fleet 5000:

| | no repositioning | repositioning |
|---|---|---|
| rider wait p50 | 7.38 min | 7.29 min (-1.2%) |
| *pickup* deadhead | 0.906 mi/trip | 0.896 mi/trip (-1.1%) |
| **total empty miles** | **0.906 mi/trip** | **0.966 mi/trip (+6.6%)** |

Repositioning costs roughly **5.5% more empty miles per 1% of wait removed**,
and that exchange rate is near-constant from 5,000 moves per day up to 25,000.

![repositioning](figures/policy3_repositioning.png)

Three things make this a finding rather than a failed experiment:

- **Pickup deadhead falls while total empty miles rise.** Reporting pickup
  deadhead alone -- the obvious metric -- would show repositioning as a free
  win. It is not: it buys wait with fuel.
- **The oracle does not beat the dumb forecast.** A forecast with perfect
  knowledge of the day performs identically, and the horizon (5 / 15 / 30 / 60
  min) makes no difference either. So the null result is not "the forecast is
  too weak" -- it is about the geography. This is exactly what the dumb/oracle
  bracket exists to distinguish, and it could not have been concluded from the
  dumb run alone.
- **Regime matters more than tuning.** At fleet 3000 the median idle count is
  71 vehicles across the whole fleet; vehicles are reassigned within a tick of
  freeing up, so there is no misplaced idle capacity to correct and
  repositioning is inert. Evaluating it there measures the regime, not the
  policy -- the same trap as lambda in an oversupplied fleet.

## The ceiling that bounds all of this

**52% of pickups already have the vehicle in the requesting zone**, and the
achieved median pickup ETA (7.7 min) sits just above the floor that zone
quantisation imposes (6.3 min, the median same-zone travel time).

For more than half of all trips the optimiser has already placed a vehicle in
the correct zone and the world model still charges it six minutes, because that
is the finest spatial resolution the data can express. This is the quantified
cost of the constraint noted at the very top of `CLAUDE.md` -- no lat/lon since
2017 -- and it bounds everything above it:

- it is why batching's gains are 5-15% rather than 50%,
- it is why repositioning has almost nothing to correct,
- and it is why a perfect forecast changes nothing.

Repositioning is the kind of policy that pays in a sprawling, low-density
service area where the nearest vehicle may be twenty minutes away. Manhattan at
zone resolution is the opposite case.

## Reproducing

```bash
uv run python scripts/01_prepare_data.py    # raw parquet -> cached slice
uv run python scripts/02_build_matrix.py    # fit on train split
uv run python scripts/03_validate_matrix.py # test on holdout, write figure
uv run python scripts/04_run_v0.py          # greedy, fleet-size sweep, KPI table
uv run python scripts/05_v0_figure.py       # sweep + figure
uv run python scripts/06_frontier.py        # 6 windows x 6 lambdas, 37 runs
uv run python scripts/07_frontier_figure.py # the headline frontier
uv run python scripts/08_fleet_robustness.py # frontier vs fleet size, 36 runs
uv run python scripts/09_policy3.py         # repositioning, dumb vs oracle
uv run pytest -q                            # 20 tests incl. fixed-seed golden run
```

## Layout

```
src/fleetsim/
  config.py              paths, scope, and every decision that is a number
  data/prepare.py        raw parquet -> cached slice + manifest
  world/travel_time.py   the matrix: fit, fallback hierarchy, lookup
  world/validate.py      holdout scoring against baselines
  sim/fleet.py           layer 3: vehicle state in parallel arrays
  sim/engine.py          layer 4: the event loop
  sim/metrics.py         layer 6: streaming KPI aggregation
  policy/base.py         layer 5: the interface, shaped for policy 4
  policy/greedy.py       policy 1: the baseline
  policy/batched.py      policy 2: batched min-cost assignment
  policy/repositioning.py policy 3: min-cost flow toward forecast demand
  world/forecast.py      dumb historical mean, and the oracle bound
  experiment.py          layer 7: scenarios held constant across a sweep
```
