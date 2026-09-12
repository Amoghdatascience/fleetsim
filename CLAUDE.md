# Fleet Simulation & Dispatch -- design brief

> **What this file is.** The design brief for this project, written before any
> of it was built: the scope, the architecture, the policy ladder, and explicit
> predictions about where the performance problems would be. It is preserved
> essentially unedited, so that `README.md` can cite it at the several points
> where it turned out to be wrong -- most sharply on the hot path, which it
> predicted would be the assignment solve and which profiling showed to be
> zone-ID translation in the nearest-vehicle search.
>
> The one section that grew during the build is *Data gotchas*, which is a log
> of things learned the hard way and kept so they are not rediscovered.
>
> (It is named `CLAUDE.md` because that is the filename Claude Code reads as
> project context. Nothing in here depends on that.)

Discrete-event simulator for a ride-hailing / robotaxi fleet, with dispatch
policy as a pluggable interface. Replays real NYC demand and compares
optimization policies against a greedy baseline.

The point of the project is the **comparison between policies** and the
**performance work on the engine** — not the simulator existing.

## Data

Source: NYC TLC trip records, High Volume For-Hire Vehicle (HVFHV) dataset.
Official page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

Working slice: `fhvhv_tripdata_2024-06.parquet`, one weekday in Manhattan.
One month is deliberate — weeks 1–3 train the demand forecast, week 4 is
held out for validation. Do not add more months without a specific reason.

Supporting files:
- Zone lookup: `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`
- Zone shapefile: `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip`

### Data gotchas (learned the hard way — do not rediscover)

- **HVFHV, not yellow taxi.** Yellow trips are street hails, so there is no
  dispatch decision in the source. HVFHV is app-dispatched and carries
  request/on-scene timestamps, which give observed rider wait times.
- **No lat/lon.** From 2017 onward, records use `PULocationID` / `DOLocationID`
  over 263 taxi zones. Distances come from a precomputed 263×263 zone
  travel-time matrix, not from coordinates. There is no spatial index to build.
- The zone shapefile link is labeled PARQUET on the TLC page but is a zipped
  shapefile. Read it with geopandas.
- HVFHV coverage starts February 2019, not January.
- 2025+ files add a `cbd_congestion_fee` column; naive multi-year concat breaks.
- Exclude June 19 (Juneteenth) — atypical demand.
- **Lyft does not report `on_scene_datetime`.** Coverage is 0.3% for Lyft
  (HV0005) vs 100% for Uber (HV0003) on Manhattan trips. Dropping null
  `on_scene` therefore silently makes the slice Uber-only and discards 24% of
  demand. Keep every operator for demand and trip duration; tag rows for
  whether they can supply observed-wait ground truth.
- Zones 103/104 (Governors/Ellis/Liberty Island) have no trips — they are
  Manhattan borough but have no road access. The matrix is 67x67, not 69x69.
- Cell coverage and traffic coverage are different things. 8.3% of matrix
  cells fall back to a global estimate, but those cells carry only 0.03% of
  actual holdout trips.

### Input must be reproducible

Cache the development slice to a fixed local file. Profiling numbers are
meaningless if the input changes between runs — an optimization becomes
indistinguishable from a data change.

## Architecture

Event-driven, not fixed-timestep: a heap of events (request arrival, pickup,
dropoff, charge complete, reposition arrival). This is a defended design
decision, not an accident.

Dispatch policies implement one interface so they can be swapped and compared
on identical inputs.

## Policy ladder

Build in order. Each exists so the next has something to beat.

1. **Greedy nearest-vehicle** — baseline.
2. **Batched min-cost assignment** — accumulate requests over a window, solve
   bipartite matching (`scipy.optimize.linear_sum_assignment` or min-cost flow).
   Cost = pickup ETA + waiting penalty. Sweep the batching window and plot the
   rider-wait vs match-quality frontier. This curve is the headline result.
3. **Repositioning** — min-cost flow from idle-vehicle distribution to forecast
   demand by zone. Keep the forecast dumb (historical mean by zone-hour) so
   results attribute to the optimization, not to a prediction model.
4. **Charging** — model a charging session as a pseudo-request competing for the
   same vehicles in the same min-cost problem, priced by the opportunity cost of
   pulling a car offline. Compare against a naive state-of-charge threshold.

## Performance work

This half is as important as the optimization half.

- Profile **after** step 2, when there's something worth profiling.
  `cProfile` + `py-spy` for time, `memray` for allocations.
- Expected hot paths: the assignment solve and per-event object overhead.
  (Not nearest-neighbor search — see the no-coordinates note above.)
- Memory target is **history accumulation**, which is what kills long runs:
  `slots=True` dataclasses, NumPy structured arrays for vehicle state instead
  of an object per car, streaming metric aggregation instead of retaining
  every event.
- Commit profile output alongside each fix so the before/after is visible in
  git history, not just claimed in the README.
- Deliverable chart: peak RSS vs (fleet size × simulated days).

## Validation

- Hold out data the simulator never sees. Compare simulated trip-duration and
  pickup-location distributions with KS and Wasserstein.
- Because HVFHV has request and on-scene timestamps, also validate simulated
  rider wait against observed rider wait — the KPI the dispatch policy is
  actually optimizing.
- Fixed-seed golden run asserting KPIs stay within tolerance.
- GitHub Actions benchmark that fails the build on runtime or memory regression.

## Non-goals

- **No map visualization.** It's the most fun part and teaches nothing the
  project is meant to demonstrate.
- **No reinforcement learning.** Tempting, but it makes results noisy and hides
  the optimization work. Only as a stretch after the OR baselines are solid.
- **No Go rewrite.** If systems depth is wanted, a Cython or numba extension on
  the hot inner loop is the more relevant demonstration.

## Working notes

- KPIs: mean rider wait, vehicle utilization, unserved requests, deadhead miles.
- v0 = event loop + greedy + KPI table. Everything else is additive to something
  that already runs.
- The README should state the question the simulator answers, and get revised as
  results come in.
