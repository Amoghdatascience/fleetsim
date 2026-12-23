# Step 0 notes: how fleetsim feeds demand to repositioning

Written from reading the code on `main` at `754aa57`. Nothing has been run
locally yet: `data/raw/` is git-ignored and empty in a fresh clone, so the slice
and the travel-time matrix have to be rebuilt first (scripts 01 and 02). That
rebuild must reproduce the SHA-256 in `data/cache/manhattan_weekday_2024-06.manifest.json`
or `load_slice()` refuses to run.

## 1. Data and simulated dates

- **File type: HVFHV (high-volume ride-hail), not yellow taxi.**
  `config.TRIPS_PARQUET = data/raw/fhvhv_tripdata_2024-06.parquet`
  (`src/fleetsim/config.py:19`). One month only. `CLAUDE.md` says "do not add
  more months without a specific reason". This work is that reason, and the
  README should say so.
- **Demand time is `request_datetime`, not `pickup_datetime`.** Request times
  come from `requests_from_frame` (`src/fleetsim/sim/engine.py:293-312`) and the
  hour column from `prepare.py:84`. The forecaster has to count requests, not
  pickups. The SQL in the original plan uses `pickup_datetime`, which is wrong.
- **Filters** (`src/fleetsim/data/prepare.py:72-185`): origin **and**
  destination in Manhattan, June only, Mon-Fri, Juneteenth excluded, timestamps
  ordered, trip time between 60 s and 3 h, trip miles between 0.1 and 100,
  every operator kept (Lyft has no `on_scene`).
- **Split** (`config.py:36-37`): days 1-21 are `train` (they fit the matrix
  and the historical mean), days 22-30 are `holdout`. After the weekday filter
  the slice spans 2024-06-03 to 2024-06-28.
- **Simulated day: Monday 2024-06-24.** `Scenario.load()` with no argument
  takes the first holdout date (`src/fleetsim/experiment.py:50-51`). All
  existing scripts, including the 5-seed runs, use that one full day, 00:00-24:00.
  The first hour is warm-up and the last 15 minutes are not counted (`config.py:96-110`).

**What this means for the 8-week window:** Mon 2024-04-29 to Sun 2024-06-23.
That needs three files: `fhvhv_tripdata_2024-04` (only Apr 29-30),
`-05` and `-06`. Each is about 500 MB. Two things fall in that window:
Memorial Day (Mon 27 May, week 5) and Juneteenth (Wed 19 Jun, **in test week 8**).
Both go in the holiday feature, and test metrics are reported with and without
Juneteenth.

## 2. Spatial unit

- **TLC LocationID**, restricted to Manhattan, read from
  `taxi_zone_lookup.csv` (`config.manhattan_zone_ids`, `config.py:157`).
  That gives 69 IDs, but the matrix has **67 zones**: 103/104 (the islands)
  have no trips (`CLAUDE.md`, "Data gotchas").
- Inside the simulator, zones are **matrix indices 0..66 in `world.zone_ids`
  order**, not LocationIDs. The translation happens once in
  `requests_from_frame`. Any forecast handed to the simulator must be an array
  in that order.
- The forecaster can train on Manhattan-to-Manhattan trips keyed by
  `PULocationID` and reindex to `world.zone_ids` at export. Zone-hours with
  no trips are filled with 0.

## 3. Where repositioning gets its demand

- Policy: `BatchedWithRepositioning` (`src/fleetsim/policy/repositioning.py`).
  The forecast is **injected** as a constructor argument (`:30`). It runs every
  `reposition_every=4` ticks of `window_s=30` s, so every 2 minutes (`:65-72`).
- Demand read: `demand = self.forecast.expected(now, self.horizon_s)`
  (`repositioning.py:84`), with `horizon_s = 900` s, i.e. expected requests per
  zone over the next 15 minutes.
- **Targets are proportional** (`:88-92`):
  `target = idle.size * demand / demand.sum()`. The forecast's overall level
  cancels out and only its shape across zones matters. **So `forecast_p90`
  differs from `forecast_p50` only by shifting idle cars toward zones where p90
  is high relative to p50.** It does not position more cars in total. That is
  still a valid experiment, but the README must describe it accurately.
- The forecast interface is `BinnedForecast` (`src/fleetsim/world/forecast.py:30-46`):
  a `(67, 288)` array of expected requests per 5-minute bin. Two builders exist:
  - `historical_mean(df_train, zone_ids)` (`:55-72`): mean requests per
    zone-hour across the train weekdays (June 3-21 minus the 19th), spread
    evenly over the 12 bins of each hour. **This is what fleetsim uses today.**
  - `oracle(requests, zone_ids)` (`:75-88`): the realised demand of the
    simulated day. It is already implemented as an upper bound.
- `score(forecast, truth)` (`:91-118`) already measures forecast error at the
  15-minute horizon (MAE, RMSE, correlation, share misallocated).

**Consequence for Step 5: `repositioning.py` needs no changes.** A new mode is
just another `BinnedForecast` builder, so the default behavior stays identical
without any effort.

## 4. How a run is configured, and seeds

- There is no CLI or config file. Each `scripts/NN_*.py` builds a `Scenario`
  and policy objects in Python and calls `experiment.run(...)` or
  `run_seeds(...)` (`experiment.py:80-201`).
- Repositioning comparisons run at **fleet 5000** with a 20-minute
  reachability cap (`max_reposition_eta_s=1200`) and `BatchedAssignment(30, 0.0)`
  underneath (`scripts/19_seed_intervals.py:37-44`).
- **Seeds**: `DEFAULT_SEEDS = (20240603, 1, 2, 3, 4)` (`experiment.py:179`).
  A seed only sets the initial vehicle placement and state of charge
  (`FleetState.seeded_by_demand`). Demand is the same in every run. Paired
  differences use a t-interval in `paired_ci` (`experiment.py:193-218`).
  Step 6 can reuse this directly.

## 5. Runtime

Not measured locally yet, since the data isn't downloaded. The `runtime_s`
recorded in `data/artifacts/seed_runs_fixed.csv` gives **about 3 s per full
simulated day** for repositioning at fleet 5000 (no repositioning 3.0 s,
historical 2.9 s, oracle 2.9 s). Four or five modes × 5 seeds should take
about a minute. Data download and preparation will dominate the time.

## 6. Findings that change the plan (decisions needed)

**A. The repo already shows that a better forecast doesn't help.**
Five paired seeds on 2024-06-24, fleet 5000 (`seed_runs_fixed.csv`,
README "The oracle is strictly worse than the dumb forecast"):

| config | wait p50 | wait mean | empty mi/trip | moves |
|---|---|---|---|---|
| no repositioning | 7.31 | 7.78 | 0.913 | 0 |
| historical mean | 6.88 | 7.20 | 1.644 | 56,033 |
| oracle | 6.94 | 7.22 | 1.931 | 64,877 |

The oracle is 1.0% *worse* than the historical mean on wait [+0.3, +1.6] and
uses 17% more empty miles. Perfect foresight doesn't help, so a LightGBM
forecast that lands between the two is very likely to show no gain on wait.
The prior expectation is a null result for this formulation. That is fine
under the ground rules, but you should expect it before spending days on it.
The parts likely to show a real result: forecast accuracy (MAE and calibrated
coverage at 15 minutes against historical mean) and possibly empty miles.

**B. "% of oracle gain captured" is undefined here.** The oracle's gain over
the historical mean is negative, so the ratio's sign flips and it means nothing.
Proposal: report gains against **no repositioning** (both historical and oracle
improve on that), and drop the ratio if the oracle still doesn't beat
historical. Also, `unserved_pct` is 0.0 at fleet 5000 in every config, so
"unserved riders" can't separate the modes. Either drop it or add a tighter
fleet (4000) as a second regime.

**C. "reactive = what fleetsim does today" doesn't match the code.** Today the
policy uses the **historical-mean forecast**, not past orders. Proposed modes:

| mode | demand fed to repositioning |
|---|---|
| `none` | no repositioning (existing baseline) |
| `historical` | today's behavior, unchanged default |
| `reactive` | new: trailing realised demand (last hour, or last 15 min) |
| `forecast_p50` | LightGBM next-hour point forecast, ÷12 per 5-min bin |
| `forecast_p90` | upper bound of the calibrated 80% interval, ÷12 per bin (only shape matters, see section 3) |
| `oracle` | existing ceiling |

**D. A design-brief tension to mention in the README.** The docstring in
`world/forecast.py` argues the forecast was kept deliberately dumb so gains
could be attributed to the optimiser. This experiment answers a different
question ("does forecast quality matter to the optimiser?"), so it doesn't
contradict that. The README section should present it that way.

**E. Smaller adaptations:**
- Copy `features.py` from taxi-demand-forecasting with `N_ZONES` 73 → 67,
  the 2017 holiday set swapped for 2024 (May 27, Jun 19) and no weather. The
  maximum lag is 672 h (4 weeks), so the first 4 of the 8 weeks have NaN
  long lags. LightGBM handles NaN, but it means fewer than 6 weeks of full-feature training rows.
- Train on all days (lags need a continuous series) and report test metrics on
  weekdays, since fleetsim only simulates weekdays.
- Apply the same validity filters as `prepare.py` in the DuckDB count so the
  training demand matches the simulator's definition. Add a test that the
  DuckDB counts for June 3-21 equal the slice's counts.
- New dependencies (`lightgbm`, `duckdb`) go in an optional `forecast`
  dependency group in `pyproject.toml` and `uv.lock`. The core simulator
  stays lean and CI is unaffected.
- Hourly → 5-minute bins: divide by 12, the same convention as
  `historical_mean`. A forecast for hour h uses real demand through h-1 of
  June 24 (a rolling hourly update), which is legitimate and different from the oracle.

## Resolution (after review)

Decisions taken: count by `request_datetime` with fleetsim's filters (verified
exact against the slice); 15-minute buckets with lags >= 2 buckets; modes
`no_repositioning`, `historical_average` (default), `forecast_p50`,
`forecast_p90`, `oracle`; gains reported against both references, with the
oracle-share ratio reported only if the oracle beats the default (it does
not); fleet 4000 added as a second regime; simulated days Jun 24-28, each
with a retrain on all prior data. The historical average uses Jun 3-21
weekdays minus Jun 19: no overlap with the simulated days. Results and
caveats are in README, "Policy 3, revisited".
