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
| 3. Fleet state | not started |
| 4. Event loop | not started |
| 5. Dispatch policy | not started |
| 6. Metrics | not started |
| 7. Experiment harness | not started |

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

## Reproducing

```bash
uv run python scripts/01_prepare_data.py    # raw parquet -> cached slice
uv run python scripts/02_build_matrix.py    # fit on train split
uv run python scripts/03_validate_matrix.py # test on holdout, write figure
```

## Layout

```
src/fleetsim/
  config.py              paths, scope, and every decision that is a number
  data/prepare.py        raw parquet -> cached slice + manifest
  world/travel_time.py   the matrix: fit, fallback hierarchy, lookup
  world/validate.py      holdout scoring against baselines
```
