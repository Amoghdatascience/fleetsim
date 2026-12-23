"""Step 4: retrain before each simulated day and forecast its 96 buckets.

    uv run python -m forecasting.export

For each simulated day d (Mon Jun 24 - Fri Jun 28):
  1. Calibration model: fit on targets before d-7 with the boosting rounds
     Step 3 chose, then estimate the per-tier conformal corrections on the 7
     days [d-7, d).
  2. Final model: refit on every target before d with the same rounds and
     apply those corrections. Reusing corrections estimated on a slightly
     smaller model is an approximation; realised coverage on the simulated
     days is measured and written out below so it is checked, not assumed.
  3. Forecast every bucket of d. A bucket's features read data through two
     buckets earlier, which on day d includes that morning's actual requests:
     a rolling update every 15 minutes, never the bucket itself or later.

Writes forecasting/forecasts.csv (day, bucket_start, zone, zone_index, p50,
p90, p10) and forecasting/results/simday_forecast_metrics.json.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fleetsim.data.prepare import load_slice
from fleetsim.sim.engine import requests_from_frame
from fleetsim.world import forecast as F
from fleetsim.world.learned_forecast import BucketForecast
from fleetsim.world.travel_time import TravelTimeMatrix
from forecasting import SIM_DAYS
from forecasting import baselines as BL
from forecasting.counts import load_matrix
from forecasting.features import MIN_HISTORY, frame_for, positions
from forecasting.model import TIERS, IntervalModel, PointModel, coverage_by_tier, zone_tiers
from forecasting.zones import ZoneMap

HERE = Path(__file__).resolve().parent
FORECASTS_CSV = HERE / "forecasts.csv"
RESULTS = HERE / "results"


def forecast_day(demand, times, day: dt.date, rounds: dict) -> dict:
    Z = demand.shape[1]
    first = times[MIN_HISTORY]
    cal_start = day - dt.timedelta(days=7)
    pre = positions(times, first, cal_start)
    cal = positions(times, cal_start, day)
    allpre = positions(times, first, day)
    target = positions(times, day, day + dt.timedelta(days=1))
    assert len(target) == 96 and times[allpre[-1]] < pd.Timestamp(day)

    X_pre, y_pre, _, _ = frame_for(demand, times, pre)
    X_cal, y_cal, _, z_cal = frame_for(demand, times, cal)
    X_all, y_all, _, _ = frame_for(demand, times, allpre)
    # Features for bucket j of day d read demand only through j-2, so earlier
    # buckets of d are visible (rolling update) and j itself never is.
    # tests/test_forecasting.py checks this by corrupting every row from j-1 on.
    X_day, _, _, z_day = frame_for(demand, times, target)

    tiers = zone_tiers(demand[allpre].sum(axis=0))

    calib = IntervalModel(rounds["q10"], rounds["q90"]).fit(X_pre, y_pre)
    calib.calibrate(X_cal, y_cal, tiers[z_cal], mondrian=True)

    point = PointModel(rounds["point"]).fit(X_all, y_all)
    interval = IntervalModel(rounds["q10"], rounds["q90"]).fit(X_all, y_all)
    interval.q_hat = dict(calib.q_hat)
    p50 = point.predict(X_day)
    p10, p90 = interval.interval(X_day, tiers[z_day])
    return {"p50": p50.reshape(96, Z), "p10": p10.reshape(96, Z), "p90": p90.reshape(96, Z),
            "tiers": tiers, "q_hat": {TIERS[k]: v for k, v in calib.q_hat.items()},
            "target": target}


def main() -> None:
    t0 = time.perf_counter()
    world = TravelTimeMatrix.load()
    zmap = ZoneMap.from_world(world)
    demand, times = load_matrix(zmap)
    rounds = json.loads((RESULTS / "settings.json").read_text())
    Z = demand.shape[1]
    df = load_slice()
    hist_obj = F.historical_mean(df[df["split"] == "train"], world.zone_ids)
    tick_s = BL.ticks()

    rows, metrics = [], {}
    pooled = {k: ([], []) for k in ("lgbm_p50", "lgbm_p90", "historical_average", "oracle")}
    for day in SIM_DAYS:
        t1 = time.perf_counter()
        r = forecast_day(demand, times, day, rounds)
        tgt = r["target"]
        y = demand[tgt]                       # (96, Z) actual, for scoring only
        tier_rows = np.tile(r["tiers"], 96)
        cov = coverage_by_tier(y.reshape(-1), r["p10"].reshape(-1), r["p90"].reshape(-1), tier_rows)
        shipped = BL.hist_profile(demand, times, BL.SHIPPED_HIST_DAYS)
        reqs = requests_from_frame(df, day, world)
        act = BL.realised_windows(reqs, Z, tick_s)
        fcs = {
            "lgbm_p50": BucketForecast("lgbm-p50", r["p50"].T),
            "lgbm_p90": BucketForecast("lgbm-p90", r["p90"].T),
            "historical_average": hist_obj,
            "oracle": F.oracle(reqs, world.zone_ids),
        }
        win = {}
        for k, f in fcs.items():
            p = BL.window_preds(f, tick_s)
            pooled[k][0].append(p)
            pooled[k][1].append(act)
            win[k] = BL.window_metrics(p, act)
        metrics[str(day)] = {
            "bucket_mae": {
                "lgbm_p50": float(np.abs(r["p50"] - y).mean()),
                "historical_average": float(np.abs(shipped - y).mean()),
                "same_bucket_last_week": float(np.abs(BL.last_week(demand, tgt) - y).mean()),
                "mean_same_bucket_4w": float(np.abs(BL.mean_4w(demand, tgt) - y).mean()),
            },
            "coverage_80": cov,
            "q_hat": r["q_hat"],
            "repositioning_windows": win,
            "seconds": round(time.perf_counter() - t1, 1),
        }
        bucket_times = times[tgt]
        for j in range(96):
            for i in range(Z):
                rows.append((str(day), bucket_times[j], zmap.location_id(i), i,
                             r["p50"][j, i], r["p90"][j, i], r["p10"][j, i]))
        print(f"  {day}: bucket MAE {metrics[str(day)]['bucket_mae']['lgbm_p50']:.2f} "
              f"(hist {metrics[str(day)]['bucket_mae']['historical_average']:.2f}), "
              f"coverage {cov['overall']:.3f} busy {cov['busy']:.3f}  "
              f"({metrics[str(day)]['seconds']}s)", flush=True)

    out = pd.DataFrame(rows, columns=["day", "bucket_start", "zone", "zone_index", "p50", "p90", "p10"])
    out.to_csv(FORECASTS_CSV, index=False, float_format="%.4f")

    summary = {
        "historical_average_days": [str(d) for d in BL.SHIPPED_HIST_DAYS],
        "historical_average_overlaps_sim_days": any(d >= SIM_DAYS[0] for d in BL.SHIPPED_HIST_DAYS),
        "rounds": rounds,
        "per_day": metrics,
        "pooled_repositioning_windows": {
            k: BL.window_metrics(np.vstack(p), np.vstack(a)) for k, (p, a) in pooled.items()},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (RESULTS / "simday_forecast_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["pooled_repositioning_windows"], indent=2))
    print(f"wrote {FORECASTS_CSV} ({len(out):,} rows) in {summary['seconds']}s")


if __name__ == "__main__":
    main()
