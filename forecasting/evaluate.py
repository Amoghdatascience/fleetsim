"""Step 3: train, calibrate and score the forecaster against baselines.

    uv run python -m forecasting.evaluate

Time split over the 8 weeks before the first simulated day:
    weeks 1-6  Apr 29 - Jun 9   training (targets from May 6, once a week of lags exists)
    week 7     Jun 10 - Jun 16  early stopping and conformal calibration
    week 8     Jun 17 - Jun 23  test; contains Juneteenth (Wed Jun 19)

Writes forecasting/results/forecast_metrics.json and settings.json (the
boosting rounds Step 4 reuses).
"""

from __future__ import annotations

import datetime as dt
import json
import time

import numpy as np

from fleetsim.data.prepare import load_slice
from fleetsim.sim.engine import requests_from_frame
from fleetsim.world import forecast as F
from fleetsim.world.learned_forecast import BucketForecast
from fleetsim.world.travel_time import TravelTimeMatrix
from forecasting import BUCKETS_PER_DAY, HOLIDAYS
from forecasting import baselines as BL
from forecasting.counts import load_matrix
from forecasting.features import MIN_HISTORY, frame_for, positions
from forecasting.model import (TIERS, IntervalModel, PointModel, coverage_by_tier,
                               width_by_tier, zone_tiers)
from forecasting.zones import ZoneMap
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
TRAIN_END = dt.date(2024, 6, 10)
CAL_END = dt.date(2024, 6, 17)
TEST_END = dt.date(2024, 6, 24)
JUNETEENTH = dt.date(2024, 6, 19)


def mae(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).mean())


def main() -> None:
    t0 = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    world = TravelTimeMatrix.load()
    zmap = ZoneMap.from_world(world)
    demand, times = load_matrix(zmap)
    Z = demand.shape[1]

    tr = positions(times, times[MIN_HISTORY], TRAIN_END)
    ca = positions(times, CAL_END - dt.timedelta(days=7), CAL_END)
    te = positions(times, CAL_END, TEST_END)
    X_tr, y_tr, _, z_tr = frame_for(demand, times, tr)
    X_ca, y_ca, _, z_ca = frame_for(demand, times, ca)
    X_te, y_te, t_te, z_te = frame_for(demand, times, te)

    tiers = zone_tiers(demand[tr].sum(axis=0))
    tier_ca, tier_te = tiers[z_ca], tiers[z_te]

    point = PointModel().fit(X_tr, y_tr, X_ca, y_ca)
    interval = IntervalModel().fit(X_tr, y_tr, X_ca, y_ca)
    p50 = point.predict(X_te)

    # Upgrade #1: one conformal correction per tier vs one overall.
    lo_raw, hi_raw = interval.raw_interval(X_te)
    interval.calibrate(X_ca, y_ca, tier_ca, mondrian=False)
    lo_g, hi_g = interval.interval(X_te, tier_te)
    q_global = dict(interval.q_hat)
    interval.calibrate(X_ca, y_ca, tier_ca, mondrian=True)
    lo_m, hi_m = interval.interval(X_te, tier_te)

    # Row masks over the long test frame.
    dates = np.array([d.date() for d in times[te]]).repeat(Z)
    weekday = np.array([d.weekday() < 5 for d in dates])
    subsets = {
        "weekdays (Jun 17-21)": weekday,
        "weekdays excl. Jun 19": weekday & (dates != JUNETEENTH),
        "Jun 19 only": dates == JUNETEENTH,
        "all 7 days": np.ones_like(weekday),
    }

    # Baselines, one row per (target bucket, zone) like the model's output.
    lw = BL.last_week(demand, te).reshape(-1)
    m4 = BL.mean_4w(demand, te).reshape(-1)
    bod = np.tile(np.repeat(np.arange(BUCKETS_PER_DAY), Z), len(te) // BUCKETS_PER_DAY)
    zz = z_te
    shipped = BL.hist_profile(demand, times, BL.SHIPPED_HIST_DAYS)
    refit_days = BL.weekdays_before(CAL_END, len(BL.SHIPPED_HIST_DAYS))
    refit = BL.hist_profile(demand, times, refit_days)
    hist_shipped = shipped[bod, zz]
    hist_refit = refit[bod, zz]

    bucket_mae = {}
    for name, m in subsets.items():
        row = {
            "rows": int(m.sum()),
            "lgbm_p50": mae(p50[m], y_te[m]),
            "same_bucket_last_week": mae(lw[m], y_te[m]),
            "mean_same_bucket_4w": mae(m4[m], y_te[m]),
        }
        wk = m & weekday
        if wk.any() and wk.sum() == m.sum():  # historical average is a weekday profile
            row["historical_average_shipped_IN_SAMPLE"] = mae(hist_shipped[m], y_te[m])
            row["historical_average_refit"] = mae(hist_refit[m], y_te[m])
        bucket_mae[name] = row

    mae_by_tier = {
        TIERS[k]: {
            "lgbm_p50": mae(p50[(tier_te == k) & weekday], y_te[(tier_te == k) & weekday]),
            "historical_average_refit": mae(hist_refit[(tier_te == k) & weekday],
                                            y_te[(tier_te == k) & weekday]),
        }
        for k in range(3)
    }

    # Coverage is reported on every subset so Juneteenth cannot hide.
    cov = {}
    for name, m in subsets.items():
        cov[name] = {
            "raw_quantile": coverage_by_tier(y_te[m], lo_raw[m], hi_raw[m], tier_te[m]),
            "global_cqr": coverage_by_tier(y_te[m], lo_g[m], hi_g[m], tier_te[m]),
            "mondrian_cqr": coverage_by_tier(y_te[m], lo_m[m], hi_m[m], tier_te[m]),
        }
    widths = {
        "global_cqr": width_by_tier(lo_g[weekday], hi_g[weekday], tier_te[weekday]),
        "mondrian_cqr": width_by_tier(lo_m[weekday], hi_m[weekday], tier_te[weekday]),
    }

    # The windows repositioning actually asks for: [t, t+15 min) every 2 min,
    # scored against the slice's exact request times. June 19 is not in the
    # slice, so these are the other four test weekdays.
    df = load_slice()
    tick_s = BL.ticks()
    hist_obj = F.historical_mean(df[df["split"] == "train"], world.zone_ids)
    window = {}
    pooled = {k: ([], []) for k in ("lgbm_p50", "historical_average_shipped_IN_SAMPLE",
                                    "historical_average_refit", "same_bucket_last_week")}
    for day in sorted(set(dates[weekday])):
        if day == JUNETEENTH:
            continue
        reqs = requests_from_frame(df, day, world)
        act = BL.realised_windows(reqs, Z, tick_s)
        day_pos = positions(times, day, day + dt.timedelta(days=1))
        sel = np.isin(te, day_pos)
        fc = {
            "lgbm_p50": BucketForecast("lgbm-p50", p50.reshape(len(te), Z)[sel].T),
            "historical_average_shipped_IN_SAMPLE": hist_obj,
            "historical_average_refit": BL.hist_binned(refit),
            "same_bucket_last_week": BucketForecast("last-week", demand[day_pos - 7 * BUCKETS_PER_DAY].T),
        }
        for k, f in fc.items():
            pooled[k][0].append(BL.window_preds(f, tick_s))
            pooled[k][1].append(act)
    for k, (p, a) in pooled.items():
        window[k] = BL.window_metrics(np.vstack(p), np.vstack(a))

    out = {
        "split": {
            "train_targets": [str(times[tr[0]]), str(times[tr[-1]])],
            "calibration": [str(times[ca[0]]), str(times[ca[-1]])],
            "test": [str(times[te[0]]), str(times[te[-1]])],
        },
        "holidays_in_feature": sorted(str(d) for d in HOLIDAYS),
        "rounds": {"point": point.num_boost_round, "q10": interval.rounds_lo,
                   "q90": interval.rounds_hi},
        "tiers": {TIERS[k]: [zmap.location_id(i) for i in np.flatnonzero(tiers == k)]
                  for k in range(3)},
        "historical_average": {
            "shipped_days": [str(d) for d in BL.SHIPPED_HIST_DAYS],
            "shipped_note": "fleetsim's existing forecast. Its days overlap test week "
                            "(Jun 17, 18, 20, 21), so on the test week it is in-sample "
                            "and its score is optimistic. It does NOT overlap the "
                            "simulated days (Jun 24-28).",
            "refit_days": [str(d) for d in refit_days],
            "refit_note": "Same rule (non-holiday weekdays, hourly mean), fitted on the "
                          f"{len(refit_days)} weekdays before the test week. Fair comparison.",
        },
        "bucket_mae_15min": bucket_mae,
        "bucket_mae_by_tier_weekdays": mae_by_tier,
        "coverage_80": cov,
        "q_hat": {"global": q_global[0], "mondrian": {TIERS[k]: v for k, v in interval.q_hat.items()}},
        "mean_interval_width_weekdays": widths,
        "repositioning_windows_test_weekdays_excl_jun19": window,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (RESULTS / "forecast_metrics.json").write_text(json.dumps(out, indent=2))
    (RESULTS / "settings.json").write_text(json.dumps(out["rounds"], indent=2))
    print(json.dumps({k: out[k] for k in ("rounds", "bucket_mae_15min", "q_hat",
                                          "repositioning_windows_test_weekdays_excl_jun19")},
                     indent=2))
    for name in ("weekdays (Jun 17-21)", "weekdays excl. Jun 19"):
        print(name, json.dumps(cov[name], indent=1))
    print(f"{out['seconds']}s")


if __name__ == "__main__":
    main()
