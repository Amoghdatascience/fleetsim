"""Step 6: every demand source x simulated day x seed, with paired intervals.

    uv run python -m forecasting.run_experiment            # fleet 5000 and 4000
    uv run python -m forecasting.run_experiment --fleets 5000

Modes (the demand object handed to BatchedWithRepositioning, which is not
modified; no_repositioning is plain BatchedAssignment):

    no_repositioning     reference: what repositioning is measured against
    historical_average   fleetsim's existing forecast -- the default, unchanged
    forecast_p50         LightGBM 15-minute forecast (Poisson mean)
    forecast_p90         upper bound of the calibrated 80% interval
    oracle               realised demand of the day; a ceiling, not a policy

Days Mon Jun 24 - Fri Jun 28 2024, seeds experiment.DEFAULT_SEEDS. Runs are
paired: same day and seed across modes, so the seed's vehicle placement noise
cancels in the differences. Per-day intervals use the 5 seeds (n=5); pooled
intervals use all 25 (day, seed) pairs (n=25), treating them as independent.

Writes forecasting/results/repositioning_runs.csv (one row per run),
repositioning_results.csv (paired comparisons), runtime.json, and
figures/forecast_repositioning.png.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.experiment import DEFAULT_SEEDS, Scenario, run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.repositioning import BatchedWithRepositioning
from fleetsim.world import forecast as F
from fleetsim.world import learned_forecast as L
from forecasting import SIM_DAYS

RESULTS = Path(__file__).resolve().parent / "results"
MODES = ("no_repositioning", "historical_average", "forecast_p50", "forecast_p90", "oracle")
METRICS = ("wait_all_mean_min", "wait_all_p50_min", "wait_all_p90_min",
           "unserved_pct", "empty_mi_per_trip", "repositions")


def demand_sources(sc: Scenario, hist) -> dict:
    zid = sc.world.zone_ids
    return {
        "historical_average": hist,
        "forecast_p50": L.forecast_p50(sc.day, zid),
        "forecast_p90": L.forecast_p90(sc.day, zid),
        "oracle": F.oracle(sc.requests, zid),
    }


def make_policy(mode: str, sources: dict):
    if mode == "no_repositioning":
        return BatchedAssignment(30, 0.0)
    return BatchedWithRepositioning(sources[mode], 30, 0.0)


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """b - a: mean, 95% t-interval, and the same relative to a's mean."""
    d = b - a
    n = len(d)
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    base = a.mean()
    return {"n": n, "a_mean": a.mean(), "b_mean": b.mean(), "diff": d.mean(),
            "ci_low": d.mean() - half, "ci_high": d.mean() + half,
            "pct": 100 * d.mean() / base if base else np.nan,
            "pct_low": 100 * (d.mean() - half) / base if base else np.nan,
            "pct_high": 100 * (d.mean() + half) / base if base else np.nan}


def compare(runs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for fleet, g in runs.groupby("fleet"):
        for scope, sub in [("pooled", g)] + [(str(d), x) for d, x in g.groupby("day")]:
            wide = {m: sub[sub["mode"] == m].sort_values(["day", "seed"]) for m in MODES}
            for ref in ("historical_average", "no_repositioning"):
                for mode in MODES:
                    if mode == ref:
                        continue
                    a, b = wide[ref], wide[mode]
                    assert list(zip(a["day"], a["seed"])) == list(zip(b["day"], b["seed"]))
                    for key in METRICS:
                        out.append({"fleet": fleet, "scope": scope, "baseline": ref,
                                    "mode": mode, "metric": key}
                                   | paired(a[key].to_numpy(float), b[key].to_numpy(float)))
    return pd.DataFrame(out)


def oracle_share(cmp: pd.DataFrame) -> pd.DataFrame:
    """(mode gain) / (oracle gain) on mean wait, relative to historical_average.

    Only meaningful if the oracle itself beats historical_average, i.e. its
    paired interval lies entirely below zero. Otherwise reported as NaN with
    the reason, rather than as a number whose sign means nothing.
    """
    rows = []
    c = cmp[(cmp["scope"] == "pooled") & (cmp["baseline"] == "historical_average")
            & (cmp["metric"] == "wait_all_mean_min")]
    for fleet, g in c.groupby("fleet"):
        orc = g[g["mode"] == "oracle"].iloc[0]
        valid = orc["ci_high"] < 0
        for mode in ("forecast_p50", "forecast_p90"):
            m = g[g["mode"] == mode].iloc[0]
            rows.append({"fleet": fleet, "mode": mode,
                         "share_of_oracle_gain": m["diff"] / orc["diff"] if valid else np.nan,
                         "oracle_diff_vs_hist": orc["diff"],
                         "oracle_ci": (orc["ci_low"], orc["ci_high"]),
                         "defined": bool(valid)})
    return pd.DataFrame(rows)


def figure(runs: pd.DataFrame, cmp: pd.DataFrame, fleet: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    style = {  # forecast modes get categorical slots 1-3; references are gray
        "no_repositioning": ("#9a9a9a", "s", "no repositioning"),
        "historical_average": ("#257de0", "o", "historical average (default)"),
        "forecast_p50": ("#f47230", "D", "LightGBM p50"),
        "forecast_p90": ("#00b894", "^", "LightGBM p90"),
        "oracle": ("#4d4d4d", "*", "oracle (ceiling)"),
    }
    g = runs[runs["fleet"] == fleet]
    c = cmp[(cmp["fleet"] == fleet) & (cmp["scope"] == "pooled")
            & (cmp["baseline"] == "historical_average")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax in (ax1, ax2):
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=9)

    # Left: absolute level, mean of 25 runs, bars = 95% CI of that mean.
    for mode in MODES:
        x = g.loc[g["mode"] == mode, "empty_mi_per_trip"].to_numpy()
        y = g.loc[g["mode"] == mode, "wait_all_mean_min"].to_numpy()
        tx, ty = (stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) for v in (x, y))
        col, mk, lab = style[mode]
        ax1.errorbar(x.mean(), y.mean(), xerr=tx, yerr=ty, fmt=mk, color=col, ms=9,
                     mec="white", mew=1.5, elinewidth=1.5, capsize=0, label=lab, zorder=3)
    ax1.set_xlabel("empty miles per trip", color=INK)
    ax1.set_ylabel("mean rider wait (min)", color=INK)
    ax1.set_title(f"All modes, fleet {fleet}: 5 days x 5 seeds\n"
                  "bars: 95% CI of the mean across runs (includes day-to-day variation)",
                  fontsize=10, color=INK, loc="left")
    ax1.legend(fontsize=8.5, frameon=False, labelcolor=INK)

    # Right: paired difference from the default, where the comparison lives.
    for mode in ("forecast_p50", "forecast_p90", "oracle"):
        cx = c[(c["mode"] == mode) & (c["metric"] == "empty_mi_per_trip")].iloc[0]
        cy = c[(c["mode"] == mode) & (c["metric"] == "wait_all_mean_min")].iloc[0]
        col, mk, lab = style[mode]
        ax2.errorbar(cx["diff"], cy["diff"],
                     xerr=[[cx["diff"] - cx["ci_low"]], [cx["ci_high"] - cx["diff"]]],
                     yerr=[[cy["diff"] - cy["ci_low"]], [cy["ci_high"] - cy["diff"]]],
                     fmt=mk, color=col, ms=9, mec="white", mew=1.5, elinewidth=1.5,
                     capsize=0, zorder=3)
        ax2.annotate(lab, (cx["diff"], cy["diff"]), xytext=(8, 6),
                     textcoords="offset points", fontsize=8.5, color=INK)
    ax2.axhline(0, color=INK2, lw=0.8); ax2.axvline(0, color=INK2, lw=0.8)
    ax2.annotate("historical average", (0, 0), xytext=(6, -12), textcoords="offset points",
                 fontsize=8.5, color=INK2)
    ax2.set_xlabel("change in empty miles per trip vs historical average", color=INK)
    ax2.set_ylabel("change in mean rider wait (min)", color=INK)
    ax2.set_title("Paired difference from the default (n=25 day x seed pairs)\n"
                  "bars: paired 95% CI. Lower-left is better.",
                  fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleets", nargs="*", type=int, default=[5000, 4000])
    args = ap.parse_args()
    t0 = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    df = load_slice()
    rows = []
    timing = {}
    for day in SIM_DAYS:
        t_load = time.perf_counter()
        sc = Scenario.load(day=day)
        assert sc.day == day and sc.label == "full-day"
        hist = F.historical_mean(df[df["split"] == "train"], sc.world.zone_ids)
        sources = demand_sources(sc, hist)
        load_s = time.perf_counter() - t_load
        for fleet in args.fleets:
            for mode in MODES:
                for seed in DEFAULT_SEEDS:
                    r = run(sc, make_policy(mode, sources), fleet, seed=seed)
                    rows.append(r | {"day": str(day), "mode": mode})
            done = [r for r in rows if r["day"] == str(day) and r["fleet"] == fleet]
            print(f"  {day} fleet {fleet}: " + "  ".join(
                f"{m} {np.mean([r['wait_all_mean_min'] for r in done if r['mode'] == m]):.2f}"
                for m in MODES), flush=True)
        timing[str(day)] = {"requests": len(sc.requests), "scenario_load_s": round(load_s, 1)}

    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / "repositioning_runs.csv", index=False)
    cmp = compare(runs)
    cmp.to_csv(RESULTS / "repositioning_results.csv", index=False)
    share = oracle_share(cmp)
    share.to_csv(RESULTS / "oracle_share.csv", index=False)

    figure(runs, cmp, args.fleets[0], config.FIGURES / "forecast_repositioning.png")

    one_day = runs.groupby(["fleet", "mode"])["runtime_s"].mean().round(2)
    runtime = {
        "total_seconds": round(time.perf_counter() - t0, 1),
        "runs": len(runs),
        "one_simulated_day_s_mean_by_fleet_mode": {f"{k[0]}/{k[1]}": v for k, v in one_day.items()},
        "per_day": timing,
    }
    (RESULTS / "runtime.json").write_text(json.dumps(runtime, indent=2))

    c = cmp[(cmp["scope"] == "pooled") & (cmp["metric"].isin(
        ["wait_all_mean_min", "empty_mi_per_trip", "unserved_pct"]))]
    pd.set_option("display.width", 200)
    print(c[["fleet", "baseline", "mode", "metric", "a_mean", "b_mean", "diff",
             "ci_low", "ci_high", "pct"]].round(4).to_string(index=False))
    print(share.to_string(index=False))
    print(f"\n{len(runs)} runs in {runtime['total_seconds']}s")


if __name__ == "__main__":
    main()
