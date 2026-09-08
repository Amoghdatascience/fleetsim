"""Validate the travel-time matrix against the held-out week."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.world.travel_time import LEVEL_NAMES, TravelTimeMatrix
from fleetsim.world.validate import evaluate


def figure(detail: dict, by_level, path) -> None:
    actual = detail["actual"] / 60
    pred = detail["predicted"] / 60
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "Travel-time matrix: fit on 2024-06-03..21, tested on held-out 2024-06-24..28",
        fontsize=13,
    )

    ax = axes[0, 0]
    bins = np.linspace(0, 45, 90)
    ax.hist(actual, bins=bins, alpha=0.55, label="actual", color="#3b6ea5", density=True)
    ax.hist(pred, bins=bins, alpha=0.55, label="matrix", color="#c4622d", density=True)
    ax.set_xlabel("trip duration (min)"); ax.set_ylabel("density")
    ax.set_title("Duration distribution"); ax.legend()

    ax = axes[0, 1]
    lim = 45
    ax.hexbin(actual, pred, gridsize=60, extent=(0, lim, 0, lim),
              bins="log", cmap="Blues")
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect")
    ax.set_xlabel("actual (min)"); ax.set_ylabel("predicted (min)")
    ax.set_title("Predicted vs actual"); ax.legend()

    ax = axes[1, 0]
    err = pred - actual
    data = [err[detail["level"] == l] for l in sorted(set(detail["level"]))]
    labels = [f"{LEVEL_NAMES[int(l)]}\nn={len(d):,}"
              for l, d in zip(sorted(set(detail["level"])), data)]
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_ylabel("prediction error (min)")
    ax.set_title("Error by cell provenance")

    ax = axes[1, 1]
    hours = detail["hour"]
    med = [np.median(np.abs(err[hours == h])) for h in range(24)]
    ax.bar(range(24), med, color="#3b6ea5")
    ax.set_xlabel("hour of day"); ax.set_ylabel("median |error| (min)")
    ax.set_title("Error by hour")

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print(f"\nfigure -> {path}")


if __name__ == "__main__":
    df = load_slice()
    train = df[df["split"] == "train"]
    holdout = df[df["split"] == "holdout"]
    matrix = TravelTimeMatrix.load()

    print(f"holdout: {len(holdout):,} trips "
          f"({holdout['date'].min()} .. {holdout['date'].max()})\n")

    summary, by_level, detail = evaluate(matrix, holdout, train)

    cols = ["n", "median_abs_error_min", "mean_abs_error_min",
            "ks_statistic", "wasserstein_min", "within_5min_pct"]
    print(summary[cols].round(3).to_string())
    print(f"\nby cell provenance:\n{by_level.to_string(index=False)}")
    if detail["n_dropped_unknown_zone"]:
        print(f"\nholdout trips in zones absent from training: "
              f"{detail['n_dropped_unknown_zone']:,}")

    config.FIGURES.mkdir(exist_ok=True)
    figure(detail, by_level, config.FIGURES / "matrix_validation.png")
