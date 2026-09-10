"""Generate the EDA notebook. Run this, then execute it with nbconvert."""

from pathlib import Path

import nbformat as nbf

from fleetsim import config

OUT = config.ROOT / "notebooks" / "eda.ipynb"

MD = lambda t: nbf.v4.new_markdown_cell(t.strip())
CODE = lambda t: nbf.v4.new_code_cell(t.strip())

cells = [
MD("""
# NYC HVFHV demand: what the data can and cannot answer

Exploratory analysis of the June 2024 High Volume For-Hire Vehicle records that
drive the fleet simulator. The organising question is not "what does the data
look like" but **which questions this data is capable of answering**, because
three of the answers here set hard limits on every result the simulator can
produce.

The conclusions that mattered, in order of how much they constrained the project:

1. **Zone quantisation is the binding constraint.** Staying in the same zone
   costs 6.3 minutes; the nearest 10% of inter-zone moves cost 11.1. There is
   nothing in between, so a dispatcher has almost no spatial gradient to
   optimise against. This is why the headline gains are 5-15% and not 50%.
2. **Lyft does not report `on_scene_datetime`.** Requiring it silently discards
   24% of demand and makes the dataset Uber-only.
3. **The holdout week is representative in shape but 6% lighter in volume**,
   which is fine for distributional validation and would bias any absolute
   demand forecast.
"""),

CODE("""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.world.travel_time import (
    LEVEL_GLOBAL, LEVEL_PAIR_HOUR, TravelTimeMatrix,
)

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "figure.figsize": (11, 4),
                     "axes.grid": True, "grid.alpha": 0.3})
BLUE, ORANGE, GREEN, RED = "#3b6ea5", "#c4622d", "#2a9d5c", "#a33"

df = load_slice()
matrix = TravelTimeMatrix.load()
train = df[df["split"] == "train"]
holdout = df[df["split"] == "holdout"]
zone_name = pd.read_csv(config.ZONE_LOOKUP_CSV).set_index("LocationID")["Zone"]

f"{len(df):,} rows, {df['date'].nunique()} weekdays, {df.memory_usage(deep=True).sum()/1e6:.0f} MB resident"
"""),

MD("""
## 1. Scale, and what gets thrown away

The raw month is 20.1M trips. Every filter below is a decision that shapes what
the simulator can conclude, so each is reported with what it cost.
"""),

CODE("""
import json

manifest = json.loads(config.SLICE_MANIFEST.read_text())
funnel = pd.DataFrame(manifest["stages"])[["stage", "rows_after", "dropped", "pct_dropped"]]
funnel.columns = ["filter", "rows remaining", "dropped", "% dropped"]
funnel.style.format({"rows remaining": "{:,.0f}", "dropped": "{:,.0f}",
                     "% dropped": "{:.2f}%"}).hide(axis="index")
"""),

CODE("""
fig, ax = plt.subplots(figsize=(11, 4))
rows = funnel["rows remaining"].to_numpy()
labels = funnel["filter"].tolist()
ax.barh(range(len(rows)), rows, color=BLUE)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("rows remaining")
ax.set_title(f"20,123,226 raw June 2024 trips -> {len(df):,} in the working slice")
for i, v in enumerate(rows):
    ax.text(v, i, f" {v:,}", va="center", fontsize=7)
plt.tight_layout(); plt.show()
"""),

MD("""
**The single largest cut is geographic**, not qualitative: 74% of the month is
trips with an endpoint outside Manhattan. Of what remains, weekday-only removes
a third and one holiday removes another 4.6%.

Data-quality filters cost almost nothing — 0.7% for out-of-order timestamps and
0.05% for implausible durations or distances. That is worth stating plainly:
this dataset is clean, and any large drop is a scoping decision rather than a
cleaning one.
"""),

MD("""
## 2. The reporting gap that nearly made this an Uber-only study

`on_scene_datetime` is the only source of observed rider wait — the metric the
entire dispatch comparison optimises. It is also not reported by everyone.
"""),

CODE("""
ops = (df.groupby("hvfhs_license_num")
         .agg(trips=("hvfhs_license_num", "size"),
              reports_on_scene=("has_observed_wait", "mean"))
         .rename(index=config.OPERATOR_NAMES))
ops["share of demand"] = ops["trips"] / len(df)
ops.style.format({"trips": "{:,.0f}", "reports_on_scene": "{:.1%}",
                  "share of demand": "{:.1%}"})
"""),

MD("""
Uber reports it on **100%** of Manhattan trips; Lyft on **0%**.

Dropping null `on_scene` as a data-quality filter — the obvious thing to do —
therefore removes 23.5% of demand and converts "Manhattan rideshare" into
"Manhattan Uber" without saying so. The pipeline instead keeps every operator
for demand and trip duration, and tags rows for whether they can supply
ground-truth wait. Fleet sizing sees the whole market; wait validation sees the
76.5% that can support it.
"""),

MD("""
## 3. Demand structure

Two things the simulator needs from this: when demand arrives, and how
unevenly it is distributed in space. The second turns out to matter more.
"""),

CODE("""
hourly = df.groupby(df["request_datetime"].dt.hour).size() / df["date"].nunique()
by_dow = df.groupby("dow").size() / df.groupby("dow")["date"].nunique()

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6))
a.bar(hourly.index, hourly.values, color=BLUE)
a.set_xlabel("hour"); a.set_ylabel("requests per weekday")
a.set_title("Two peaks, and a midday that never really dips")
b.bar(["Mon", "Tue", "Wed", "Thu", "Fri"], by_dow.values, color=BLUE)
b.set_ylabel("requests per day"); b.set_title("Demand by weekday")
plt.tight_layout(); plt.show()

f"peak hour {hourly.idxmax():02d}:00 at {hourly.max():,.0f}/day; trough {hourly.idxmin():02d}:00 at {hourly.min():,.0f} — a {hourly.max()/hourly.min():.0f}x swing"
"""),

CODE("""
pickups = df["PULocationID"].value_counts()
share = (pickups / pickups.sum()).sort_values(ascending=False)
lorenz = np.concatenate([[0], np.cumsum(np.sort(share.values))])
gini = 1 - 2 * np.trapezoid(lorenz, dx=1 / (len(lorenz) - 1))

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
top = share.head(12)
a.barh([zone_name.get(z, z) for z in top.index][::-1], 100 * top.values[::-1], color=BLUE)
a.set_xlabel("% of all pickups"); a.set_title("Busiest 12 of 67 zones")
a.tick_params(labelsize=8)
x = np.linspace(0, 1, len(lorenz))
b.plot(x, lorenz, color=BLUE, lw=2, label="observed")
b.plot([0, 1], [0, 1], "k--", lw=1, label="perfectly even")
b.fill_between(x, lorenz, x, alpha=0.15, color=BLUE)
b.set_xlabel("cumulative share of zones"); b.set_ylabel("cumulative share of pickups")
b.set_title(f"Demand concentration (Gini {gini:.3f})"); b.legend(fontsize=8)
plt.tight_layout(); plt.show()

pd.Series({f"top {k} zones": f"{100*share.cumsum().iloc[k-1]:.1f}% of pickups"
           for k in (5, 10, 20, 34)}).to_frame("share")
"""),

MD("""
Demand is concentrated but not pathologically so — Gini **0.332**, with the
busiest 20 of 67 zones taking half of all pickups. Half the zones carry the
other half.

This is the level of concentration that makes batched assignment worth doing at
all: enough vehicles and requests co-located for a matching to have choices.
It is also why a repositioning policy has so little to correct — supply seeded
in proportion to demand is already close to right.
"""),

MD("""
## 4. Trip durations are heavy-tailed, and the simulator flattens them

The world model predicts a **median** duration per (origin, destination, hour)
cell. Whether that is adequate depends on how much of the variation is
between cells rather than within them.
"""),

CODE("""
dur = df["trip_time"] / 60
logdur = np.log(df["trip_time"])

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8))
a.hist(dur, bins=np.linspace(0, 60, 121), color=BLUE, density=True)
a.axvline(dur.median(), color=RED, lw=1.5, label=f"median {dur.median():.1f} min")
a.axvline(dur.quantile(0.99), color=ORANGE, lw=1.5, ls="--",
          label=f"p99 {dur.quantile(0.99):.1f} min")
a.set_xlabel("trip duration (min)"); a.set_ylabel("density")
a.set_title("Trip duration"); a.legend(fontsize=8)

stats.probplot(logdur.sample(20000, random_state=0), dist="norm", plot=b)
b.set_title(f"log-duration vs normal (skew {stats.skew(logdur):.3f})")
b.get_lines()[0].set_markersize(2); b.get_lines()[0].set_color(BLUE)
b.get_lines()[1].set_color(RED)
plt.tight_layout(); plt.show()

# How much of the variance is between cells rather than within them? That ratio
# is exactly what a per-cell median can and cannot reproduce.
g = train.groupby(["PULocationID", "DOLocationID", "hour"])["trip_time"]
between = g.transform("median")
total_var = train["trip_time"].var()
explained = 1 - (train["trip_time"] - between).var() / total_var
pd.Series({
    "mean": f"{dur.mean():.1f} min", "p50": f"{dur.median():.1f} min",
    "p90": f"{dur.quantile(.9):.1f} min", "p99": f"{dur.quantile(.99):.1f} min",
    "skew": f"{stats.skew(dur):.2f}", "excess kurtosis": f"{stats.kurtosis(dur):.2f}",
    "variance explained by (o,d,hour) median": f"{100*explained:.1f}%",
}).to_frame("trip duration")
"""),

MD("""
Durations are strongly right-skewed (skew 1.59, excess kurtosis 6.3) and close
to lognormal — the log-duration Q-Q plot is nearly straight, with only the tails
departing.

The number that matters is the last one: **a per-cell median explains 66% of the
variance in trip duration.** Two thirds is a lot for a lookup table with no
notion of roads or traffic — but the remaining third is within-cell, and no
amount of care in fitting the table can recover it. Two trips between the same
pair of zones in the same hour genuinely differ.

The simulator therefore cannot reproduce that third: predicted durations carry
71% of the true spread, with p99 at 36 min against an actual 49. Simulated trips
are more uniform than real ones, vehicles free up more predictably, and the tail
of rider wait is understated — which matters because the tail is exactly what
batching degrades. That is the limitation recorded in the README, and this is
where its size comes from.
"""),

MD("""
## 5. Observed wait: a plausibility band, not a target

This is the KPI the dispatch policy optimises, and the only one with real
ground truth. It is tempting to validate the simulator by matching it. That
would be a mistake, and the reason is visible in the data.
"""),

CODE("""
wait = df.loc[df["has_observed_wait"], "wait_seconds"] / 60
by_hour = (df[df["has_observed_wait"]]
           .groupby(df["request_datetime"].dt.hour)["wait_seconds"]
           .quantile([0.5, 0.9]).unstack() / 60)

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8))
a.hist(wait, bins=np.linspace(0, 20, 81), color=GREEN, density=True)
for q, c in ((0.5, RED), (0.9, ORANGE)):
    a.axvline(wait.quantile(q), color=c, lw=1.5,
              label=f"p{int(q*100)} {wait.quantile(q):.1f} min")
a.set_xlabel("observed rider wait (min)"); a.set_ylabel("density")
a.set_title("Wait achieved by a production dispatcher"); a.legend(fontsize=8)
b.plot(by_hour.index, by_hour[0.5], "-o", ms=4, color=GREEN, label="p50")
b.plot(by_hour.index, by_hour[0.9], "-s", ms=4, color=ORANGE, label="p90")
b.set_xlabel("hour"); b.set_ylabel("wait (min)")
b.set_title("Wait barely moves across the day"); b.legend(fontsize=8)
plt.tight_layout(); plt.show()

pd.Series({"n": f"{len(wait):,}", "mean": f"{wait.mean():.2f} min",
           "p50": f"{wait.quantile(.5):.2f} min", "p90": f"{wait.quantile(.9):.2f} min",
           "p99": f"{wait.quantile(.99):.2f} min"}).to_frame("observed wait")
"""),

MD("""
Median wait is **2.9 minutes** and barely varies between 04:00 and 20:00 despite
a 12x swing in demand. That flatness is the signature of an operator actively
managing supply to hold a service level, not of a system responding passively
to load.

So these numbers are **not** something a simulator should reproduce. They were
produced by a sophisticated dispatcher with a fleet it controls. A greedy policy
that matched 2.9 minutes would mean the simulator was wrong, not good — and in
fact greedy converges to 7.2 minutes even with an oversized fleet. Observed
wait is a band the policies should approach from above, and the gap is the
headroom worth optimising.
"""),

MD("""
## 6. Is the holdout week actually representative?

Weeks 1-3 fit the world model and week 4 tests it. That split is load-bearing:
if the holdout differs systematically, every validation number inherits the
difference. Worth checking rather than assuming.

Reported as **KS statistics and Wasserstein distances, never p-values.** At
n = 834,563 any trivial difference gives p ~ 0, so a significance test rejects
everything and says nothing. The statistic is a magnitude; Wasserstein has units.
"""),

CODE("""
def compare(name, a, b, unit=""):
    return {
        "quantity": name,
        "KS statistic": stats.ks_2samp(a, b).statistic,
        f"Wasserstein{unit}": stats.wasserstein_distance(a, b),
        "median train": a.median(), "median holdout": b.median(),
    }

rows = [
    compare("trip duration (min)", train["trip_time"] / 60, holdout["trip_time"] / 60),
    compare("trip distance (mi)", train["trip_miles"], holdout["trip_miles"]),
    compare("observed wait (min)",
            train.loc[train["has_observed_wait"], "wait_seconds"] / 60,
            holdout.loc[holdout["has_observed_wait"], "wait_seconds"] / 60),
]
pa = train["PULocationID"].value_counts(normalize=True)
pb = holdout["PULocationID"].value_counts(normalize=True)
a_, b_ = pa.align(pb, fill_value=0)
tvd = 0.5 * np.abs(a_ - b_).sum()

daily = df.groupby("date").size()
tr_days = daily[daily.index.isin(train["date"].unique())]
ho_days = daily[daily.index.isin(holdout["date"].unique())]

display(pd.DataFrame(rows).round(4).style.hide(axis="index"))
pd.Series({
    "pickup-zone total variation distance": f"{tvd:.4f}",
    "train volume": f"{tr_days.mean():,.0f}/day",
    "holdout volume": f"{ho_days.mean():,.0f}/day",
    "holdout vs train": f"{100*(ho_days.mean()/tr_days.mean()-1):+.1f}%",
}).to_frame("")
"""),

CODE("""
fig, ax = plt.subplots(figsize=(11, 3.4))
colours = [ORANGE if d in set(holdout["date"].unique()) else BLUE for d in daily.index]
ax.bar(range(len(daily)), daily.values, color=colours)
ax.axhline(tr_days.mean(), color=BLUE, ls="--", lw=1, label=f"train mean {tr_days.mean():,.0f}")
ax.axhline(ho_days.mean(), color=ORANGE, ls="--", lw=1, label=f"holdout mean {ho_days.mean():,.0f}")
ax.set_xticks(range(len(daily)))
ax.set_xticklabels([str(d)[5:] for d in daily.index], rotation=60, fontsize=7)
ax.set_ylabel("trips"); ax.set_title("Daily volume (orange = held out)")
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),

MD("""
The holdout is representative in **shape** and lighter in **level**.

Trip distance is essentially identical (KS 0.003). Duration and wait differ
slightly (KS 0.025 and 0.071), and the pickup-zone distribution is very close
(total variation 0.021). But the holdout runs **6% below** the training weeks in
daily volume.

That combination is exactly right for what the split is used for. Validating a
travel-time model is a distributional question, and the distributions match. It
would be the wrong split for fitting an absolute demand forecast — and indeed the
historical-mean forecast over-predicts a single holdout day by 18%, which is why
the repositioning policy allocates vehicles by proportional share, where a pure
level error cancels exactly.
"""),

MD("""
## 7. Cell coverage is not traffic coverage

The world model is a 67 x 67 x 24 table. Whether it is well supported depends
entirely on which question you ask.
"""),

CODE("""
cells = train.groupby(["PULocationID", "DOLocationID", "hour"]).size()
possible = matrix.n_zones ** 2 * 24
lv = matrix.level
oi = np.array([matrix.idx(z) for z in holdout["PULocationID"]])
di = np.array([matrix.idx(z) for z in holdout["DOLocationID"]])
hi = holdout["hour"].to_numpy()
traffic_lv = matrix.level[oi, di, hi]

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8))
a.hist(np.clip(cells.values, 0, 200), bins=60, color=BLUE)
a.axvline(config.MIN_CELL_OBSERVATIONS, color=RED, lw=1.5,
          label=f"trust threshold ({config.MIN_CELL_OBSERVATIONS} obs)")
a.set_yscale("log"); a.set_xlabel("observations in an (origin, destination, hour) cell")
a.set_ylabel("cells (log)"); a.set_title("Most cells are thin"); a.legend(fontsize=8)

names = ["own median", "pair, hour-scaled", "global fallback"]
by_cell = [100 * (lv == k).mean() for k in (LEVEL_PAIR_HOUR, 1, LEVEL_GLOBAL)]
by_traffic = [100 * (traffic_lv == k).mean() for k in (LEVEL_PAIR_HOUR, 1, LEVEL_GLOBAL)]
x = np.arange(3)
b.bar(x - 0.2, by_cell, 0.4, color=BLUE, label="share of cells")
b.bar(x + 0.2, by_traffic, 0.4, color=GREEN, label="share of actual trips")
b.set_xticks(x); b.set_xticklabels(names, fontsize=8)
b.set_ylabel("%"); b.set_title("Where the matrix is weak, nobody travels")
b.legend(fontsize=8)
plt.tight_layout(); plt.show()

pd.Series({
    "cells observed at all": f"{len(cells):,} of {possible:,} ({100*len(cells)/possible:.1f}%)",
    "cells with >= 5 observations": f"{int((cells>=5).sum()):,}",
    "median observations per observed cell": f"{cells.median():.0f}",
    "cells on global fallback": f"{100*(lv==LEVEL_GLOBAL).mean():.1f}%",
    "holdout trips on global fallback": f"{100*(traffic_lv==LEVEL_GLOBAL).mean():.2f}%",
}).to_frame("")
"""),

MD("""
**8.3% of cells fall back to a global estimate, but those cells carry 0.03% of
actual trips** — a factor of 280 between the two ways of counting.

The thin cells are the zone pairs nobody travels between. Reporting matrix
quality by cell coverage would understate it by more than two orders of
magnitude; reporting it traffic-weighted is the honest version, and it is why
the holdout validation lands at a 2.7-minute median error despite most of the
table being poorly supported.
"""),

MD("""
## 8. The ceiling: zone quantisation

This is the finding that bounds every result in the project, and it follows
directly from the TLC dropping latitude and longitude in 2017.
"""),

CODE("""
Z = matrix.n_zones
hour = 18
diag = matrix.seconds[np.arange(Z), np.arange(Z), hour] / 60
off = matrix.seconds[:, :, hour][~np.eye(Z, dtype=bool)] / 60
same_zone = df["PULocationID"] == df["DOLocationID"]

fig, ax = plt.subplots(figsize=(11, 3.8))
ax.hist(off, bins=np.linspace(0, 45, 91), color=BLUE, density=True,
        alpha=0.65, label="inter-zone travel time")
ax.axvline(np.median(diag), color=RED, lw=2,
           label=f"same zone: {np.median(diag):.1f} min")
ax.axvline(np.quantile(off, 0.1), color=ORANGE, lw=2, ls="--",
           label=f"nearest 10% of moves: {np.quantile(off, 0.1):.1f} min")
ax.set_xlabel("minutes at 18:00"); ax.set_ylabel("density")
ax.set_title("There is nothing between 'already here' and 'eleven minutes away'")
ax.legend(fontsize=9)
plt.tight_layout(); plt.show()

pd.Series({
    "trips starting and ending in one zone": f"{100*same_zone.mean():.1f}%",
    "their median duration": f"{df.loc[same_zone,'trip_time'].median()/60:.1f} min",
    "their median distance": f"{df.loc[same_zone,'trip_miles'].median():.2f} mi",
    "same-zone travel time in the model": f"{np.median(diag):.1f} min",
    "cheapest 10% of inter-zone moves": f"{np.quantile(off,0.1):.1f} min",
    "median inter-zone move": f"{np.median(off):.1f} min",
}).to_frame("")
"""),

MD("""
The spike near 15.5 minutes is not a feature of the city. It is the 8.3% of
cells on the global fallback, which all take the same value — the global median
duration scaled by the hour. It sits in the middle of the real distribution,
which is why it looks plausible and why it took a traffic-weighted check to
establish that those cells carry 0.03% of trips rather than 8.3% of them.

A vehicle already in the requesting zone is modelled at **6.3 minutes** away.
The cheapest tenth of moves from anywhere else is **11.1 minutes**, and the
median is **21.2**.

There is no gradient in between. Spatial optimisation is a search for cheaper
pickups, and at this resolution the search space is nearly discrete: either the
vehicle is in the right zone or it is roughly twice as far away. Once the
dispatcher has placed a car in the correct zone — and in the simulator it manages
that for 52% of pickups — there is nothing further to win.

Everything downstream follows from this one fact:

- batched assignment improves deadhead by 5-15%, not 50%;
- repositioning has almost nothing to correct, and pays about 11% more empty
  miles per 1% of wait it removes;
- a forecast with perfect knowledge of future demand performs no better than a
  historical mean, because prediction was never the bottleneck;
- and two provably optimal solvers disagree on 20% of individual dispatches,
  because at this resolution costs tie constantly.

None of that is a defect in the optimisation. It is the resolution limit of
zone-level data, quantified — and stating it in minutes is more useful than
noting, as the project spec originally did, that there is no spatial index to
build.
"""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"{OUT} ({len(cells)} cells)")
