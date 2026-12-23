"""Point model, interval model and per-tier (Mondrian) conformal calibration.

Same recipe as taxi-demand-forecasting: one global LightGBM over all zones with
zone as a categorical, a Poisson objective for the point forecast, quantile
LightGBM at 0.1 / 0.9 for a raw 80% band, then normalised conformalized
quantile regression (CQR) to correct the band's width.

The change is *where* the conformal correction is estimated. One global
correction lets busy zones under-cover while quiet zones over-cover and the
average still looks right (the reference repo measured 77.5% vs 86.6%).
Mondrian CQR estimates a separate correction per volume tier, so coverage is
targeted within each tier, not just on average.

`p50` in the exported forecasts is the Poisson model's prediction, i.e. an
expected count (a mean), not a median. The name follows the brief; the README
says what it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np

from forecasting.features import CATEGORICAL

BASE_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=50,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
    seed=7,
    deterministic=True,
    force_row_wise=True,
    num_threads=0,
)
MAX_ROUNDS = 3000
EARLY_STOP = 100
ALPHA = 0.2  # 80% interval
TIERS = ("quiet", "medium", "busy")


def _ds(X, y, ref=None):
    return lgb.Dataset(X, y, categorical_feature=CATEGORICAL, reference=ref,
                       free_raw_data=False)


@dataclass
class PointModel:
    num_boost_round: int | None = None  # None: choose by early stopping
    booster: lgb.Booster | None = None

    def fit(self, X, y, X_val=None, y_val=None):
        params = dict(BASE_PARAMS, objective="poisson", metric="l1")
        train = _ds(X, y)
        if self.num_boost_round is None:
            val = _ds(X_val, y_val, ref=train)
            self.booster = lgb.train(
                params, train, MAX_ROUNDS, valid_sets=[val],
                callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            self.num_boost_round = self.booster.best_iteration
        else:
            self.booster = lgb.train(params, train, self.num_boost_round)
        return self

    def predict(self, X):
        return self.booster.predict(X, num_iteration=self.num_boost_round)


def zone_tiers(train_volume: np.ndarray) -> np.ndarray:
    """0/1/2 = quiet/medium/busy: zones split into thirds by training volume."""
    order = np.argsort(train_volume, kind="stable")
    tiers = np.empty(len(train_volume), dtype=int)
    for k, chunk in enumerate(np.array_split(order, 3)):
        tiers[chunk] = k
    return tiers


@dataclass
class IntervalModel:
    rounds_lo: int | None = None
    rounds_hi: int | None = None
    lo: lgb.Booster | None = None
    hi: lgb.Booster | None = None
    q_hat: dict = field(default_factory=dict)  # tier -> correction

    def _fit_one(self, alpha, rounds, X, y, X_val, y_val):
        params = dict(BASE_PARAMS, objective="quantile", alpha=alpha, metric="quantile")
        train = _ds(X, y)
        if rounds is None:
            val = _ds(X_val, y_val, ref=train)
            b = lgb.train(params, train, MAX_ROUNDS, valid_sets=[val],
                          callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            return b, b.best_iteration
        return lgb.train(params, train, rounds), rounds

    def fit(self, X, y, X_val=None, y_val=None):
        self.lo, self.rounds_lo = self._fit_one(ALPHA / 2, self.rounds_lo, X, y, X_val, y_val)
        self.hi, self.rounds_hi = self._fit_one(1 - ALPHA / 2, self.rounds_hi, X, y, X_val, y_val)
        return self

    def raw_interval(self, X):
        lo = self.lo.predict(X, num_iteration=self.rounds_lo)
        hi = self.hi.predict(X, num_iteration=self.rounds_hi)
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return np.clip(lo, 0, None), np.clip(hi, 0, None)

    @staticmethod
    def _q(scores):
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)
        return float(np.quantile(scores, level, method="higher"))

    def calibrate(self, X_cal, y_cal, tier_cal, mondrian: bool = True):
        """Normalised CQR; one correction per tier if `mondrian`, else one overall."""
        lo, hi = self.raw_interval(X_cal)
        scale = hi - lo + 1.0
        scores = np.maximum((lo - y_cal) / scale, (y_cal - hi) / scale)
        if mondrian:
            self.q_hat = {int(k): self._q(scores[tier_cal == k]) for k in np.unique(tier_cal)}
        else:
            q = self._q(scores)
            self.q_hat = {k: q for k in range(len(TIERS))}
        return self

    def interval(self, X, tier):
        lo, hi = self.raw_interval(X)
        scale = hi - lo + 1.0
        q = np.array([self.q_hat[int(k)] for k in tier])
        return np.clip(lo - q * scale, 0, None), hi + q * scale


def coverage_by_tier(y, lo, hi, tier) -> dict:
    inside = (y >= lo) & (y <= hi)
    out = {"overall": float(inside.mean())}
    for k, name in enumerate(TIERS):
        m = tier == k
        out[name] = float(inside[m].mean())
    return out


def width_by_tier(lo, hi, tier) -> dict:
    w = hi - lo
    out = {"overall": float(w.mean())}
    for k, name in enumerate(TIERS):
        out[name] = float(w[tier == k].mean())
    return out
