"""ImpactLab: assumption-based what-if estimates. NOT a prediction of a real intervention.

Method: ridge regression of hourly PM2.5 on tracer pollutants and weather learned from the station's own history.
A scenario scales the chosen tracers down by x% and re-predicts PM2.5 on the chosen hours. The result is the change in
PM2.5 that the observed STATISTICAL ASSOCIATION implies. Tracers are proxies (NO/NO2/CO for traffic-related
combustion, SO2 for industrial combustion), and reducing a tracer is not the same as reducing the real source.
Uncertainty: 200 bootstrap refits resampling whole days. Reported with the model's explanatory power (R2); when it is
low the tool says so instead of showing a confident number.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

TRACERS = {"traffic": ["no", "no2", "co"], "industrial": ["so2", "benzene", "toluene", "xylene"]}
CONTROLS = ["temp", "rh", "ws"]


@dataclass
class Scenario:
    reductions: Dict[str, float]     # {"traffic": 0.2, "industrial": 0.1}
    hours: int
    mean_pm25_before: float
    mean_change: float
    low: float
    high: float
    r2: float
    n_train: int
    caveats: List[str]


def _design(hr: pd.DataFrame, feats: List[str]):
    X = hr[feats].copy()
    X["hour_sin"], X["hour_cos"] = np.sin(2 * np.pi * hr.index.hour / 24), np.cos(2 * np.pi * hr.index.hour / 24)
    return X


def estimate(hr: pd.DataFrame, window: pd.DatetimeIndex, reductions: Dict[str, float], n_boot: int = 200, seed: int = 0) -> Scenario:
    tracers = [c for k in reductions for c in TRACERS[k] if c in hr and hr[c].notna().mean() > 0.5]
    feats = list(dict.fromkeys(tracers + [c for c in CONTROLS if c in hr and hr[c].notna().mean() > 0.5]))
    cols = ["pm25"] + feats
    d = hr[cols].dropna()
    caveats = ["Association from this station's history, not a causal effect of a real intervention.",
               "A tracer is a proxy: cutting NO2 or SO2 readings is not the same as cutting the real emitting source.",
               "Weather is held at its observed values for the window."]
    if len(tracers) == 0 or len(d) < 500:
        return Scenario(reductions, 0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), len(d),
                        caveats + ["Not enough overlapping data to estimate."])
    w = window.intersection(d.index)
    if len(w) == 0:
        return Scenario(reductions, 0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), len(d),
                        caveats + ["No hour in the selected period has all the measurements this estimate needs; pick a longer period."])
    X, y = _design(d, feats), d["pm25"]
    mu, sd = X.mean(), X.std().replace(0, 1)
    def fit(Xt, yt):
        return Ridge(alpha=5.0).fit((Xt - mu) / sd, yt)
    m = fit(X, y)
    r2 = float(m.score((X - mu) / sd, y))
    Xw = _design(d.loc[w], feats)
    cf = Xw.copy()
    for k, frac in reductions.items():
        for c in TRACERS[k]:
            if c in cf:
                cf[c] = cf[c] * (1 - frac)
    def delta(model):
        return float(np.mean(model.predict((cf - mu) / sd) - model.predict((Xw - mu) / sd)))
    rng = np.random.default_rng(seed)
    days = pd.Series(d.index.normalize())
    uniq = days.unique()
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(days.values == p)[0] for p in pick])
        boots.append(delta(fit(X.iloc[idx], y.iloc[idx])))
    lo, hi = np.percentile(boots, [5, 95])
    if r2 < 0.3:
        caveats.append(f"The model explains only {r2:.0%} of PM2.5 variation here, so treat the estimate as weak.")
    return Scenario(reductions, len(w), float(d.loc[w, "pm25"].mean()), delta(m), float(lo), float(hi), r2, len(d), caveats)
