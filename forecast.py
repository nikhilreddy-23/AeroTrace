"""SkyCast: 6-hour-ahead PM2.5 forecast, leakage-safe.

Hourly series = the LAST valid 15-minute reading of each hour (as-of hh:45), so every value is known at the forecast
origin. (Bollaram PM updates only at the :45 slot.) A forecast made at origin hour t uses only data observed at or before
t; the target is PM2.5 at t+H. Weather inputs are observations up to t, never future weather.
Split is chronological. Rows are evaluated only where the target, the persistence baseline and the previous-day baseline
all exist, so every method is scored on identical rows.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

H = 6
BASE_VARS = ["pm10", "no2", "co", "so2", "o3", "temp", "rh", "ws", "sr"]


def hourly(clean: pd.DataFrame) -> pd.DataFrame:
    return clean.resample("1h").last()


def make_xy(hr: pd.DataFrame, horizon: int = H):
    f = pd.DataFrame(index=hr.index)
    pm = hr["pm25"]
    for lag in (0, 1, 2, 3, 6, 12, 24):
        f[f"pm25_lag{lag}"] = pm.shift(lag)
    f["pm25_mean6"] = pm.rolling(6, min_periods=4).mean()
    f["pm25_mean24"] = pm.rolling(24, min_periods=16).mean()
    for c in BASE_VARS:
        if c in hr and hr[c].notna().any():
            f[c] = hr[c]
    if "wd" in hr:
        f["wd_sin"], f["wd_cos"] = np.sin(np.radians(hr["wd"])), np.cos(np.radians(hr["wd"]))
    tgt_time = hr.index + pd.Timedelta(hours=horizon)           # calendar features of the TARGET hour are known in advance
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * tgt_time.hour / 24), np.cos(2 * np.pi * tgt_time.hour / 24)
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * tgt_time.month / 12), np.cos(2 * np.pi * tgt_time.month / 12)
    f["weekday"] = tgt_time.dayofweek
    y = pm.shift(-horizon)
    base_persist = pm
    base_yday = pm.shift(24 - horizon)                           # value at (t+H)-24h, observed by t
    return f, y, base_persist, base_yday


def metrics(y, p):
    e = (np.asarray(p) - np.asarray(y))
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2)))}
