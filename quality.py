"""AirWatch quality gate. Flags questionable readings, keeps raw values, explains every flag.

Nothing is overwritten: `gate()` returns (flags, clean). `flags` holds a reason code per reading ('' = passed).
`clean` equals raw except where a HARD flag applies (then NaN) so suspicious readings cannot silently reach the model.
These are 'suspect' labels, not proof of instrument failure.

Codes: missing | range | stuck | spike | consistency
"""
from __future__ import annotations
import numpy as np
import pandas as pd

RANGES = {"pm25": (0, 1000), "pm10": (0, 1500), "no": (0, 1000), "no2": (0, 1000), "nox": (0, 1000), "nh3": (0, 1000),
          "so2": (0, 2000), "co": (0, 50), "o3": (0, 600), "benzene": (0, 500), "toluene": (0, 1000), "xylene": (0, 1000),
          "temp": (-5, 55), "rh": (0, 100), "ws": (0, 15), "wd": (0, 360), "bp": (650, 780), "sr": (0, 1400)}
# hours of an IDENTICAL value that make a reading suspect. Generous for coarse sensors (co, wd).
STUCK_HOURS = {"pm25": 6, "pm10": 6, "no": 6, "no2": 6, "nox": 6, "nh3": 6, "so2": 6, "o3": 6, "co": 12,
               "benzene": 12, "toluene": 12, "xylene": 12, "temp": 6, "rh": 6, "ws": 12, "wd": 12, "bp": 24}
# a HIGH reading held identical this long is suspect even when a data gap breaks the run into short pieces:
# {var: (level, hours)}. Parameters were chosen by inspecting station data quality, NOT by forecast scores.
HIGH_PLATEAU = {"pm25": (150, 2), "pm10": (300, 2)}
SPIKE_FLOOR = {"pm25": 60, "pm10": 100, "no": 60, "no2": 60, "nox": 60, "nh3": 60, "so2": 40, "co": 1.5, "o3": 60}
HARD = {"range", "stuck", "spike", "consistency"}


def _stuck(s: pd.Series, hours: float, step_minutes: float = 15, causal: bool = False) -> pd.Series:
    """True for readings inside a run of identical consecutive values lasting longer than `hours`.
    Judged by run DURATION (timestamps), so hourly-held instruments are not mistaken for stuck ones."""
    valid = s.notna()
    new_run = (s != s.shift()) | (valid != valid.shift())
    rid = new_run.cumsum()
    t = pd.Series(s.index, index=s.index)
    start = t.groupby(rid).transform("min")
    end = t if causal else t.groupby(rid).transform("max")      # causal: only the run length SO FAR is known at time t
    dur = (end - start).dt.total_seconds() / 3600 + step_minutes / 60
    return valid & (dur > hours)


def _spike(s: pd.Series, floor: float, causal: bool = False) -> pd.Series:
    """Excursions far above the local median. Retrospective mode: centered 6 h window, only isolated (<=2 h) excursions.
    Causal mode: trailing 6 h window only (no future data), flags immediately; a sustained rise is accepted once the
    trailing median catches up."""
    ctr = not causal
    med = s.rolling(25, center=ctr, min_periods=8).median()
    mad = (s - med).abs().rolling(25, center=ctr, min_periods=8).median()
    excess = s - med
    cand = excess > np.maximum(8 * 1.4826 * mad, floor)
    if causal:
        return cand
    # isolated = the candidate run is at most 2 h long
    rid = (cand != cand.shift()).cumsum()
    runlen = cand.groupby(rid).transform("size")
    return cand & (runlen <= 8)


def solar_elevation(idx: pd.DatetimeIndex, lat: float = 17.5, lon: float = 78.4, tz_hours: float = 5.5) -> np.ndarray:
    utc = idx - pd.Timedelta(hours=tz_hours)
    doy = utc.dayofyear.values
    hr = utc.hour.values + utc.minute.values / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians(((hr * 60 + eqt + 4 * lon) % 1440) / 4 - 180)
    la = np.radians(lat)
    return np.degrees(np.arcsin(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha)))


def gate(df: pd.DataFrame, causal: bool = False):
    """causal=False: retrospective cleaning (uses future context). causal=True: flag at time t from data <= t only,
    as required for forecast inputs and live monitoring."""
    cols = [c for c in RANGES if c in df.columns and df[c].notna().any()]
    flags = pd.DataFrame("", index=df.index, columns=cols)
    for c in cols:
        s = df[c]
        lo, hi = RANGES[c]
        f = pd.Series("", index=df.index)
        f[s.isna()] = "missing"
        f[(s < lo) | (s > hi)] = "range"
        if c in STUCK_HOURS:
            f[_stuck(s, STUCK_HOURS[c], causal=causal) & (f == "")] = "stuck"
        if c in HIGH_PLATEAU:
            lvl, hrs = HIGH_PLATEAU[c]
            f[_stuck(s, hrs, causal=causal) & (s > lvl) & (f == "")] = "stuck"
        if c in SPIKE_FLOOR:
            f[_spike(s, SPIKE_FLOOR[c], causal=causal) & (f == "")] = "spike"
        flags[c] = f
    if {"pm25", "pm10"} <= set(cols):                                    # PM2.5 is a subset of PM10
        bad = (df["pm25"] > df["pm10"] * 1.05 + 2) & (flags["pm25"] == "") & df["pm10"].notna()
        flags.loc[bad, "pm25"] = "consistency"
    clean = df[cols].copy()
    for c in cols:
        clean.loc[flags[c].isin(HARD), c] = np.nan
    return flags, clean


def report(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in flags.columns:
        vc = flags[c].value_counts()
        n = len(flags)
        rows.append({"var": c, **{k: int(vc.get(k, 0)) for k in ["missing", "range", "stuck", "spike", "consistency"]},
                     "passed_%": round(100 * float((flags[c] == "").mean()), 1)})
    return pd.DataFrame(rows).set_index("var")


def recurring_gaps(df: pd.DataFrame, col: str, min_missing: float = 0.95):
    """15-minute slots of the day that are (almost) always empty for `col`: a scheduled routine, not a random outage."""
    s = df[col]
    slot = s.index.hour * 60 + s.index.minute
    miss = s.isna().groupby(slot).mean()
    return [f"{m // 60:02d}:{m % 60:02d}" for m in miss[miss >= min_missing].index]


def night_solar_offset(df: pd.DataFrame):
    """Dataset-level note: median solar-radiation reading when the sun is well below the horizon."""
    if "sr" not in df:
        return None
    el = solar_elevation(df.index)
    night = df["sr"][(el < -10)]
    return None if night.dropna().empty else float(night.median())
