"""Shared loading: causal quality gate + cross-station corroboration of suspected spikes.

A lone causal 'spike' flag cannot tell a stuck/faulty sensor from the sudden start of a real event (e.g. fireworks).
If ANOTHER station was elevated (>= 1.5x its usual PM2.5 for the hour) in the same hour or the hour before, the spike is
treated as corroborated: the reading is kept and relabelled 'spike_corroborated'. Uses only data up to hour t.
Stuck plateaus are never released by this rule.
"""
from __future__ import annotations
import pandas as pd
from .io import load_station
from .quality import gate
from .forecast import hourly
from .sourcelens import Baselines

STATIONS = ("bollaram", "sanathnagar", "ecil_kapra")
K = 1.5


def corroborate(stations: dict, k: float = K, max_pass: int = 3) -> dict:
    """stations: name -> {'hr': hourly clean frame, 'raw': hourly raw PM2.5, 'flag': hourly PM2.5 flag}. Modified in place.

    Repeats until nothing new is released (max_pass), so a station released in pass 1 can corroborate another in pass 2
    (order independence). Two stations that are both only 'spike' never corroborate each other: a release needs an
    elevated reading that is already in the cleaned data.
    """
    for v in stations.values():
        v["released"] = 0
    for _ in range(max_pass):
        base = {n: Baselines(v["hr"]) for n, v in stations.items()}
        elev = {}
        for n, v in stations.items():
            r = pd.Series([base[n].ratio("pm25", t) for t in v["hr"].index], index=v["hr"].index, dtype="float64")
            e = (r >= k)
            elev[n] = e | e.shift(1, fill_value=False)
        total = 0
        for n, v in stations.items():
            others = [elev[o].reindex(v["hr"].index, fill_value=False) for o in stations if o != n]
            other = pd.concat(others, axis=1).any(axis=1) if others else pd.Series(False, index=v["hr"].index)
            rel = (v["flag"] == "spike") & other & v["raw"].notna()
            v["hr"].loc[rel, "pm25"] = v["raw"][rel]
            v["flag"] = v["flag"].where(~rel, "spike_corroborated")
            v["released"] += int(rel.sum()); total += int(rel.sum())
        if total == 0:
            break
    return stations


def load_all(root: str = "data/raw", release: bool = True) -> dict:
    out = {}
    for s in STATIONS:
        d = load_station(f"{root}/{s}.csv")
        fl, cl = gate(d, causal=True)
        out[s] = {"d": d, "hr": hourly(cl), "raw": d["pm25"].resample("1h").last(), "flag": fl["pm25"].resample("1h").last().fillna("")}
    return corroborate(out) if release else out
