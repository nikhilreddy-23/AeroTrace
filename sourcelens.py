"""SourceLens: explainable source-EVIDENCE scores for one station and one hour.

NOT source apportionment. Outputs are relative evidence scores in [0, 1] with supporting, contradicting and missing
evidence, an evidence-completeness figure and alternative explanations. No percentage of PM2.5 mass is ever produced.
Indicators compare each variable with the station's own expected value for that hour of day (median of the same hour
over the previous 30 days, causal), so a station is compared with itself, not with another station.
Wind direction is used through an empirical sector signature learned from the station's history (which wind sectors are
associated with higher SO2); no facility coordinates are assumed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

SOURCES = ["traffic", "dust", "industrial_combustion", "biomass_waste_burning"]
LABEL = {"traffic": "Traffic-related combustion", "dust": "Road / construction dust",
         "industrial_combustion": "Industrial / combustion", "biomass_waste_burning": "Biomass or waste burning"}
ALTERNATIVES = {
    "traffic": ["Other combustion sources emit NOx/CO too", "Stagnant air can raise all primary pollutants at once"],
    "dust": ["Sea-salt/soil dust transported from far away", "Instrument or humidity effects on coarse PM"],
    "industrial_combustion": ["SO2 also comes from other combustion (diesel generators, coal, biomass)",
                              "Wind-sector association is statistical, not proof of a specific facility"],
    "biomass_waste_burning": ["Traffic in stagnant evening air looks similar", "No satellite fire data was available to confirm burning"],
}
MISSING = {
    "traffic": ["Road/traffic counts and road proximity for the station"],
    "dust": ["Construction permits/sites and road-dust surveys"],
    "industrial_combustion": ["Facility locations and emission inventory", "Chemical speciation of PM"],
    "biomass_waste_burning": ["Satellite fire detections (not ingested)", "Chemical tracers such as potassium or levoglucosan"],
}


def _clip(x, lo=-1.0, hi=1.0):
    return float(np.clip(x, lo, hi))


@dataclass
class Indicator:
    name: str
    weight: float
    strength: Optional[float]        # in [-1, 1]; None = could not be evaluated (missing input)
    text: str


@dataclass
class SourceEvidence:
    source: str
    score: float                     # 0..1, relative evidence score
    completeness: float              # share of indicator weight that could be evaluated
    level: str                       # Insufficient / Low / Moderate / High
    supporting: List[str] = field(default_factory=list)
    contradicting: List[str] = field(default_factory=list)
    unavailable: List[str] = field(default_factory=list)
    missing_evidence: List[str] = field(default_factory=list)
    alternatives: List[str] = field(default_factory=list)
    share: Optional[float] = None    # INDICATIVE share of the evidence among candidate sources; NOT a share of PM2.5 mass


class Baselines:
    """Expected hourly value per variable: median of the same hour over the previous `days` days (causal)."""

    def __init__(self, hr: pd.DataFrame, days: int = 30):
        self.hr = hr
        self.expected = {}
        for c in hr.columns:
            piv = hr[c].groupby([hr.index.normalize(), hr.index.hour]).first().unstack()
            exp = piv.shift(1).rolling(days, min_periods=10).median()
            self.expected[c] = exp
        self.hot_sector = self._so2_sector()

    def exp(self, c: str, t: pd.Timestamp) -> Optional[float]:
        try:
            v = self.expected[c].loc[t.normalize(), t.hour]
        except KeyError:
            return None
        return None if pd.isna(v) else float(v)

    def ratio(self, c: str, t: pd.Timestamp) -> Optional[float]:
        if c not in self.hr or t not in self.hr.index:
            return None
        v, e = self.hr.at[t, c], self.exp(c, t)
        if pd.isna(v) or e is None or e <= 0:
            return None
        return float(v) / e

    def _so2_sector(self, bins: int = 16, min_n: int = 150, lift: float = 1.2) -> Optional[set]:
        if "so2" not in self.hr or "wd" not in self.hr:
            return None
        d = self.hr[["so2", "wd"]].dropna()
        if len(d) < 1000:
            return None
        sec = ((d["wd"] + 360 / bins / 2) % 360 // (360 / bins)).astype(int)
        g = d["so2"].groupby(sec)
        med, n = g.median(), g.size()
        base = d["so2"].median()
        hot = {int(k) for k in med.index if n[k] >= min_n and base > 0 and med[k] >= lift * base}
        return hot or None

    def in_hot_sector(self, wd: float, bins: int = 16) -> Optional[bool]:
        if self.hot_sector is None or pd.isna(wd):
            return None
        return int((wd + 360 / bins / 2) % 360 // (360 / bins)) in self.hot_sector


def _r(r: Optional[float], hi: float = 2.0) -> Optional[float]:
    """ratio vs expected -> strength: 1.0 at `hi` x expected, 0 at expected, negative below."""
    return None if r is None else _clip((r - 1) / (hi - 1))


def _score(inds: List[Indicator], source: str) -> SourceEvidence:
    avail = [i for i in inds if i.strength is not None]
    tot_w, av_w = sum(i.weight for i in inds), sum(i.weight for i in avail)
    comp = av_w / tot_w if tot_w else 0.0
    raw = sum(i.weight * i.strength for i in avail) / av_w if av_w else 0.0
    score = max(0.0, raw)
    level = "Insufficient" if comp < 0.4 else ("High" if score >= 0.6 else "Moderate" if score >= 0.3 else "Low")
    return SourceEvidence(
        source=source, score=round(score, 2), completeness=round(comp, 2), level=level,
        supporting=[i.text for i in avail if i.strength >= 0.3], contradicting=[i.text for i in avail if i.strength <= -0.3],
        unavailable=[i.name for i in inds if i.strength is None], missing_evidence=MISSING[source], alternatives=ALTERNATIVES[source])


def assess(base: Baselines, t: pd.Timestamp, station_name: str = "", industrial_context: bool = False) -> Dict[str, SourceEvidence]:
    hr = base.hr
    row = hr.loc[t]
    g = lambda c: (None if c not in hr or pd.isna(row.get(c)) else float(row[c]))
    R = lambda c: base.ratio(c, t)
    hour, weekday = t.hour, t.dayofweek
    pm25r, pm10r, nor, no2r, cor, so2r = R("pm25"), R("pm10"), R("no2"), R("no2"), R("co"), R("so2")
    nor = R("no")
    fmt = lambda r: "n/a" if r is None else f"{r:.1f}x"
    nox_r = None if (nor is None and no2r is None) else float(np.mean([x for x in (nor, no2r) if x is not None]))
    fine = None if (g("pm25") is None or g("pm10") in (None, 0)) else g("pm25") / g("pm10")
    e25, e10 = base.exp("pm25", t), base.exp("pm10", t)
    fine_rel = None if (fine is None or not e25 or not e10) else fine / (e25 / e10)

    traffic = [
        Indicator("NO/NO2 vs usual for this hour", 2.0, _r(nox_r), f"NO/NO2 are {fmt(nox_r)} their usual level for this hour"),
        Indicator("CO vs usual", 1.5, _r(cor, 1.5), f"CO is {fmt(cor)} its usual level"),
        Indicator("rush-hour timing", 1.0, 1.0 if hour in (7, 8, 9, 10, 17, 18, 19, 20, 21) else (-0.5 if hour in (1, 2, 3, 4, 5) else 0.0),
                  f"time is {hour:02d}:00 (traffic peaks are about 07-10 and 17-21)"),
        Indicator("PM2.5 co-elevated", 1.0, _r(pm25r), f"PM2.5 is {fmt(pm25r)} its usual level"),
    ]
    rh, ws = g("rh"), g("ws")
    dust = [
        Indicator("PM10 vs usual", 2.0, _r(pm10r), f"PM10 is {fmt(pm10r)} its usual level"),
        Indicator("coarse share of PM higher than usual", 2.0, None if fine_rel is None else _clip((1 - fine_rel) / 0.25),
                  f"PM2.5/PM10 ratio is {'n/a' if fine_rel is None else f'{fine_rel:.2f}'}x its usual value (below 1 means a coarser mix)"),
        Indicator("dry air", 1.0, None if rh is None else _clip((70 - rh) / 30), f"relative humidity is {'n/a' if rh is None else f'{rh:.0f}'}%"),
        Indicator("wind strong enough to lift dust", 1.0, None if ws is None else _clip((ws - 1) / 2), f"wind speed is {'n/a' if ws is None else f'{ws:.1f}'} m/s"),
    ]
    hot = base.in_hot_sector(g("wd")) if g("wd") is not None else None
    voc = [R(c) for c in ("benzene", "toluene", "xylene")]
    voc = [v for v in voc if v is not None]
    voc_r = float(np.mean(voc)) if voc else None
    so2_no2 = None
    if so2r is not None and no2r is not None and no2r > 0:
        so2_no2 = so2r / no2r
    industrial = [
        Indicator("SO2 vs usual", 2.0, _r(so2r), f"SO2 is {fmt(so2r)} its usual level"),
        Indicator("SO2 high relative to NO2", 1.5, _r(so2_no2, 2.0), f"SO2 is elevated relative to NO2 ({fmt(so2_no2)} the usual ratio)"),
        Indicator("solvent/aromatic VOCs vs usual", 1.0, _r(voc_r), f"benzene/toluene/xylene are {fmt(voc_r)} their usual level"),
        Indicator("wind from a sector historically linked to higher SO2", 1.5, None if hot is None else (1.0 if hot else -0.5),
                  "wind direction is inside / outside the sectors that have historically carried higher SO2 at this station"),
        Indicator("station is in a named industrial area", 0.5, 0.5 if industrial_context else None,
                  f"{station_name} is named as an industrial area (context only, not evidence of current emissions)"),
    ]
    burning = [
        Indicator("CO and PM2.5 both elevated", 2.0, None if (cor is None or pm25r is None) else min(_r(cor, 1.5), _r(pm25r)),
                  f"CO ({fmt(cor)}) and PM2.5 ({fmt(pm25r)}) are both above usual"),
        Indicator("evening/night timing", 1.0, 1.0 if (hour >= 18 or hour <= 5) else -0.5, f"time is {hour:02d}:00 (burning evidence is weighted to 18:00-05:00)"),
        Indicator("fine particles dominate", 1.0, None if fine_rel is None else _clip((fine_rel - 1) / 0.2), f"PM2.5/PM10 ratio is {'n/a' if fine_rel is None else f'{fine_rel:.2f}'}x its usual value (above 1 means finer particles)"),
        Indicator("stagnant air", 1.0, None if ws is None else _clip((1.5 - ws)), f"wind speed is {'n/a' if ws is None else f'{ws:.1f}'} m/s"),
    ]
    out = {"traffic": _score(traffic, "traffic"), "dust": _score(dust, "dust"),
           "industrial_combustion": _score(industrial, "industrial_combustion"), "biomass_waste_burning": _score(burning, "biomass_waste_burning")}
    usable = [e for e in out.values() if e.level != "Insufficient"]
    tot = sum(e.score for e in usable)
    if tot > 0:
        for e in usable:
            e.share = round(e.score / tot, 2)
    return out


def rank(ev: Dict[str, SourceEvidence]):
    return sorted(ev.values(), key=lambda e: (e.level == "Insufficient", -e.score))
