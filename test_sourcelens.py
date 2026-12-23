import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from aerotrace.sourcelens import Baselines, assess, rank


def hourly_frame(days=45, seed=1):
    idx = pd.date_range("2024-03-01", periods=days * 24, freq="1h")
    r = np.random.default_rng(seed)
    n = len(idx)
    return pd.DataFrame({"pm25": 30 + r.normal(0, 2, n), "pm10": 70 + r.normal(0, 3, n), "no": 8 + r.normal(0, .5, n),
                         "no2": 25 + r.normal(0, 1, n), "co": 0.6 + r.normal(0, .02, n), "so2": 7 + r.normal(0, .5, n),
                         "benzene": 0.8 + r.normal(0, .05, n), "toluene": 2 + r.normal(0, .1, n), "xylene": 1.6 + r.normal(0, .1, n),
                         "rh": 60.0, "ws": 1.0, "wd": 180.0, "temp": 30.0}, index=idx)


def top(hr, t, **kw):
    return rank(assess(Baselines(hr), t, **kw))[0]


def test_traffic_pattern_at_rush_hour_ranks_traffic_first():
    hr = hourly_frame(); t = pd.Timestamp("2024-04-10 08:00")
    hr.loc[t, ["no", "no2", "co", "pm25"]] = [24, 75, 1.8, 65]
    assert top(hr, t).source == "traffic"


def test_coarse_dry_windy_pm10_pattern_ranks_dust_first():
    hr = hourly_frame(); t = pd.Timestamp("2024-04-10 14:00")
    hr.loc[t, ["pm10", "pm25", "rh", "ws"]] = [280, 36, 35, 3.5]
    assert top(hr, t).source == "dust"


def test_so2_without_nox_points_to_industrial_candidate():
    hr = hourly_frame(); t = pd.Timestamp("2024-04-10 14:00")
    hr.loc[t, ["so2", "benzene", "toluene"]] = [40, 2.5, 6]
    e = top(hr, t)
    assert e.source == "industrial_combustion" and e.level in ("Low", "Moderate", "High") and e.score > 0


def test_missing_inputs_lower_completeness_and_are_listed():
    hr = hourly_frame(); t = pd.Timestamp("2024-04-10 14:00")
    hr.loc[t, ["pm10", "rh", "ws"]] = np.nan
    d = assess(Baselines(hr), t)["dust"]
    assert d.completeness < 0.4 and d.level == "Insufficient" and d.unavailable


def test_normal_hour_gives_no_strong_evidence_and_no_percentages():
    hr = hourly_frame(); t = pd.Timestamp("2024-04-10 14:00")
    ev = assess(Baselines(hr), t)
    assert all(e.level in ("Low", "Insufficient") and 0 <= e.score <= 1 for e in ev.values())


def test_every_result_lists_alternatives_and_missing_evidence():
    ev = assess(Baselines(hourly_frame()), pd.Timestamp("2024-04-10 14:00"))
    assert all(e.alternatives and e.missing_evidence for e in ev.values())


def test_baseline_is_causal():
    hr = hourly_frame(); t = pd.Timestamp("2024-04-10 14:00")
    a = Baselines(hr).ratio("pm25", t)
    hr2 = hr.copy(); hr2.loc[hr2.index > t, "pm25"] = 999.0           # change the future
    assert abs(Baselines(hr2).ratio("pm25", t) - a) < 1e-9
