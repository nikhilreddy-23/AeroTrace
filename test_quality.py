import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from aerotrace.quality import gate, recurring_gaps, solar_elevation


def frame(n=2000, seed=0):
    idx = pd.date_range("2024-03-01", periods=n, freq="15min")
    rng = np.random.default_rng(seed)
    pm = 30 + 8 * np.sin(np.arange(n) / 40) + rng.normal(0, 2, n)
    return pd.DataFrame({"pm25": pm.round(), "pm10": (pm * 2.2).round(), "no2": 25 + rng.normal(0, 3, n)}, index=idx)


def test_raw_values_are_never_modified():
    d = frame(); d.iloc[100:140, 0] = 500.0
    before = d.copy(); gate(d)
    pd.testing.assert_frame_equal(d, before)


def test_stuck_plateau_is_flagged_and_removed_from_clean():
    d = frame(); d.iloc[300:400, 0] = 887.0                      # 25 h at the same value
    flags, clean = gate(d)
    assert (flags["pm25"].iloc[300:400] == "stuck").all() and clean["pm25"].iloc[300:400].isna().all()


def test_hourly_held_values_are_not_mistaken_for_stuck():
    d = frame(); d["pm25"] = d["pm25"].iloc[::4].reindex(d.index).ffill()   # instrument updates hourly, repeated x4
    flags, _ = gate(d)
    assert (flags["pm25"] == "stuck").mean() < 0.01


def test_isolated_spike_flagged_but_normal_data_passes():
    d = frame(); d.iloc[500, 2] = 400.0
    flags, clean = gate(d)
    assert flags["no2"].iloc[500] == "spike" and np.isnan(clean["no2"].iloc[500])
    assert (flags["no2"] == "").mean() > 0.97                      # false-flag rate stays small on clean synthetic data


def test_pm25_above_pm10_is_inconsistent():
    d = frame(); d.iloc[700, 0] = 200.0; d.iloc[700, 1] = 80.0
    flags, _ = gate(d)
    assert flags["pm25"].iloc[700] in ("consistency", "spike")


def test_recurring_daily_gap_is_detected():
    d = frame(4000)
    slot = d.index.hour * 60 + d.index.minute
    d.loc[(slot >= 690) & (slot <= 720), "no2"] = np.nan          # 11:30-12:00 every day
    assert recurring_gaps(d, "no2") == ["11:30", "11:45", "12:00"]


def test_solar_elevation_sane_for_hyderabad():
    noon = solar_elevation(pd.DatetimeIndex(["2024-06-21 12:00"]))[0]
    midnight = solar_elevation(pd.DatetimeIndex(["2024-06-21 00:00"]))[0]
    assert noon > 60 and midnight < -30


def test_short_high_plateau_is_flagged_even_if_not_six_hours():
    d = frame(); d.iloc[600:620, 0] = 493.0                      # 5 h at 493 then normal data
    flags, clean = gate(d)
    assert (flags["pm25"].iloc[600:620] == "stuck").all()


def test_causal_gate_flags_do_not_depend_on_the_future():
    d = frame(1500); d.iloc[300:380, 0] = 887.0; d.iloc[900, 2] = 400.0
    cut = 700
    f_full, _ = gate(d, causal=True)
    f_past, _ = gate(d.iloc[:cut], causal=True)
    pd.testing.assert_frame_equal(f_full.iloc[:cut], f_past)       # changing/removing the future leaves past flags unchanged


def test_retrospective_gate_does_use_future_context():
    d = frame(1500); d.iloc[300:380, 0] = 40.0                      # 20 h plateau at a normal level
    f_full, _ = gate(d); f_past, _ = gate(d.iloc[:320])             # at t=320 only 5 h of it are known
    assert (f_full["pm25"].iloc[300:320] != f_past["pm25"].iloc[300:320]).any()   # documents the difference
