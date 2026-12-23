import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from aerotrace.pipeline import corroborate
from test_sourcelens import hourly_frame


def _station(n_spike_at, seed):
    hr = hourly_frame(60, seed)[["pm25"]].copy(); raw = hr["pm25"].copy(); flag = pd.Series("", index=hr.index)
    for t in n_spike_at:
        raw[t] = 200.0; hr.loc[t, "pm25"] = np.nan; flag[t] = "spike"
    return {"hr": hr, "raw": raw, "flag": flag}


def test_spike_is_kept_when_another_station_is_elevated_and_dropped_when_not():
    t = pd.Timestamp("2024-04-10 20:00")
    a = _station([t], 1)
    b = _station([], 2); b["hr"].loc[t - pd.Timedelta(hours=1), "pm25"] = 90.0       # neighbour elevated the hour before
    out = corroborate({"a": a, "b": b})
    assert out["a"]["flag"][t] == "spike_corroborated" and out["a"]["hr"].at[t, "pm25"] == 200.0
    a2, b2 = _station([t], 1), _station([], 2)                                       # neighbour normal: lone spike stays suspect
    out2 = corroborate({"a": a2, "b": b2})
    assert out2["a"]["flag"][t] == "spike" and np.isnan(out2["a"]["hr"].at[t, "pm25"])


def test_stuck_flags_are_never_released():
    t = pd.Timestamp("2024-04-10 20:00")
    a = _station([], 1); a["flag"][t] = "stuck"; a["hr"].loc[t, "pm25"] = np.nan
    b = _station([], 2); b["hr"].loc[t, "pm25"] = 99.0
    assert corroborate({"a": a, "b": b})["a"]["flag"][t] == "stuck"


def test_chain_release_is_order_independent_and_lone_spikes_do_not_corroborate_each_other():
    t = pd.Timestamp("2024-04-10 20:00")
    for order in (("a", "b", "c"), ("c", "b", "a")):
        sts = {"a": _station([t], 1), "b": _station([t], 2), "c": _station([], 3)}
        sts["c"]["hr"].loc[t, "pm25"] = 120.0                                        # only c is genuinely elevated
        out = corroborate({n: sts[n] for n in order})
        assert out["a"]["flag"][t] == "spike_corroborated" and out["b"]["flag"][t] == "spike_corroborated"
    x, y = _station([t], 1), _station([t], 2)                                        # two lone spikes, nobody elevated
    out = corroborate({"x": x, "y": y})
    assert out["x"]["flag"][t] == "spike" and out["y"]["flag"][t] == "spike"
