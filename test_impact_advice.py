import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from aerotrace.impactlab import estimate
from aerotrace.advice import build_facts, template_advice, grounded, band, llm_advice
from aerotrace.sourcelens import SourceEvidence


def synth(n=3000, seed=0, coef=0.5):
    idx = pd.date_range("2024-01-01", periods=n, freq="1h"); r = np.random.default_rng(seed)
    no2 = 25 + r.normal(0, 8, n)
    return pd.DataFrame({"pm25": 10 + coef * no2 + r.normal(0, 2, n), "no": 8 + r.normal(0, 2, n), "no2": no2,
                         "co": 0.6 + r.normal(0, .1, n), "temp": 30 + r.normal(0, 2, n), "rh": 60 + r.normal(0, 5, n), "ws": 1 + r.normal(0, .3, n)}, index=idx)


def test_scenario_recovers_a_known_synthetic_relationship_with_ci():
    hr = synth(coef=0.5); s = estimate(hr, hr.index[-500:], {"traffic": 0.2}, n_boot=60)
    expected = -0.2 * 0.5 * hr["no2"].iloc[-500:].mean()
    assert s.low <= s.mean_change <= s.high and abs(s.mean_change - expected) < 0.6 and s.r2 > 0.5


def test_no_relationship_gives_weak_warning():
    hr = synth(coef=0.0); s = estimate(hr, hr.index[-300:], {"traffic": 0.5}, n_boot=40)
    assert abs(s.mean_change) < 1.0 and any("explains only" in c for c in s.caveats)


def test_template_advice_uses_only_facts_and_is_grounded():
    ev = [SourceEvidence("dust", 0.7, 0.9, "High", ["PM10 is 3.8x its usual level"])]
    f = build_facts("Bollaram", "2025-11-02 20:00", 95.0, 110.0, 95.0, ev, "PM10 missing")
    t = template_advice(f)
    assert all(grounded(v, f) for v in t.values()) and "confirmed" not in t["authority"].replace("not confirmed", "")


def test_ungrounded_numbers_are_rejected():
    f = build_facts("X", "t", 40.0, 50.0, 40.0, [], "ok")
    assert grounded("PM2.5 is 40 and 50", f) and not grounded("PM2.5 will reach 180", f)


def test_llm_failure_falls_back_to_template():
    f = build_facts("X", "t", 40.0, 50.0, 40.0, [], "ok"); t = template_advice(f)
    adv, used = llm_advice(f, t, host="http://127.0.0.1:9", timeout=1)
    assert adv == t and used is False


def test_cpcb_pm25_bands():
    assert band(25) == "Good" and band(75) == "Moderate" and band(300) == "Severe"


def test_empty_window_returns_message_not_crash():
    hr = synth(); hr.loc[hr.index[-24:], "no2"] = np.nan
    s = estimate(hr, hr.index[-24:], {"traffic": 0.2}, n_boot=10)
    assert np.isnan(s.mean_change) and any("No hour" in c for c in s.caveats)
