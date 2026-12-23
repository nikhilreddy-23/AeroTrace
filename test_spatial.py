import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aerotrace.spatial import classify
from aerotrace.sourcelens import Baselines, assess
from test_sourcelens import hourly_frame
import pandas as pd


def test_local_regional_none_unknown():
    assert classify({"a": 2.0, "b": 1.0, "c": 0.9})["kind"] == "local"
    assert classify({"a": 2.0, "b": 1.6, "c": 0.9})["kind"] == "regional"
    assert classify({"a": 1.1, "b": 1.0, "c": 0.9})["kind"] == "none"
    assert classify({"a": 2.0, "b": None, "c": None})["kind"] == "unknown"


def test_evidence_share_is_labelled_share_and_sums_to_one():
    hr = hourly_frame(); t = pd.Timestamp("2024-04-10 08:00")
    hr.loc[t, ["no", "no2", "co", "pm25"]] = [24, 75, 1.8, 65]
    ev = assess(Baselines(hr), t)
    shares = [e.share for e in ev.values() if e.share is not None]
    assert shares and abs(sum(shares) - 1.0) < 0.05 and ev["traffic"].share == max(shares)
