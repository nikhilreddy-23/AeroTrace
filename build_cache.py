"""python build_cache.py -> cache/<station>_hourly.csv, cache/<station>_forecast.csv (test-period predictions), cache/quality.json"""
import json, os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from aerotrace.pipeline import load_all
from aerotrace.quality import gate, report
from aerotrace.forecast import hourly, make_xy

ALL = load_all(); SPLIT = pd.Timestamp("2025-07-01"); os.makedirs("cache", exist_ok=True); q = {}
for st in ("bollaram", "sanathnagar", "ecil_kapra"):
    d = ALL[st]["d"]
    hr = ALL[st]["hr"]; hr.to_csv(f"cache/{st}_hourly.csv", index_label="ts")
    pd.DataFrame({"raw": ALL[st]["raw"], "clean": hr["pm25"], "flag": ALL[st]["flag"]}).to_csv(f"cache/{st}_pm25_trust.csv", index_label="ts")
    rep = report(d, gate(d)[0]); q[st] = rep.to_dict(orient="index")
    F, y, pers, yday = make_xy(hr, 6)
    ok = y.notna() & pers.notna() & yday.notna(); tr = ok & (F.index < SPLIT)
    m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(F[tr], y[tr])
    te = F.index >= SPLIT
    out = pd.DataFrame({"pred_rf": m.predict(F[te]), "persistence": pers[te], "same_hour_yesterday": yday[te], "actual": y[te]}, index=F.index[te])
    out.index.name = "origin"; out.to_csv(f"cache/{st}_forecast.csv"); print(st, len(out))
json.dump(q, open("cache/quality.json", "w"), indent=1)
