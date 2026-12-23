"""python run_forecast.py [--horizon 6] -> chronological-split forecast benchmark on the three stations."""
import argparse, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from aerotrace.pipeline import load_all
from aerotrace.forecast import hourly, make_xy, metrics

ap = argparse.ArgumentParser(); ap.add_argument("--horizon", type=int, default=6); ap.add_argument("--out", default="results_forecast.json")
a = ap.parse_args()
ALL = load_all()
SPLIT = pd.Timestamp("2025-07-01")
out = {}
for st in ("bollaram", "sanathnagar", "ecil_kapra"):
    hr = ALL[st]["hr"]      # causal gate + cross-station corroboration of spikes
    F, y, persist, yday = make_xy(hr, a.horizon)
    ok = y.notna() & persist.notna() & yday.notna()
    tr, te = ok & (F.index < SPLIT), ok & (F.index >= SPLIT)
    # train on rows with a target (features may have NaN: both models handle it)
    models = {"hist_gb": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6, random_state=0),
              "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)}
    preds = {"persistence": persist[te], "same_hour_yesterday": yday[te]}
    for name, m in models.items():
        m.fit(F[tr], y[tr]); preds[name] = pd.Series(m.predict(F[te]), index=F.index[te])
    yt = y[te]
    res = {k: metrics(yt, v) for k, v in preds.items()}
    pers = res["persistence"]["MAE"]
    for k in res: res[k]["MAE_skill_vs_persistence_%"] = round(100 * (1 - res[k]["MAE"] / pers), 1)
    month = yt.index.to_period("M")
    bymonth = {k: {str(m): round(float(np.mean(np.abs(v[month == m] - yt[month == m]))), 1) for m in sorted(set(month))} for k, v in preds.items() if k in ("persistence", "hist_gb")}
    out[st] = {"train_rows": int(tr.sum()), "test_rows": int(te.sum()), "test_mean_pm25": round(float(yt.mean()), 1), "metrics": res, "MAE_by_month": bymonth}
    print(f"\n=== {st}: horizon {a.horizon} h | train {int(tr.sum())} rows, test {int(te.sum())} rows (Jul-Dec 2025), mean PM2.5 in test {yt.mean():.1f}")
    print(f"{'model':<22}{'MAE':>7}{'RMSE':>8}{'MAE skill vs persistence':>28}")
    for k, v in res.items(): print(f"{k:<22}{v['MAE']:>7.2f}{v['RMSE']:>8.2f}{v['MAE_skill_vs_persistence_%']:>27.1f}%")
    print(" MAE by month  persistence:", bymonth["persistence"]); print("               hist_gb    :", bymonth["hist_gb"])
json.dump(out, open(a.out, "w"), indent=1)
