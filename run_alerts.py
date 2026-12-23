"""Alert evaluation: "PM2.5 will be >= 60 ug/m3 in 6 h" (CPCB 'Moderate or worse', indicative).
The alert threshold on the model forecast is chosen ONLY on a validation window (Oct-Dec 2024, model trained on Jan-Sep 2024),
then the model is refit on all data before 1 Jul 2025 and scored once on Jul-Dec 2025.   python run_alerts.py"""
import json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from aerotrace.pipeline import load_all
from aerotrace.forecast import hourly, make_xy

ALL = load_all()
THR, SPLIT = 60, pd.Timestamp("2025-07-01"); VAL0, VAL1 = pd.Timestamp("2024-10-01"), pd.Timestamp("2025-01-01"); out = {}
rf = lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)
prf = lambda ev, al: (lambda tp: (tp / max(int(al.sum()), 1), tp / max(int(ev.sum()), 1)))(int((ev & al).sum()))
f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
for s in ("bollaram", "sanathnagar", "ecil_kapra"):
    hr = ALL[s]["hr"]; F, y, pers, yd = make_xy(hr, 6)
    ok = y.notna() & pers.notna() & yd.notna()
    tr0, va = ok & (F.index < VAL0), ok & (F.index >= VAL0) & (F.index < VAL1)
    pv = pd.Series(rf().fit(F[tr0], y[tr0]).predict(F[va]), index=F.index[va]); ev_v = y[va] >= THR
    grid = np.arange(30, 75, 2.5); sc = [f1(*prf(ev_v, pv >= g)) for g in grid]
    g = float(grid[int(np.argmax(sc))]) if ev_v.sum() >= 20 else float(THR)
    def tuned(series):                                       # same validation window, same grid, same F1 rule as the model
        sv = series[va]; sc_ = [f1(*prf(ev_v, sv >= x)) for x in grid]
        return float(grid[int(np.argmax(sc_))]) if ev_v.sum() >= 20 else float(THR)
    g_yd, g_pe = tuned(yd), tuned(pers)
    tr, te = ok & (F.index < SPLIT), ok & (F.index >= SPLIT)
    pt = pd.Series(rf().fit(F[tr], y[tr]).predict(F[te]), index=F.index[te]); ev = y[te] >= THR
    rows = {"validation_events": int(ev_v.sum()), "chosen_threshold": g, "chosen_threshold_yesterday": g_yd, "chosen_threshold_persistence": g_pe, "test_events": int(ev.sum())}
    for name, pred, thr in [("model@60", pt, THR), (f"model@{g:g}", pt, g), ("same_hour_yesterday@60", yd[te], THR), (f"same_hour_yesterday@{g_yd:g}", yd[te], g_yd),
                            ("persistence@60", pers[te], THR), (f"persistence@{g_pe:g}", pers[te], g_pe)]:
        p, r = prf(ev, pred >= thr); rows[name] = {"precision": round(p, 2), "recall": round(r, 2), "F1": round(f1(p, r), 2), "alerts": int((pred >= thr).sum())}
    out[s] = rows; print(s, json.dumps(rows))
json.dump(out, open("results_alerts.json", "w"), indent=1)

print("\nBhogi check (bonfires at dawn): mean burning evidence score 03:00-08:00 on 13/14 Jan vs other Jan mornings")
import warnings; warnings.filterwarnings("ignore")
from aerotrace.sourcelens import Baselines, assess
for s in ("bollaram", "sanathnagar", "ecil_kapra"):
    hr = ALL[s]["hr"]; B = Baselines(hr); idx = hr.index
    for yr in (2024, 2025):
        days = [f"{yr}-01-13", f"{yr}-01-14"]
        hrs = [pd.Timestamp(x) + pd.Timedelta(hours=h) for x in days for h in range(3, 9)]; hrs = [t for t in hrs if t in idx and not pd.isna(hr.at[t, "pm25"])]
        ctr = [t for t in idx if t.month == 1 and t.year == yr and 3 <= t.hour < 9 and t.strftime("%Y-%m-%d") not in days and not pd.isna(hr.at[t, "pm25"])][::2]
        if len(hrs) < 4 or len(ctr) < 10: print(f"  {s} {yr}: too few valid hours ({len(hrs)}/{len(ctr)})"); continue
        m = lambda L, k: float(np.nanmean([k(t) for t in L]))
        sc = lambda t: assess(B, t, s)["biomass_waste_burning"].score; pr = lambda t: B.ratio("pm25", t) or np.nan
        print(f"  {s:<12}{yr}: burning score {m(hrs, sc):.2f} vs control {m(ctr, sc):.2f} | PM2.5 {m(hrs, pr):.2f}x vs {m(ctr, pr):.2f}x | n={len(hrs)}")
