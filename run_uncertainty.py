"""Uncertainty and robustness checks.  python run_uncertainty.py > results_uncertainty.txt
 A day-block bootstrap of the forecast gain (Random Forest vs strongest baseline, same test rows)
 B is the burning score just a PM2.5 detector? Spearman vs PM2.5 ratio, and Diwali vs PM2.5-matched ordinary evenings
 C what-if fit on the full 2024-25 history
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from aerotrace.pipeline import load_all
from aerotrace.forecast import make_xy
from aerotrace.sourcelens import Baselines, assess
from aerotrace import impactlab

ST = ("bollaram", "sanathnagar", "ecil_kapra"); SPLIT = pd.Timestamp("2025-07-01"); rng = np.random.default_rng(0)
data = load_all()

print("== A. Day-block bootstrap (2000 resamples) of the Random Forest MAE gain vs the strongest baseline, test Jul-Dec 2025 ==")
for s in ST:
    hr = data[s]["hr"]; F, y, pers, yd = make_xy(hr, 6); ok = y.notna() & pers.notna() & yd.notna()
    tr, te = ok & (F.index < SPLIT), ok & (F.index >= SPLIT)
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(F[tr], y[tr])
    yt = y[te]; e_m = np.abs(rf.predict(F[te]) - yt.values); e_p = np.abs(pers[te].values - yt.values); e_y = np.abs(yd[te].values - yt.values)
    day = pd.Series(yt.index.normalize()); days = day.unique(); grp = {d: np.where(day.values == d)[0] for d in days}
    gains = []
    for _ in range(2000):
        pick = rng.choice(len(days), len(days)); ix = np.concatenate([grp[days[i]] for i in pick])
        base = min(e_p[ix].mean(), e_y[ix].mean()); gains.append(100 * (1 - e_m[ix].mean() / base))
    base0 = min(e_p.mean(), e_y.mean())
    print(f"  {s:<12} gain {100 * (1 - e_m.mean() / base0):5.1f}%  90% interval {np.percentile(gains, 5):5.1f} to {np.percentile(gains, 95):5.1f}  ({len(days)} test days)")

print("\n== B. Is the burning score only a PM2.5 detector? (evenings 18:00-23:00, 2024-25) ==")
FEST = {"2024-10-30", "2024-10-31", "2024-11-01", "2025-10-19", "2025-10-20", "2025-10-21"}
for s in ST:
    hr = data[s]["hr"]; B = Baselines(hr); idx = hr.index
    ev = [t for t in idx if t.hour >= 18 and not pd.isna(hr.at[t, "pm25"])]
    dw = [t for t in ev if t.strftime("%Y-%m-%d") in {"2024-10-31", "2024-11-01", "2025-10-20", "2025-10-21"}]
    ctr = [t for t in ev if t.strftime("%Y-%m-%d") not in FEST][::3]
    def feat(L):
        r = np.array([B.ratio("pm25", t) if B.ratio("pm25", t) is not None else np.nan for t in L], dtype=float)
        sc = np.array([assess(B, t, s)["biomass_waste_burning"].score for t in L], dtype=float); return r, sc
    rc, sc_c = feat(ctr); rd, sc_d = feat(dw)
    m = ~np.isnan(rc) & ~np.isnan(sc_c); rho = spearmanr(rc[m], sc_c[m])[0]
    diffs = []
    for r0, s0 in zip(rd, sc_d):
        if np.isnan(r0) or np.isnan(s0): continue
        pool = sc_c[m & (np.abs(rc - r0) <= 0.25 * r0)]
        if len(pool) >= 3: diffs.append((s0, pool.mean()))
    if diffs:
        a = np.mean([d[0] for d in diffs]); b = np.mean([d[1] for d in diffs])
        print(f"  {s:<12} Spearman(burning score, PM2.5 ratio) on ordinary evenings = {rho:.2f}; Diwali hours with >=3 PM2.5-matched ordinary hours: n={len(diffs)}, score {a:.2f} vs matched {b:.2f}")
    else:
        print(f"  {s:<12} Spearman = {rho:.2f}; no Diwali hours had >=3 PM2.5-matched ordinary hours")

print("\n== C. What-if fit on the full 2024-25 history (traffic tracers -20%) ==")
for s in ST:
    hr = data[s]["hr"]; sc = impactlab.estimate(hr, hr.index, {"traffic": 0.2})
    print(f"  {s:<12} implied PM2.5 change {sc.mean_change:+.1f} ug/m3 (90% range {sc.low:+.1f} to {sc.high:+.1f}); R2 = {sc.r2:.2f}")
