"""Validation extras requested by reviewers (all real TSPCB data).  python run_validation.py
 1 false-alert hook: hours a naive alert would call Poor/Severe because of faulty readings
 2 forecast vs the BEST baseline, on gated and on raw (ungated) targets, plus alert precision/recall at >=60 ug/m3
 3 does the causal spike rule delete real episode starts?
 4 local vs regional episodes across the three stations
 5 SourceLens face-validity on Diwali nights
"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from aerotrace.pipeline import load_all
from aerotrace.forecast import hourly, make_xy
from aerotrace.sourcelens import Baselines, assess, LABEL

ST = ("bollaram", "sanathnagar", "ecil_kapra"); SPLIT = pd.Timestamp("2025-07-01"); THR = 60
data = load_all()

print("\n== 1. NAIVE ALERT vs GATED ALERT (hourly PM2.5, whole 2024-25) ==")
print(f"{'station':<13}{'raw>=120 (Poor+)':>18}{'gate removed':>14}{'raw>250 (Severe)':>18}{'gate removed':>14}")
for s in ST:
    r, f = data[s]["raw"], data[s]["flag"]; bad = f.isin(["stuck", "spike", "range", "consistency"])   # corroborated spikes are kept, so not counted as removed
    a, b = (r >= 120), (r > 250)
    print(f"{s:<13}{int(a.sum()):>18}{int((a & bad).sum()):>14}{int(b.sum()):>18}{int((b & bad).sum()):>14}")

print("\n== 2. FORECAST vs BEST BASELINE; alert metrics at target >= 60 ug/m3 ==")
for s in ST:
    hr, raw = data[s]["hr"], data[s]["raw"]
    F, y, pers, yd = make_xy(hr, 6); ok = y.notna() & pers.notna() & yd.notna(); tr, te = ok & (F.index < SPLIT), ok & (F.index >= SPLIT)
    P = {"persistence": pers[te], "same_hour_yesterday": yd[te]}
    for n, m in {"random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0),
                 "hist_gb": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6, random_state=0)}.items():
        P[n] = pd.Series(m.fit(F[tr], y[tr]).predict(F[te]), index=F.index[te])
    yt = y[te]; yraw = raw.shift(-6).reindex(yt.index); okr = yraw.notna()
    mae = {k: float(np.mean(np.abs(v - yt))) for k, v in P.items()}; best = min(mae["persistence"], mae["same_hour_yesterday"])
    bname = "persistence" if mae["persistence"] <= mae["same_hour_yesterday"] else "same_hour_yesterday"
    print(f"\n{s}: test rows {len(yt)}, events (target>={THR}): {int((yt >= THR).sum())}; strongest baseline = {bname} (MAE {best:.2f})")
    print(f"  {'method':<22}{'MAE gated':>10}{'vs best base':>13}{'MAE raw tgt':>13}{'precision':>10}{'recall':>8}{'F1':>6}")
    for k, v in P.items():
        ev, al = (yt >= THR), (v >= THR); tp = int((ev & al).sum()); pr = tp / max(int(al.sum()), 1); rc = tp / max(int(ev.sum()), 1)
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
        print(f"  {k:<22}{mae[k]:>10.2f}{100 * (1 - mae[k] / best):>12.1f}%{float(np.mean(np.abs(v[okr] - yraw[okr]))):>13.2f}{pr:>10.2f}{rc:>8.2f}{f1:>6.2f}")

print("\n== 3. CAUSAL SPIKE RULE: does it delete real episode starts? ==")
for s in ST:
    r, f = data[s]["raw"], data[s]["flag"]; sp = f[f == "spike"].index
    nxt = [r[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=3)].mean() for t in sp]
    sust = sum(1 for v in nxt if v >= 60)
    print(f"{s:<13} causal PM2.5 'spike' hours: {len(sp)}; of which PM2.5 stayed >=60 for the next 3 h (looks like a real episode, not a blip): {sust}")

print("\n== 4. LOCAL vs REGIONAL episodes (PM2.5 >= 1.5x own same-hour norm) ==")
B = {s: Baselines(data[s]["hr"]) for s in ST}
idx = data["bollaram"]["hr"].index; rat = pd.DataFrame({s: [B[s].ratio("pm25", t) for t in idx] for s in ST}, index=idx)
valid = rat.notna().sum(axis=1); hi = (rat >= 1.5).sum(axis=1)
ev = (hi >= 1) & (valid >= 2)
print(f"hours with >=2 valid stations: {int((valid >= 2).sum())}; hours with >=1 elevated: {int(ev.sum())}")
print(f"  local (1 station elevated): {int((ev & (hi == 1)).sum())}   regional (>=2 elevated): {int((ev & (hi >= 2)).sum())}   all 3 elevated: {int((hi == 3).sum())}")
print("  which station is elevated alone:", {s: int((ev & (hi == 1) & (rat[s] >= 1.5)).sum()) for s in ST})

print("\n(Bhogi is checked at dawn, when its bonfires burn, in run_alerts.py -> results_alerts.txt)")
print("\n== 5. SOURCELENS on festival evenings (18:00-23:00). Mean evidence score for burning; control = other evenings, same year, +-15 days ==")
for s in ST:
    for lab, days in [("Diwali 2024 (31 Oct/1 Nov)", ["2024-10-31", "2024-11-01"]), ("Diwali 2025 (20/21 Oct)", ["2025-10-20", "2025-10-21"])]:
        hrs = [pd.Timestamp(d) + pd.Timedelta(hours=h) for d in days for h in range(18, 24)]
        hrs = [t for t in hrs if t in idx and not pd.isna(data[s]["hr"].at[t, "pm25"])]
        if len(hrs) < 4: print(f"  {s:<12}{lab:<32} too few valid hours ({len(hrs)})"); continue
        ctr = [t for t in idx if t.hour >= 18 and abs((t.normalize() - pd.Timestamp(days[0])).days) <= 15 and t.normalize().strftime("%Y-%m-%d") not in days and not pd.isna(data[s]["hr"].at[t, "pm25"])][::3]
        sc = lambda L: (np.nanmean([assess(B[s], t, s)["biomass_waste_burning"].score for t in L]), np.nanmean([B[s].ratio("pm25", t) or np.nan for t in L]), np.nanmean([B[s].ratio("co", t) or np.nan for t in L]))
        a, b = sc(hrs), sc(ctr)
        print(f"  {s:<12}{lab:<32} burning score {a[0]:.2f} (control {b[0]:.2f}) | PM2.5 {a[1]:.2f}x vs {b[1]:.2f}x | CO {a[2]:.2f}x vs {b[2]:.2f}x | n={len(hrs)}")
