"""AeroTrace dashboard.  streamlit run app.py   (run `python build_cache.py` once first)"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aerotrace import advice as adv
from aerotrace import impactlab
from aerotrace import spatial
from aerotrace.sourcelens import LABEL, Baselines, assess, rank

ROOT = Path(__file__).parent
STATIONS = {"bollaram": "Bollaram Industrial Area", "sanathnagar": "Sanathnagar", "ecil_kapra": "ECIL Kapra"}
STATUS_COL = {"High": "#b91c1c", "Moderate": "#b45309", "Low": "#57534e", "Insufficient": "#a8a29e"}
CAT_COL = {"Good": "#15803d", "Satisfactory": "#65a30d", "Moderate": "#ca8a04", "Poor": "#ea580c", "Very poor": "#dc2626", "Severe": "#7f1d1d", "Unknown": "#78716c"}

st.set_page_config(page_title="AeroTrace", layout="wide", page_icon="🌫️")
st.markdown("""<style>.block-container{padding-top:1.4rem;max-width:1250px}
h1{font-weight:700;letter-spacing:-.02em;margin-bottom:0}
.card{background:#fff;border:1px solid #e7e3da;border-radius:10px;padding:14px 16px;margin-bottom:10px}
.kpi{font-size:2rem;font-weight:700;line-height:1.1}.sub{color:#57534e;font-size:.85rem}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;color:#fff;font-size:.78rem;font-weight:600}
.warn{background:#fef3c7;border:1px solid #fcd34d;border-radius:8px;padding:8px 12px;font-size:.85rem}</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def hourly(st_key):
    return pd.read_csv(ROOT / "cache" / f"{st_key}_hourly.csv", index_col="ts", parse_dates=True)


@st.cache_data(show_spinner=False)
def forecast(st_key):
    return pd.read_csv(ROOT / "cache" / f"{st_key}_forecast.csv", index_col="origin", parse_dates=True)


@st.cache_data(show_spinner=False)
def raw_pm(st_key):
    """Hourly raw / cleaned / flag PM2.5 from the committed cache (so the app runs from a fresh clone, no raw CSVs needed)."""
    d = pd.read_csv(ROOT / "cache" / f"{st_key}_pm25_trust.csv", index_col="ts", parse_dates=True)
    return d["raw"], d["clean"], d["flag"].fillna("")


@st.cache_resource(show_spinner=False)
def baselines(st_key):
    return Baselines(hourly(st_key))


def pill(text, color):
    return f"<span class='pill' style='background:{color}'>{text}</span>"


# ------------------------------------------------------------------ header + controls
st.markdown("# AeroTrace")
st.caption("Hyderabad air-quality intelligence: trust the data, explain the pollution, forecast six hours, test assumptions.")
st.markdown("<div class='warn'><b>Historical replay.</b> This dashboard replays real TSPCB 15-minute station data from 2024-25 "
            "(OpenCity). It is not live monitoring. Source outputs are evidence scores, not measured contributions.</div>", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1.2, 1, 1])
key = c1.selectbox("Station", list(STATIONS), format_func=lambda k: STATIONS[k])
hr, fc = hourly(key), forecast(key)


def notable(fc_, n=6):
    """Highest sustained (3 h mean) observed PM2.5 episodes in the test period, at least 36 h apart, whose starting hour
    has a valid PM2.5 reading and enough other measurements to be explained."""
    m = fc_["actual"].rolling(3, min_periods=2).mean().dropna().sort_values(ascending=False)
    support = [c for c in ("pm10", "no2", "co", "so2", "ws", "rh") if c in hr]
    picked = []
    for ts, v in m.items():
        o = ts - pd.Timedelta(hours=6)
        if o not in hr.index or pd.isna(hr.at[o, "pm25"]) or hr.loc[o, support].notna().sum() < 4:
            continue
        if all(abs((ts - p_).total_seconds()) > 36 * 3600 for p_, _ in picked):
            picked.append((ts, v))
        if len(picked) == n:
            break
    return [ts - pd.Timedelta(hours=6) for ts, _ in picked]


eps = notable(fc) if len(fc) else []


def _jump():
    ts = st.session_state.get("episode")
    if ts is not None:
        st.session_state["day"], st.session_state["hour"] = ts.date(), int(ts.hour)


if eps:
    st.selectbox("Jump to a notable pollution episode (Jul-Dec 2025)", eps, index=None, key="episode", on_change=_jump,
                 placeholder="Choose an episode, or pick any date and hour below",
                 format_func=lambda ts: f"{ts:%d %b %Y %H:%M}: highest sustained PM2.5 hours")
default = eps[0] if eps else hr["pm25"].idxmax()
day = c2.date_input("Replay date", value=default.date(), min_value=hr.index.min().date(), max_value=hr.index.max().date(), key="day")
hour = c3.slider("Hour (IST)", 0, 23, int(default.hour), key="hour")
t = pd.Timestamp(day) + pd.Timedelta(hours=hour)
if t not in hr.index:
    st.error("No data for that hour."); st.stop()
row = hr.loc[t]
pm_now = None if pd.isna(row.get("pm25")) else float(row["pm25"])
frow = fc.loc[t] if t in fc.index else None
pm_fc = None if frow is None or pd.isna(frow["pred_rf"]) else float(frow["pred_rf"])
pers = None if frow is None or pd.isna(frow["persistence"]) else float(frow["persistence"])
actual6 = None if frow is None or pd.isna(frow["actual"]) else float(frow["actual"])
evs = rank(assess(baselines(key), t, STATIONS[key], industrial_context=(key == "bollaram")))

q = json.load(open(ROOT / "cache" / "quality.json"))[key]["pm25"]
qnote = f"{q['passed_%']}% of this station's PM2.5 readings passed the gate; {q['missing']:,} missing, {q['stuck']:,} stuck-suspect, {q['spike']:,} spike-suspect"

tab_now, tab_trust, tab_src, tab_map, tab_fc, tab_wi, tab_adv = st.tabs(["Now", "1 · Data trust", "2 · Sources", "3 · Hotspots", "4 · Forecast & alerts", "5 · What-if", "6 · Advice"])

# ------------------------------------------------------------------ now
with tab_now:
    a, b, c = st.columns(3)
    cat = adv.band(pm_now)
    a.markdown(f"<div class='card'><div class='sub'>PM2.5 now · {t:%d %b %Y %H:%M}</div><div class='kpi'>{'n/a' if pm_now is None else f'{pm_now:.0f}'} <span class='sub'>µg/m³</span></div>{pill(cat, CAT_COL[cat])}</div>", unsafe_allow_html=True)
    catf = adv.band(pm_fc)
    b.markdown(f"<div class='card'><div class='sub'>Forecast for {(t + pd.Timedelta(hours=6)):%H:%M} (6 h ahead)</div><div class='kpi'>{'n/a' if pm_fc is None else f'{pm_fc:.0f}'} <span class='sub'>µg/m³</span></div>{pill(catf, CAT_COL[catf])}"
               f"<div class='sub'>{'Observed later: ' + format(actual6, '.0f') if actual6 is not None else 'Forecasts exist for the Jul-Dec 2025 test period only'}</div></div>", unsafe_allow_html=True)
    top = [e for e in evs if e.level != "Insufficient"]
    c.markdown(f"<div class='card'><div class='sub'>Strongest source evidence</div><div class='kpi' style='font-size:1.25rem'>{LABEL[top[0].source] if top else 'Insufficient data'}</div>"
               f"{pill(top[0].level + ' evidence', STATUS_COL[top[0].level]) if top else ''}<div class='sub'>a hypothesis, not a confirmed source</div></div>", unsafe_allow_html=True)
    st.caption("PM2.5 category uses CPCB breakpoints applied to the hourly value, so it is indicative only (official AQI uses 24-hour averages).")
    win = hr.loc[t - pd.Timedelta(days=3): t + pd.Timedelta(days=1), "pm25"]
    fig = go.Figure(go.Scatter(x=win.index, y=win.values, mode="lines", line=dict(color="#0f766e", width=2), name="PM2.5 (quality-gated)"))
    fig.add_vline(x=t, line_dash="dot", line_color="#78716c")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="µg/m³", plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ data trust
with tab_trust:
    st.markdown("**Every reading passes a quality gate before analysis. Raw values are never altered; suspect readings are flagged with a reason and excluded from the cleaned copy.**")
    raw, clean, flag = raw_pm(key)
    _rows = []
    for _k in STATIONS:
        _r, _c, _f = raw_pm(_k); _b = _f.isin(["stuck", "spike", "range", "consistency"])
        _rows.append({"station": STATIONS[_k], "hours a naive alert reads 'Severe' (>250)": int((_r > 250).sum()), "of those, flagged suspect by the gate": int(((_r > 250) & _b).sum()),
                      "hours reading 'Poor or worse' (>=120)": int((_r >= 120).sum()), "of those, flagged suspect": int(((_r >= 120) & _b).sum())})
    _t = pd.DataFrame(_rows).set_index("station")
    st.markdown(f"<div class='card'><div class='sub'>Without a quality gate, raw readings would trigger false alarms (hourly PM2.5, 2024-25, all stations)</div>"
                f"<div class='kpi'>{int(_t.iloc[:, 0].sum())} <span class='sub'>'Severe' hours from raw data; the gate flags {int(_t.iloc[:, 1].sum())} as suspect sensor readings</span></div>"
                f"<div class='sub'>Flagged means suspect (stuck or spiking sensor), not proven faulty. The unflagged remainder is not verified as real either.</div></div>", unsafe_allow_html=True)
    st.dataframe(_t, width="stretch")
    hard = flag.isin(["stuck", "spike", "range", "consistency"])
    top_days = hard.groupby(hard.index.normalize()).sum().sort_values(ascending=False)
    top_days = [d_ for d_, n_ in top_days.items() if n_ > 0][:6]
    center = t
    if top_days:
        pick = st.selectbox("Show where the gate acted (days with the most flagged PM2.5 readings)", top_days,
                            format_func=lambda d_: f"{d_:%d %b %Y}: {int(hard[hard.index.normalize() == d_].sum())} suspect hourly readings")
        center = pick + pd.Timedelta(hours=12)
    w = slice(center - pd.Timedelta(days=4), center + pd.Timedelta(days=4))
    r_, c_, f_ = raw.loc[w], clean.loc[w], flag.loc[w]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r_.index, y=r_.values, mode="lines", line=dict(color="#a8a29e", width=1.5), name="raw (untouched)"))
    fig.add_trace(go.Scatter(x=c_.index, y=c_.values, mode="lines", line=dict(color="#0f766e", width=2), name="cleaned for analysis"))
    bad = r_[f_.isin(["stuck", "spike", "range", "consistency"])]
    fig.add_trace(go.Scatter(x=bad.index, y=bad.values, mode="markers", marker=dict(color="#dc2626", size=6), name="flagged suspect"))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="PM2.5 µg/m³", plot_bgcolor="white", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    qa = json.load(open(ROOT / "cache" / "quality.json"))[key]
    tbl = pd.DataFrame(qa).T[["missing", "range", "stuck", "spike", "consistency", "passed_%"]]
    st.dataframe(tbl, width="stretch")
    st.caption("Flags are 'suspect', not proof of instrument failure. Retrospective counts shown; forecasting uses a causal version that looks only at past data.")
    if key == "sanathnagar":
        st.info("Sanathnagar PM2.5 sat on flat plateaus (887, 591, 493 µg/m³ for many hours). The gate flags them so they cannot silently feed the model.")

# ------------------------------------------------------------------ sources
with tab_src:
    st.markdown("**Candidate sources ranked by evidence. Scores run 0 to 1. The 'share of evidence' splits the evidence among candidate sources and is indicative only: it is NOT a percentage of PM2.5 mass. Mass apportionment needs chemical speciation we do not have.**")
    for e in evs:
        with st.container():
            st.markdown(f"<div class='card'><b>{LABEL[e.source]}</b> &nbsp;{pill(e.level, STATUS_COL[e.level])} "
                        f"<span class='sub'>evidence score {e.score:.2f} · evidence completeness {e.completeness:.0%}"
                        + (f" · share of evidence among candidates (indicative): {e.share:.0%}" if e.share is not None else "") + "</span></div>", unsafe_allow_html=True)
            l, m, r = st.columns(3)
            l.markdown("**Supporting**\n\n" + ("\n".join(f"- {x}" for x in e.supporting) or "- none"))
            m.markdown("**Against / unavailable**\n\n" + ("\n".join(f"- {x}" for x in e.contradicting) or "- nothing contradicts") +
                       ("\n\n*Could not evaluate:* " + ", ".join(e.unavailable) if e.unavailable else ""))
            r.markdown("**Alternative explanations**\n\n" + "\n".join(f"- {x}" for x in e.alternatives) + "\n\n**Missing evidence**\n\n" + "\n".join(f"- {x}" for x in e.missing_evidence))
    if baselines(key).hot_sector is None:
        st.caption("No wind sector shows higher SO2 at this station, so wind direction gives no industrial signature here.")

# ------------------------------------------------------------------ hotspots
COORDS = {"bollaram": (17.543, 78.356), "sanathnagar": (17.456, 78.439), "ecil_kapra": (17.470, 78.574)}   # approximate, for display only
with tab_map:
    st.markdown("**Is the episode local or regional?** Each station is compared with its own usual PM2.5 for this hour. One elevated station suggests a local source; two or more suggest a regional cause such as weather. Suggestive, not conclusive.")
    rat = {k: baselines(k).ratio("pm25", t) for k in STATIONS}
    cl = spatial.classify(rat)
    msg = {"local": "LOCAL episode: only " + ", ".join(STATIONS[k] for k in cl["elevated"]) + " is elevated.",
           "regional": "REGIONAL episode: " + ", ".join(STATIONS[k] for k in cl["elevated"]) + " are elevated together.",
           "none": "No station is clearly above its usual level at this hour.", "unknown": "Not enough valid stations at this hour."}[cl["kind"]]
    st.markdown(f"<div class='card'><b>{msg}</b><div class='sub'>Elevated = PM2.5 at least 1.5x the station's usual value for the hour. Stations with a valid reading: {len(cl['valid_stations'])} of 3.</div></div>", unsafe_allow_html=True)
    ks = list(STATIONS)
    fig = go.Figure(go.Scatter(x=[COORDS[k][1] for k in ks], y=[COORDS[k][0] for k in ks], mode="markers+text",
                    marker=dict(size=[44 if (rat[k] is not None and rat[k] >= 1.5) else 28 for k in ks],
                                color=["#b91c1c" if (rat[k] is not None and rat[k] >= 1.5) else ("#a8a29e" if rat[k] is None else "#0f766e") for k in ks]),
                    text=[f"<b>{STATIONS[k].split(' ')[0]}</b><br>{'no valid reading' if rat[k] is None else format(rat[k], '.1f') + 'x usual'}" for k in ks],
                    textposition="top center", hoverinfo="text"))
    fig.update_xaxes(title="longitude (approx.)", range=[78.30, 78.62], showgrid=True, gridcolor="#eee")
    fig.update_yaxes(title="latitude (approx.)", range=[17.41, 17.60], showgrid=True, gridcolor="#eee", scaleanchor="x", scaleratio=1.0)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    st.caption("Marker positions are approximate and for display only (the data files carry no coordinates). Three stations cannot support a pollution map, so no values are interpolated between them. "
               "Across 2024-25, of the hours with at least one elevated station, about 61% were local (one station) and 39% regional (two or more), see results_validation.txt.")

# ------------------------------------------------------------------ forecast
with tab_fc:
    st.markdown("**6-hour-ahead PM2.5 · chronological test, Jul-Dec 2025 · trained only on earlier data**")
    sub = fc.loc[t - pd.Timedelta(days=5): t + pd.Timedelta(days=5)]
    if len(sub):
        x = sub.index + pd.Timedelta(hours=6)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=sub["actual"], mode="lines", name="observed", line=dict(color="#1c1917", width=2)))
        fig.add_trace(go.Scatter(x=x, y=sub["pred_rf"], mode="lines", name="model forecast", line=dict(color="#0f766e", width=2)))
        fig.add_trace(go.Scatter(x=x, y=sub["persistence"], mode="lines", name="persistence baseline", line=dict(color="#a8a29e", dash="dot")))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="µg/m³", plot_bgcolor="white", legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Pick a date between July and December 2025 to see forecast vs observed.")
    res = json.load(open(ROOT / "results_forecast.json"))
    rows = []
    for s_, v in res.items():
        m = v["metrics"]; best = min(m["persistence"]["MAE"], m["same_hour_yesterday"]["MAE"])
        rows.append({"station": STATIONS[s_], "strongest baseline MAE": round(best, 2), "Random Forest MAE": round(m["random_forest"]["MAE"], 2),
                     "RF gain vs strongest baseline %": round(100 * (1 - m["random_forest"]["MAE"] / best), 1),
                     "HistGB MAE": round(m["hist_gb"]["MAE"], 2), "HistGB gain %": round(100 * (1 - m["hist_gb"]["MAE"] / best), 1), "test rows": v["test_rows"]})
    st.dataframe(pd.DataFrame(rows).set_index("station"), width="stretch")
    st.caption("MAE in µg/m³ on identical rows. Gains are against the STRONGER of persistence and same-hour-yesterday; both models are shown, none picked after the fact. "
               "Scored against quality-gated PM2.5 (sensor-fault readings excluded); scoring against raw readings changes MAE by under 0.5 µg/m³. One test window, no confidence intervals.")
    st.markdown("**Alerts: will PM2.5 be 60 µg/m³ or more in 6 hours (CPCB 'Moderate or worse', indicative)?**")
    al = json.load(open(ROOT / "results_alerts.json")); arows = []
    for s_, v in al.items():
        for lab, key_ in v.items():
            if isinstance(key_, dict):
                nm = lab.replace("same_hour_yesterday", "same hour yesterday").replace("model", "Random Forest").replace("@", " alert at >= ")
                arows.append({"station": STATIONS[s_], "method": nm, "precision": key_["precision"], "recall": key_["recall"], "F1": key_["F1"], "alerts fired": key_["alerts"], "test events": v["test_events"]})
    st.dataframe(pd.DataFrame(arows).set_index("station"), width="stretch")
    st.caption("Every method is shown at the plain 60 µg/m³ cutoff AND at a threshold tuned the same way on a separate validation window (Oct-Dec 2024), so the comparison is fair. "
               "The tuned Bollaram model fires 532 alerts for 336 events: about 45% of its alerts are false alarms. ECIL Kapra has only 24 test events, so no alert claim is made there. "
               "Random Forest MAE gain vs the strongest baseline, 90% day-block bootstrap interval: Bollaram 15.8% (11.3 to 20.0), Sanathnagar 11.0% (4.5 to 16.6), ECIL Kapra 7.9% (0.6 to 13.9).")
    st.markdown("**Try the trade-off:** choose the forecast level at which an alert fires.")
    thr = st.slider("Alert when forecast PM2.5 is at least (µg/m³)", 30, 80, 45, 5)
    ev_ = fc["actual"] >= 60
    rows2 = []
    for lab, col in (("Random Forest", "pred_rf"), ("same hour yesterday", "same_hour_yesterday"), ("persistence", "persistence")):
        al_ = fc[col] >= thr; tp = int((ev_ & al_).sum())
        rows2.append({"method": lab, "alerts fired": int(al_.sum()), "real events caught": tp, "precision": round(tp / max(int(al_.sum()), 1), 2), "recall": round(tp / max(int(ev_.sum()), 1), 2)})
    st.dataframe(pd.DataFrame(rows2).set_index("method"), width="stretch")
    st.caption(f"{STATIONS[key]}, Jul-Dec 2025: {int(ev_.sum())} hours where PM2.5 reached 60 µg/m³ or more 6 hours after the forecast. Lower thresholds catch more events and raise more false alarms.")

# ------------------------------------------------------------------ what-if
with tab_wi:
    st.markdown("**What-if analysis · assumption-based, not a prediction of a real intervention**")
    a, b, c = st.columns(3)
    tr = a.slider("Reduce traffic-linked tracers (NO, NO2, CO) by %", 0, 50, 20)
    ind = b.slider("Reduce industrial tracers (SO2, VOCs) by %", 0, 50, 10)
    span = c.selectbox("Period to evaluate", ["The selected day", "The 7 days before and including the selected day", "The 30 days before and including the selected day"], index=2)
    n = {"The selected day": 24, "The 7 days before and including the selected day": 7 * 24, "The 30 days before and including the selected day": 30 * 24}[span]
    window = hr.index[(hr.index <= t + pd.Timedelta(hours=23 - t.hour)) & (hr.index > t + pd.Timedelta(hours=23 - t.hour) - pd.Timedelta(hours=n))]
    red = {k: v / 100 for k, v in (("traffic", tr), ("industrial", ind)) if v > 0}
    if not red:
        st.info("Move a slider to define a scenario.")
    else:
        sc = impactlab.estimate(hr, window, red)
        if np.isnan(sc.mean_change):
            st.warning("Not enough data to estimate for this station: " + sc.caveats[-1])
        else:
            m1, m2, m3 = st.columns(3)
            m1.markdown(f"<div class='card'><div class='sub'>Average PM2.5 in period</div><div class='kpi'>{sc.mean_pm25_before:.1f}</div></div>", unsafe_allow_html=True)
            m2.markdown(f"<div class='card'><div class='sub'>Associated change under the assumption</div><div class='kpi'>{sc.mean_change:+.1f} µg/m³</div><div class='sub'>90% range {sc.low:+.1f} to {sc.high:+.1f}</div></div>", unsafe_allow_html=True)
            m3.markdown(f"<div class='card'><div class='sub'>Model explains</div><div class='kpi'>{sc.r2:.0%}</div><div class='sub'>of PM2.5 variation at this station</div></div>", unsafe_allow_html=True)
        if sc.r2 < 0.3:
            st.warning(f"Inconclusive: tracers explain only {sc.r2:.0%} of PM2.5 variation here, so this number should not be read as a policy effect. Over the full 2024-25 history R² is 0.29 (Bollaram), 0.08 (Sanathnagar), 0.04 (ECIL Kapra).")
        st.markdown("**Assumptions and limits**\n\n" + "\n".join(f"- {x}" for x in sc.caveats))

# ------------------------------------------------------------------ advice
with tab_adv:
    st.markdown("**Recommendations are written from computed facts only.** Every number comes from the analysis above; a local LLM may only rephrase, and its text is rejected if it contains any number not in the facts.")
    facts = adv.build_facts(STATIONS[key], f"{t:%Y-%m-%d %H:%M} IST (historical replay)", pm_now, pm_fc, pers, evs, qnote)
    tmpl = adv.template_advice(facts)
    use = st.checkbox("Rephrase with local LLM (Ollama)")
    out, used = (tmpl, False)
    if use:
        model = st.text_input("Ollama model", "qwen2.5:7b")
        out, used = adv.llm_advice(facts, tmpl, model=model)
        st.caption("LLM text accepted: every number verified against the facts." if used else "LLM unavailable or ungrounded; showing the verified template text.")
    st.markdown(f"<div class='card'><b>Citizens</b><br>{out['citizen']}</div><div class='card'><b>Authorities</b><br>{out['authority']}</div>", unsafe_allow_html=True)
    with st.expander("Facts supplied to the writer"):
        st.json(facts)

st.divider()
st.caption("AeroTrace · built with AI-assisted development · data: CPCB/TSPCB via OpenCity (credit: Vivek Mathew), 2024-25 · AI NextGen Hackathon 2026 · evidence scores are hypotheses, forecasts are 6 h only, what-if estimates are associations.")
