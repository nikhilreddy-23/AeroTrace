# AeroTrace: trustworthy air-quality intelligence for Hyderabad

AI NextGen Hackathon 2026 prototype. Real TSPCB 15-minute station data (OpenCity, 2024-25) for **Bollaram, ECIL Kapra and
Sanathnagar**. This is a **historical replay, not live monitoring**. Built with AI-assisted development.

Five connected parts, one dashboard:

| Part | Module | What it does |
|---|---|---|
| Data trust | `aerotrace/quality.py` | Flags missing, out-of-range, stuck, high-plateau, spike and PM2.5>PM10 readings. Raw values are never changed; suspect readings are excluded from a cleaned copy and every flag has a reason. A causal mode uses only past data (needed for forecasting and live use) |
| Sources | `aerotrace/sourcelens.py` | Ranks candidate sources (traffic, dust, industrial/combustion, burning) by **relative evidence score** (0 to 1), not percent contribution. Each shows supporting, contradicting, unavailable and missing evidence plus alternative explanations. Indicators compare a station with its own recent same-hour baseline |
| Forecast | `aerotrace/forecast.py` | PM2.5 six hours ahead, leakage-safe, chronological split, compared with persistence and same-hour-yesterday |
| What-if | `aerotrace/impactlab.py` | Assumption-based sensitivity (ridge regression, 200 bootstrap refits). Reports an associated change with a 90% range and the model's R2. Not a prediction of a real intervention |
| Advice | `aerotrace/advice.py` | Citizen and authority messages built from computed facts. An optional local LLM (Ollama) may rephrase, but its text is rejected if it contains any number that is not in the facts |

## Run
```
pip install -r requirements.txt
# put the three OpenCity CSVs in data/raw/ as bollaram.csv, ecil_kapra.csv, sanathnagar.csv
python -m pytest -q tests          # 31 tests
python run_quality_report.py       # gate summary per station
python run_forecast.py             # writes results_forecast.json
streamlit run app.py               # works from a fresh clone: uses the committed cache/ (no raw CSVs needed)
# optional, to regenerate everything from the raw CSVs: python run_forecast.py; python build_cache.py; python run_alerts.py > results_alerts.txt; python run_validation.py > results_validation.txt; python run_uncertainty.py > results_uncertainty.txt
```
Data: Hyderabad TSPCB station files "hyd-<station>-tspcb-2024-25.csv" from the OpenCity catalogue
(https://data.opencity.in/dataset/hyderabad-hourly-air-quality-reports), source airquality.cpcb.gov.in, credit Vivek Mathew. The 2017-2023 resource pages of this dataset state "Public Domain"; the pages I could read did not state a licence for the 2024-25 files, so `cache/` (hourly derived values) is shared on that assumption with attribution. Verify the 2024-25 licence before redistributing the raw CSVs.

## Data facts verified on the files
* Each file has one stray "2025" line at the 2024/2025 join (dropped). Bollaram and ECIL Kapra have 70,176 rows; Sanathnagar 68,071 with gaps; no PM10 or NH3 there.
* Timestamps are labelled +0000 but are local IST (Bollaram solar radiation correlates 0.845 with computed sun elevation read as IST, -0.03 read as UTC). The raw string is kept.
* Bollaram PM values update once per hour (at the :45 slot). ECIL Kapra PM2.5 is almost flat. Sanathnagar PM2.5 has long stuck plateaus (887, 591, 493 µg/m3).
* Bollaram NO2 is empty every day 11:30-12:00 (cause unknown). A first-pass claim that NO2 "spikes" at 11:00 was wrong: it came from 74 extreme readings, the median is normal.
* No wind sector carries higher SO2 at any station, so wind direction gives no industrial signature here.

## Headline findings
* **A quality gate matters.** Without it, Sanathnagar's raw data would read 'Severe' (above 250 µg/m3) for 278 hours; the gate flags 235 of them as stuck or spiking sensor readings. (Flagged = suspect, not proven faulty; the other 43 are unverified.)
* **Most episodes are local.** Of the hours when at least one station was 1.5x above its own usual PM2.5, 61% involved a single station and 39% two or more (`results_validation.txt`).
* **Alerts (PM2.5 >= 60 in 6 h)**, threshold chosen on Oct-Dec 2024, scored once on Jul-Dec 2025: Bollaram F1 0.68 (precision 0.55, recall 0.88) vs 0.62 for same-hour-yesterday, whose threshold was tuned the same way; Sanathnagar F1 0.69 vs 0.68 (a tie). The Bollaram model fires 532 alerts for 336 events, so about 45% of alerts are false alarms. At the plain 60 cutoff Bollaram's model was precise (0.84) but missed most events (recall 0.32). ECIL Kapra has only 24 test events, so no alert claim is made there.

*Independence note:* the corroboration rule and the local/regional classifier both use the same 1.5x cross-station test, so they are not independent checks. Effect on the split is small (local hours 2,567 before release, 2,562 after; about 61% / 39% either way).

## Forecast results (6 h ahead, MAE in µg/m3, test = 1 Jul-31 Dec 2025, identical rows for all methods)
| Station | Persistence | Same hour yesterday | HistGB | Random Forest | RF gain vs strongest baseline | HistGB gain |
|---|---|---|---|---|---|---|
| Bollaram | 10.46 | **9.54** | 8.20 | 8.03 | 15.8% | 14.0% |
| Sanathnagar | 13.71 | **11.63** | 11.65 | 10.35 | 11.0% | -0.2% |
| ECIL Kapra | **4.20** | 4.94 | 3.98 | 3.87 | 7.9% | 5.4% |

Gains are against the stronger baseline (bold). Both models are reported; neither was picked after seeing test results. Against persistence alone the gains are larger (Bollaram 23%, Sanathnagar 25%), but persistence is not the strongest baseline here. Scoring against raw readings instead of gated ones changes MAE by under 0.5 µg/m3.

Bollaram's HistGB beats persistence in every test month. Sanathnagar's RMSE (22.8 Random Forest, 24.9 HistGB) is still far above its MAE, so some
large misses remain. ECIL Kapra's PM2.5 is nearly flat and HistGB is worse than persistence in three months (Sep, Oct, Nov), so its gain is
not meaningful. The forecasting inputs and the targets both come from the causal quality gate, so scores are against
gate-cleaned PM2.5 (readings the gate marks as sensor faults are excluded).

## Validation on known events (SourceLens, `run_alerts.py`, `run_validation.py`)
Burning-evidence score on Diwali evenings was higher than on control evenings at 5 of 6 station-years (`results_validation.txt`; not at Bollaram 2025). At Bhogi dawns (13/14 Jan, 03:00-08:00, `results_alerts.txt`) it was higher at 2 of 5 station-years (Bollaram 2025, Sanathnagar 2024; Bollaram 2024 had too little valid data). That is directionally encouraging on Diwali and not validated. PM2.5 feeds the score, and at Bollaram 2024 CO, the burning tracer, was below its control level, so the score may be detecting evening PM2.5 peaks, not burning. Fireworks are not a source category.

**Is the burning score just a PM2.5 detector? Partly.** On ordinary evenings its Spearman correlation with the PM2.5 ratio is 0.60 (Bollaram), 0.46 (Sanathnagar) and 0.62 (ECIL Kapra). Against ordinary evenings with PM2.5 within ±25% (`results_uncertainty.txt`), Diwali hours still scored higher at Bollaram (0.51 vs 0.42) and Sanathnagar (0.59 vs 0.43) but lower at ECIL Kapra (0.31 vs 0.37). (n = 13, 11 and 15 hours from two Diwali nights per station; the hours are autocorrelated, so treat these differences as anecdotal.) So the 5-of-6 result is not evidence that the score finds burning beyond what PM2.5 alone shows; fireworks are also not a source category. Read the score as a hypothesis, not a detection.

## Limits (read before quoting anything)
* **A bug we found and fixed:** the causal spike rule first deleted the opening hours of a real event, Sanathnagar's Diwali 2025 firework peak (240, 504, 649 µg/m3 on 20 Oct evening) while the other stations were also elevated. `aerotrace/pipeline.py` now keeps a flagged spike when another station was at least 1.5x its usual level in the same or previous hour (23 Sanathnagar and 7 ECIL Kapra hours released; the pass repeats until nothing new is released, so two stations spiking together are both kept, in any order, while two lone spikes never corroborate each other). This lowered Sanathnagar's gains; earlier numbers were flattered by the deleted peaks. The rule can still drop a lone real spike: 72 Sanathnagar and 3 ECIL Kapra hours stay flagged, 25 and 3 of them followed by 3 h above 60 µg/m3.
* Evidence "shares" split evidence among candidate sources; they are not percentages of PM2.5 mass.
* Station positions on the hotspot view are approximate; the data files carry no coordinates.
* One test window and one split. Day-block bootstrap (2,000 resamples, `results_uncertainty.txt`) of the Random Forest gain vs the strongest baseline: Bollaram 15.8% (90% interval 11.3 to 20.0), Sanathnagar 11.0% (4.5 to 16.6), ECIL Kapra 7.9% (0.6 to 13.9; barely above zero). Six hours is the headline horizon because skill fades with distance at Bollaram and Sanathnagar (ECIL Kapra's gain does not fade, because its persistence baseline degrades faster than the model) (Random Forest MAE gain vs the strongest baseline, `results_forecast_12h.json`, `results_forecast_24h.json`): 12 h +10.1% Bollaram, +7.3% Sanathnagar, +13.6% ECIL Kapra; 24 h -3.6%, -4.8% and +9.8%. At 24 h persistence and same-hour-yesterday are the same forecast. So the model loses to the baseline at 24 h at two of three stations.
* Source scores are hypotheses from observed patterns. They were checked on synthetic injected cases and for face validity, not against known real sources. There are no facility locations, traffic counts or satellite fire data.
* **What-if is inconclusive.** On the full 2024-25 history a 20% cut in traffic tracers implies -0.7 (Bollaram), -1.3 (Sanathnagar) and -0.2 (ECIL Kapra) µg/m3, but the tracers explain only 29%, 8% and 4% of PM2.5 variation (R2). We therefore make no policy-effect claim; the finding is that these tracers cannot support one. The tab is a labelled sensitivity analysis.
* Quality-gate thresholds were set by inspecting data quality, not forecast scores; they are not validated on other networks.
* Whether a PM value describes the previous or current hour is unconfirmed.
* PM2.5 categories use CPCB breakpoints on hourly values, so they are indicative only.
