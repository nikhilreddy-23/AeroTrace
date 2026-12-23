"""python run_quality_report.py  -> per-station quality gate summary (synthetic: no, real TSPCB data)."""
import pandas as pd
from aerotrace.io import load_station
from aerotrace.quality import gate, report, recurring_gaps, night_solar_offset
pd.set_option("display.width", 200)
for n in ("bollaram", "ecil_kapra", "sanathnagar"):
    d = load_station(f"data/raw/{n}.csv")
    flags, clean = gate(d)
    print(f"\n=== {n}: {len(d)} rows")
    print(report(d, flags).loc[[c for c in ("pm25", "pm10", "no2", "so2", "co", "ws", "bp") if c in flags.columns]].to_string())
    print(" recurring empty NO2 slots:", recurring_gaps(d, "no2"), "| night solar median:", night_solar_offset(d))
