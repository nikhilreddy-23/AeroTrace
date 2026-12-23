"""Load a TSPCB 15-minute station CSV. Raw values are never altered; the original timestamp string is kept.

Timezone: files label timestamps '+0000' but the values are local IST (verified by solar-position test on Bollaram,
see analysis notes). We keep `ts_raw` and add `ts` = naive IST local time.
"""
from __future__ import annotations
import pandas as pd

RENAME = {"PM2.5 (µg/m³)": "pm25", "PM10 (µg/m³)": "pm10", "NO (µg/m³)": "no", "NO2 (µg/m³)": "no2", "NOx (ppb)": "nox",
          "NH3 (µg/m³)": "nh3", "SO2 (µg/m³)": "so2", "CO (mg/m³)": "co", "Ozone (µg/m³)": "o3", "Benzene (µg/m³)": "benzene",
          "Toluene (µg/m³)": "toluene", "Xylene (µg/m³)": "xylene", "AT (°C)": "temp", "RH (%)": "rh", "WS (m/s)": "ws",
          "WD (deg)": "wd", "SR (W/mt2)": "sr", "BP (mmHg)": "bp", "TOT-RF (mm)": "rain_total"}
POLLUTANTS = ["pm25", "pm10", "no", "no2", "nox", "nh3", "so2", "co", "o3", "benzene", "toluene", "xylene"]
WEATHER = ["temp", "rh", "ws", "wd", "sr", "bp"]


def load_station(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["Timestamp"].notna()].copy()                       # drops the stray '2025' join line
    df["ts_raw"] = df["Timestamp"]
    df["ts"] = pd.to_datetime(df["Timestamp"]).dt.tz_localize(None)
    df = df.rename(columns=RENAME)
    keep = ["ts_raw", "ts"] + [c for c in RENAME.values() if c in df.columns]
    return df[keep].sort_values("ts").set_index("ts", drop=False).rename_axis(None)
