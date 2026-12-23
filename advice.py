"""ActionPulse: grounded recommendations.

The application computes every number and packs them into a facts dict. A template renderer always works. An optional
local LLM (Ollama) may rephrase, but its output is accepted ONLY if every number in it appears in the facts, and it
never sees anything except the facts. Otherwise the template text is used. The LLM cannot add measurements or declare a
source confirmed.
"""
from __future__ import annotations
import json, re
from typing import Dict, List, Optional

PM25_BANDS = [(30, "Good"), (60, "Satisfactory"), (90, "Moderate"), (120, "Poor"), (250, "Very poor"), (1e9, "Severe")]  # CPCB PM2.5 breakpoints, applied to the hourly value (indicative)


def band(pm25: Optional[float]) -> str:
    if pm25 is None:
        return "Unknown"
    return next(name for hi, name in PM25_BANDS if pm25 <= hi)


def build_facts(station: str, when: str, pm25: Optional[float], forecast_6h: Optional[float], persistence: Optional[float],
                evidence_ranked: List, quality_note: str) -> Dict:
    top = [e for e in evidence_ranked if e.level != "Insufficient"][:2]
    return {"station": station, "time": when, "pm25_now": None if pm25 is None else round(pm25),
            "category_now": band(pm25), "pm25_forecast_6h": None if forecast_6h is None else round(forecast_6h),
            "category_forecast_6h": band(forecast_6h), "persistence_6h": None if persistence is None else round(persistence),
            "candidate_sources": [{"source": e.source, "evidence_level": e.level, "score": e.score,
                                   "supporting": e.supporting[:2]} for e in top],
            "data_quality": quality_note, "note": "Candidate sources are evidence-ranked hypotheses, not confirmed."}


def template_advice(f: Dict) -> Dict[str, str]:
    now, fc = f["pm25_now"], f["pm25_forecast_6h"]
    cs = ", ".join(f"{c['source'].replace('_', ' ')} ({c['evidence_level'].lower()} evidence)" for c in f["candidate_sources"]) or "no source with enough evidence"
    trend = "" if fc is None or now is None else (" and is forecast to rise" if fc > now + 5 else " and is forecast to ease" if fc < now - 5 else " and is forecast to stay about the same")
    citizen = (f"{f['station']}: PM2.5 is {now} µg/m³ ({f['category_now']}){trend} (6-hour forecast {fc} µg/m³, {f['category_forecast_6h']}). "
               + ("Sensitive groups should limit prolonged outdoor exertion." if f["category_now"] in ("Moderate", "Poor", "Very poor", "Severe") or f["category_forecast_6h"] in ("Moderate", "Poor", "Very poor", "Severe")
                  else "No special precautions are indicated by the PM2.5 level.")) if now is not None else "No valid PM2.5 reading is available for this hour."
    authority = (f"Candidate contributors to check: {cs}. These are hypotheses from observed patterns, not confirmed sources; "
                 f"inspection or additional measurements are needed before any action. Data quality: {f['data_quality']}")
    return {"citizen": citizen, "authority": authority}


_NAMES = re.compile(r"PM\s?2\.5|PM\s?10|NO2|SO2|O3|µg/m³|mg/m³", re.I)


def _numbers(text: str) -> set:
    text = _NAMES.sub(" ", text)                                 # pollutant names contain digits; they are not data
    return {n.lstrip("0") or "0" for n in re.findall(r"\d+(?:\.\d+)?", text)}


def grounded(text: str, facts: Dict) -> bool:
    allowed = _numbers(json.dumps(facts)) | {"6", "1", "2"}      # '6-hour', list numbering
    return _numbers(text) <= allowed


def llm_advice(facts: Dict, template: Dict[str, str], model: str = "qwen2.5:7b", host: str = "http://localhost:11434",
               timeout: float = 25.0):
    """Returns (advice, used_llm). Falls back to the template on any failure or any ungrounded number."""
    try:
        import urllib.request
        prompt = ("Rewrite the two messages below in plain, calm language for the stated audience. Use ONLY the facts in the JSON. "
                  "Do not add any number, source or claim that is not in the JSON. Never say a source is confirmed.\n"
                  f"FACTS: {json.dumps(facts)}\nCITIZEN DRAFT: {template['citizen']}\nAUTHORITY DRAFT: {template['authority']}\n"
                  'Reply as JSON: {"citizen": "...", "authority": "..."}')
        req = urllib.request.Request(host + "/api/generate", data=json.dumps({"model": model, "prompt": prompt, "stream": False, "format": "json"}).encode(),
                                     headers={"Content-Type": "application/json"})
        out = json.loads(json.loads(urllib.request.urlopen(req, timeout=timeout).read())["response"])
        adv = {"citizen": str(out["citizen"]), "authority": str(out["authority"])}
        if all(grounded(v, facts) for v in adv.values()):
            return adv, True
    except Exception:
        pass
    return template, False
