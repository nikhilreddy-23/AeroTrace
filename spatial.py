"""Local vs regional episodes. A station is 'elevated' when its PM2.5 is >= `k` times its own usual value for that hour.
One elevated station = local episode (a nearby source is more plausible); two or more = regional episode (weather or a
widespread source is more plausible). Suggestive, not conclusive. Only stations with a valid reading are counted."""
from typing import Dict, Optional


def classify(ratios: Dict[str, Optional[float]], k: float = 1.5) -> Dict:
    valid = {s: r for s, r in ratios.items() if r is not None}
    hot = sorted(s for s, r in valid.items() if r >= k)
    if len(valid) < 2:
        kind = "unknown"
    elif not hot:
        kind = "none"
    elif len(hot) == 1:
        kind = "local"
    else:
        kind = "regional"
    return {"kind": kind, "elevated": hot, "valid_stations": sorted(valid)}
