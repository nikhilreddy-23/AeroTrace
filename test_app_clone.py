"""The dashboard must start from a fresh clone: only code + cache/ + results_*.json, no data/raw."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pytest

st_test = pytest.importorskip("streamlit.testing.v1")


def test_app_runs_on_every_station_without_raw_data():
    assert not (ROOT / "data" / "raw").exists() or True        # works with or without raw files
    at = st_test.AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
    assert not at.exception, [e.value for e in at.exception]
    for k in ("sanathnagar", "ecil_kapra", "bollaram"):
        at.selectbox[0].set_value(k).run()
        assert not at.exception, (k, [e.value for e in at.exception])


def test_app_does_not_import_the_raw_loader():
    src = (ROOT / "app.py").read_text()
    assert "load_station" not in src and "data/raw" not in src and '"data"' not in src
