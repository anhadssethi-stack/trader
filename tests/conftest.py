import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nse_research.settings import load_settings  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    # Tests work out price levels by hand for a 2 ATR stop, so they pin it; the shipped
    # default (settings.yaml) is 3 ATR, checked in test_backtest.py.
    return load_settings(overrides={"data": {"db_path": str(tmp_path / "t.duckdb"),
                                             "cache_dir": str(tmp_path / "cache")},
                                    "backtest": {"stop_atr": 2.0}})


@pytest.fixture
def cfg(settings):
    return settings["scanner"]


def make_ohlc(close, start="2024-01-01", vol=1e5):
    close = np.asarray(close, float)
    dates = pd.bdate_range(start, periods=len(close))
    return pd.DataFrame({"date": dates, "open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": np.full(len(close), vol, float),
                         "turnover": close * vol})
