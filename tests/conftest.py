from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_prices() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2015-01-01", periods=900)
    overnight = rng.normal(0.0001, 0.004, len(index))
    intraday = rng.normal(0.0002, 0.008, len(index))
    open_ = np.empty(len(index))
    close = np.empty(len(index))
    open_[0] = 100
    close[0] = open_[0] * (1 + intraday[0])
    for i in range(1, len(index)):
        open_[i] = close[i - 1] * (1 + overnight[i])
        close[i] = open_[i] * (1 + intraday[i])
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.006, len(index)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.006, len(index)))
    volume = rng.lognormal(16, 0.35, len(index))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )

