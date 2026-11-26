from __future__ import annotations

import numpy as np
import pandas as pd

from stock_return_predictor.backtest import run_backtest


def test_positions_turnover_and_costs_are_accounted() -> None:
    index = pd.bdate_range("2024-01-01", periods=4)
    actual = pd.Series([0.01, -0.02, 0.03, -0.01], index=index)
    forecasts = pd.Series([0.001, -0.001, 0.0, 0.002], index=index)
    result, metrics = run_backtest(
        actual, forecasts, threshold_bps=5, cost_bps=10, annualization=252
    )
    np.testing.assert_array_equal(result["position"], [1.0, -1.0, 0.0, 1.0])
    np.testing.assert_array_equal(result["turnover"], [1.0, 2.0, 1.0, 1.0])
    np.testing.assert_allclose(result["cost"], [0.001, 0.002, 0.001, 0.001])
    assert "strategy_net" in metrics
    assert metrics["strategy_net"]["annual_turnover"] == 315.0


def test_zero_forecasts_stay_flat() -> None:
    index = pd.bdate_range("2024-01-01", periods=20)
    actual = pd.Series(np.linspace(-0.01, 0.01, 20), index=index)
    forecasts = pd.Series(0.0, index=index)
    result, _ = run_backtest(actual, forecasts, threshold_bps=0, cost_bps=5)
    assert (result["strategy_net"] == 0).all()
    assert (result["turnover"] == 0).all()

