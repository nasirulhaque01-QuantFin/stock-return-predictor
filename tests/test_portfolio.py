from __future__ import annotations

import numpy as np
import pandas as pd

from stock_return_predictor.features import TARGET_COLUMN
from stock_return_predictor.panel import build_panel_dataset
from stock_return_predictor.panel_model import PurgedDateSplit
from stock_return_predictor.portfolio import (
    equal_weight_benchmark,
    portfolio_from_scores,
)


def test_panel_features_are_date_grouped(synthetic_prices: pd.DataFrame) -> None:
    assets = {}
    for i, ticker in enumerate(("A", "B", "C", "D", "E"), start=1):
        frame = synthetic_prices.copy()
        frame[["Open", "High", "Low", "Close"]] *= 1 + i / 20
        frame["Close"] *= 1 + np.sin(np.arange(len(frame)) / (20 + i)) * 0.002
        assets[ticker] = frame
    panel, features = build_panel_dataset(assets)
    assert panel.index.names == ["decision_date", "ticker"]
    assert "xs_rank_momentum_21" in features
    ranks = panel["xs_rank_momentum_21"].groupby(level="decision_date").mean()
    assert np.max(np.abs(ranks)) < 1e-12


def test_purged_date_split_keeps_dates_intact_and_embargoed() -> None:
    dates = pd.bdate_range("2020-01-01", periods=30)
    groups = pd.Index(np.repeat(dates, 5))
    X = np.zeros((len(groups), 1))
    splitter = PurgedDateSplit(n_splits=3, gap=2)
    for train, test in splitter.split(X, groups=groups):
        train_dates = groups[train].unique()
        test_dates = groups[test].unique()
        assert train_dates.intersection(test_dates).empty
        assert dates.get_loc(test_dates.min()) - dates.get_loc(train_dates.max()) == 3
        for date in test_dates:
            assert (groups[test] == date).sum() == 5


def _prediction_panel() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=4)
    tickers = list("ABCDE")
    index = pd.MultiIndex.from_product(
        [dates, tickers], names=["decision_date", "ticker"]
    )
    values = np.tile(np.linspace(-0.02, 0.02, 5), len(dates))
    return pd.DataFrame(
        {
            TARGET_COLUMN: values / 10,
            "forecast": values,
            "volatility_21": 0.20,
        },
        index=index,
    )


def test_market_neutral_weights_respect_cap_and_costs() -> None:
    panel = _prediction_panel()
    daily, weights = portfolio_from_scores(
        panel,
        "forecast",
        tail_fraction=0.2,
        gross_leverage=1.0,
        max_weight=0.25,
        cost_bps=5,
        target_column=TARGET_COLUMN,
    )
    assert (weights.abs().max(axis=1) <= 0.25 + 1e-12).all()
    assert np.allclose(weights.sum(axis=1), 0)
    assert np.allclose(weights.abs().sum(axis=1), 0.5)
    assert daily.iloc[0]["turnover"] == 0.5


def test_buy_and_hold_charges_only_initial_entry() -> None:
    panel = _prediction_panel()
    benchmark = equal_weight_benchmark(panel, TARGET_COLUMN, cost_bps=5)
    assert benchmark.iloc[0]["turnover"] == 1.0
    assert (benchmark["turnover"].iloc[1:] == 0).all()
