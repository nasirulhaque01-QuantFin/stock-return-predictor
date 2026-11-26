from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_price_data
from .features import TARGET_COLUMN, build_features


def load_panel(
    tickers: tuple[str, ...], start: str, end: str | None, data_dir: str | Path
) -> dict[str, pd.DataFrame]:
    """Load each asset independently so failures cannot silently reshape columns."""
    root = Path(data_dir)
    prices: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}
    for ticker in dict.fromkeys(tickers):
        try:
            prices[ticker] = load_price_data(
                ticker, start, end, cache_dir=root / ticker
            )
        except Exception as exc:  # preserve a complete data-quality audit
            failures[ticker] = str(exc)
    if failures:
        detail = "; ".join(f"{ticker}: {message}" for ticker, message in failures.items())
        raise RuntimeError(f"Portfolio data acquisition failed: {detail}")
    return prices


def build_panel_dataset(
    prices_by_ticker: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, list[str]]:
    pieces: list[pd.DataFrame] = []
    raw_features: list[str] | None = None
    for ticker, prices in prices_by_ticker.items():
        frame, names = build_features(prices)
        if raw_features is None:
            raw_features = names
        elif names != raw_features:
            raise ValueError("Feature schemas differ across assets")
        frame = frame.copy()
        frame["ticker"] = ticker
        frame["decision_date"] = frame.index
        pieces.append(frame.reset_index(drop=True))
    if not pieces or raw_features is None:
        raise ValueError("No panel observations were constructed")

    panel = pd.concat(pieces, ignore_index=True)
    panel = panel.sort_values(["decision_date", "ticker"]).reset_index(drop=True)
    cross_sectional_features: list[str] = []
    for name in raw_features:
        rank_name = f"xs_rank_{name}"
        percentile = panel.groupby("decision_date")[name].rank(pct=True)
        panel[rank_name] = percentile - percentile.groupby(panel["decision_date"]).transform("mean")
        cross_sectional_features.append(rank_name)

    grouped = panel.groupby("decision_date", sort=True)
    panel["market_return_1"] = grouped["return_lag_1"].transform("mean")
    panel["market_breadth"] = grouped["return_lag_1"].transform(lambda x: (x > 0).mean())
    panel["cross_sectional_dispersion"] = grouped["return_lag_1"].transform("std")
    market_daily = panel.groupby("decision_date")["return_lag_1"].mean()
    market_vol = market_daily.rolling(21, min_periods=10).std(ddof=1) * np.sqrt(252)
    panel["market_volatility_21"] = panel["decision_date"].map(market_vol)
    regime_features = [
        "market_return_1",
        "market_breadth",
        "cross_sectional_dispersion",
        "market_volatility_21",
    ]
    feature_names = raw_features + cross_sectional_features + regime_features
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna(
        subset=feature_names + [TARGET_COLUMN]
    )
    panel = panel.set_index(["decision_date", "ticker"]).sort_index()
    return panel, feature_names
