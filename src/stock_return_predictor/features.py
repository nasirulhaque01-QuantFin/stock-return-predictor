from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_COLUMN = "target_next_open_to_open"


def _rsi(close: pd.Series, window: int) -> pd.Series:
    change = close.diff()
    average_gain = change.clip(lower=0).ewm(
        alpha=1 / window, adjust=False, min_periods=window
    ).mean()
    average_loss = (-change.clip(upper=0)).ewm(
        alpha=1 / window, adjust=False, min_periods=window
    ).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + relative_strength)
    return rsi.fillna(100.0).where(average_loss.ne(0), 100.0)


def build_features(prices: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create predictors known after day t's close and an executable forward label.

    A signal formed after close t is entered at open t+1 and exited at open t+2.
    Thus the label is a one-session open-to-open return without assuming a fill at
    the already-observed close.
    """
    open_ = prices["Open"].astype(float)
    high = prices["High"].astype(float)
    low = prices["Low"].astype(float)
    close = prices["Close"].astype(float)
    volume = prices["Volume"].astype(float)
    returns = close.pct_change()

    frame = pd.DataFrame(index=prices.index)
    feature_names: list[str] = []

    for lag in (1, 2, 3, 4, 5):
        name = f"return_lag_{lag}"
        frame[name] = returns.shift(lag - 1)
        feature_names.append(name)

    for horizon in (5, 10, 21, 63):
        name = f"momentum_{horizon}"
        frame[name] = close.pct_change(horizon)
        feature_names.append(name)

        ma_name = f"close_to_ma_{horizon}"
        frame[ma_name] = close / close.rolling(horizon).mean() - 1
        feature_names.append(ma_name)

    frame["ma_5_to_21"] = close.rolling(5).mean() / close.rolling(21).mean() - 1
    frame["ma_21_to_63"] = close.rolling(21).mean() / close.rolling(63).mean() - 1
    feature_names.extend(["ma_5_to_21", "ma_21_to_63"])

    for window in (5, 10, 21, 63):
        name = f"volatility_{window}"
        frame[name] = returns.rolling(window).std(ddof=1) * np.sqrt(252)
        feature_names.append(name)

    frame["rsi_14"] = _rsi(close, 14) / 100
    frame["rsi_28"] = _rsi(close, 28) / 100
    frame["intraday_return"] = close / open_ - 1
    frame["overnight_return"] = open_ / close.shift(1) - 1
    frame["range_pct"] = (high - low) / close

    true_range = pd.concat(
        [(high - low), (high - close.shift()).abs(), (low - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    frame["atr_14_pct"] = true_range.rolling(14).mean() / close
    frame["volume_change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    log_volume = np.log1p(volume)
    frame["volume_z_21"] = (
        (log_volume - log_volume.rolling(21).mean()) / log_volume.rolling(21).std(ddof=1)
    )
    frame["drawdown_63"] = close / close.rolling(63).max() - 1
    feature_names.extend(
        [
            "rsi_14",
            "rsi_28",
            "intraday_return",
            "overnight_return",
            "range_pct",
            "atr_14_pct",
            "volume_change",
            "volume_z_21",
            "drawdown_63",
        ]
    )

    frame[TARGET_COLUMN] = open_.shift(-2) / open_.shift(-1) - 1
    frame["trade_start"] = pd.Series(prices.index, index=prices.index).shift(-1)
    frame["trade_end"] = pd.Series(prices.index, index=prices.index).shift(-2)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=feature_names + [TARGET_COLUMN])
    return frame, feature_names

