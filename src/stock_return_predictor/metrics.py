from __future__ import annotations

import math

import numpy as np
import pandas as pd


def predictive_metrics(
    actual: pd.Series, predicted: pd.Series, historical_mean: pd.Series
) -> dict[str, float]:
    y = actual.to_numpy(dtype=float)
    forecast = predicted.to_numpy(dtype=float)
    mean_forecast = historical_mean.to_numpy(dtype=float)
    errors = y - forecast
    zero_sse = float(np.sum(y**2))
    mean_sse = float(np.sum((y - mean_forecast) ** 2))
    sse = float(np.sum(errors**2))
    return {
        "n_observations": float(len(y)),
        "mean_actual_daily": float(np.mean(y)),
        "mean_forecast_daily": float(np.mean(forecast)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "r2_oos_zero": float(1 - sse / zero_sse) if zero_sse else math.nan,
        "r2_oos_historical_mean": float(1 - sse / mean_sse) if mean_sse else math.nan,
        "pearson_ic": float(pd.Series(y).corr(pd.Series(forecast), method="pearson")),
        "spearman_ic": float(pd.Series(y).corr(pd.Series(forecast), method="spearman")),
        "directional_accuracy": float(np.mean(np.sign(y) == np.sign(forecast))),
    }


def return_metrics(returns: pd.Series, annualization: int = 252) -> dict[str, float]:
    values = returns.dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return {}
    wealth = np.cumprod(1 + values)
    running_max = np.maximum.accumulate(wealth)
    drawdown = wealth / running_max - 1
    years = len(values) / annualization
    annual_return = wealth[-1] ** (1 / years) - 1 if wealth[-1] > 0 else -1.0
    annual_volatility = np.std(values, ddof=1) * np.sqrt(annualization)
    downside = values[values < 0]
    downside_volatility = (
        np.std(downside, ddof=1) * np.sqrt(annualization) if len(downside) > 1 else np.nan
    )
    sharpe = (
        np.mean(values) / np.std(values, ddof=1) * np.sqrt(annualization)
        if np.std(values, ddof=1) > 0
        else np.nan
    )
    return {
        "total_return": float(wealth[-1] - 1),
        "annual_return": float(annual_return),
        "annual_volatility": float(annual_volatility),
        "sharpe": float(sharpe),
        "sortino": float(np.mean(values) * annualization / downside_volatility)
        if downside_volatility and downside_volatility > 0
        else np.nan,
        "max_drawdown": float(np.min(drawdown)),
        "calmar": float(annual_return / abs(np.min(drawdown)))
        if np.min(drawdown) < 0
        else np.nan,
        "daily_hit_rate": float(np.mean(values > 0)),
        "skewness": float(pd.Series(values).skew()),
        "excess_kurtosis": float(pd.Series(values).kurt()),
        "var_95": float(np.quantile(values, 0.05)),
        "cvar_95": float(np.mean(values[values <= np.quantile(values, 0.05)])),
    }


def newey_west_mean_test(returns: pd.Series, max_lag: int | None = None) -> dict[str, float]:
    values = returns.dropna().to_numpy(dtype=float)
    n = len(values)
    if n < 10:
        return {"daily_mean": np.nan, "hac_t_stat": np.nan}
    residuals = values - values.mean()
    lag = max_lag if max_lag is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    long_run_variance = float(np.dot(residuals, residuals) / n)
    for k in range(1, lag + 1):
        weight = 1 - k / (lag + 1)
        covariance = float(np.dot(residuals[k:], residuals[:-k]) / n)
        long_run_variance += 2 * weight * covariance
    standard_error = np.sqrt(max(long_run_variance, 0) / n)
    return {
        "daily_mean": float(values.mean()),
        "hac_t_stat": float(values.mean() / standard_error) if standard_error else np.nan,
        "hac_lags": float(lag),
    }

