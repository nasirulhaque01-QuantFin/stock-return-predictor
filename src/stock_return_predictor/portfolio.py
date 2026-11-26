from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import newey_west_mean_test, return_metrics


def _tail_weights(
    forecasts: pd.Series,
    volatility: pd.Series,
    tail_fraction: float,
    gross_leverage: float,
    max_weight: float,
) -> pd.Series:
    count = len(forecasts)
    n_tail = max(1, int(np.floor(count * tail_fraction)))
    if count < 2 * n_tail:
        return pd.Series(0.0, index=forecasts.index)
    order = forecasts.sort_values()
    short_assets = order.index[:n_tail]
    long_assets = order.index[-n_tail:]
    weights = pd.Series(0.0, index=forecasts.index)
    for assets, sign in ((long_assets, 1.0), (short_assets, -1.0)):
        inverse_vol = 1 / volatility.loc[assets].clip(lower=0.05)
        target_side_gross = min(gross_leverage / 2, len(assets) * max_weight)
        side = inverse_vol / inverse_vol.sum() * target_side_gross
        # Iterative capped allocation without ever violating the position limit.
        for _ in range(len(assets)):
            capped = side >= max_weight
            side = side.clip(upper=max_weight)
            remaining = target_side_gross - side.sum()
            uncapped = ~capped
            if remaining <= 1e-12 or not uncapped.any():
                break
            base = inverse_vol.loc[uncapped]
            side.loc[uncapped] += remaining * base / base.sum()
        weights.loc[assets] = sign * side
    return weights


def portfolio_from_scores(
    predictions: pd.DataFrame,
    score_column: str,
    *,
    tail_fraction: float,
    gross_leverage: float,
    max_weight: float,
    cost_bps: float,
    target_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[pd.Series] = []
    for date, group in predictions.groupby(level="decision_date"):
        local = group.droplevel("decision_date")
        weights = _tail_weights(
            local[score_column],
            local["volatility_21"],
            tail_fraction,
            gross_leverage,
            max_weight,
        )
        weights.name = date
        records.append(weights)
    weights_wide = pd.DataFrame(records).fillna(0).sort_index()
    returns_wide = predictions[target_column].unstack("ticker").reindex_like(weights_wide)
    turnover = weights_wide.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights_wide.iloc[0].abs().sum()
    gross = (weights_wide * returns_wide).sum(axis=1)
    net = gross - turnover * cost_bps / 10_000
    daily = pd.DataFrame(
        {"gross_return": gross, "turnover": turnover, "net_return": net}
    )
    daily["wealth"] = (1 + daily["net_return"]).cumprod()
    return daily, weights_wide


def equal_weight_benchmark(
    predictions: pd.DataFrame, target_column: str, cost_bps: float
) -> pd.DataFrame:
    """Fixed-share buy-and-hold initialized at equal capital weights."""
    returns = predictions[target_column].unstack("ticker")
    valid_assets = returns.notna().all(axis=0)
    returns = returns.loc[:, valid_assets]
    if returns.shape[1] == 0:
        raise ValueError("No asset has a complete OOS history for buy-and-hold")
    current = np.repeat(1 / returns.shape[1], returns.shape[1])
    portfolio_returns: list[float] = []
    for row in returns.to_numpy(dtype=float):
        portfolio_return = float(np.dot(current, row))
        portfolio_returns.append(portfolio_return)
        current = current * (1 + row) / (1 + portfolio_return)
    turnover = pd.Series(0.0, index=returns.index)
    turnover.iloc[0] = 1.0
    net = pd.Series(portfolio_returns, index=returns.index) - turnover * cost_bps / 10_000
    result = pd.DataFrame({"turnover": turnover, "net_return": net})
    result["wealth"] = (1 + net).cumprod()
    return result


def cross_sectional_metrics(
    predictions: pd.DataFrame, forecast_column: str, target_column: str
) -> dict[str, float]:
    daily_ic = predictions.groupby(level="decision_date").apply(
        lambda x: x[forecast_column].corr(x[target_column], method="spearman")
        if x[forecast_column].nunique() > 1 and x[target_column].nunique() > 1
        else np.nan,
        include_groups=False,
    ).dropna()
    pooled_errors = predictions[target_column] - predictions[forecast_column]
    denominator = float(np.sum(predictions[target_column].to_numpy() ** 2))
    return {
        "pooled_rmse": float(np.sqrt(np.mean(pooled_errors**2))),
        "pooled_r2_oos_zero": float(1 - np.sum(pooled_errors**2) / denominator),
        "mean_daily_rank_ic": float(daily_ic.mean()),
        "rank_ic_t_stat": float(daily_ic.mean() / daily_ic.std(ddof=1) * np.sqrt(len(daily_ic)))
        if daily_ic.std(ddof=1) > 0
        else np.nan,
        "rank_ic_positive_fraction": float((daily_ic > 0).mean()),
    }


def strategy_metrics(daily: pd.DataFrame, annualization: int = 252) -> dict[str, float]:
    metrics = return_metrics(daily["net_return"], annualization)
    metrics.update(newey_west_mean_test(daily["net_return"]))
    metrics["annual_turnover"] = float(daily["turnover"].mean() * annualization)
    return metrics


def regime_metrics(
    returns: pd.DataFrame, market_volatility: pd.Series, annualization: int = 252
) -> pd.DataFrame:
    aligned_vol = market_volatility.reindex(returns.index)
    regimes = pd.qcut(aligned_vol.rank(method="first"), 3, labels=["low", "medium", "high"])
    rows = []
    for regime in ("low", "medium", "high"):
        mask = regimes == regime
        for strategy in returns.columns:
            values = returns.loc[mask, strategy]
            metric = return_metrics(values, annualization)
            rows.append(
                {
                    "regime": regime,
                    "strategy": strategy,
                    "observations": int(mask.sum()),
                    "annual_return": metric["annual_return"],
                    "annual_volatility": metric["annual_volatility"],
                    "sharpe": metric["sharpe"],
                    "max_drawdown": metric["max_drawdown"],
                }
            )
    return pd.DataFrame(rows)
