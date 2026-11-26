from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import newey_west_mean_test, return_metrics


def run_backtest(
    actual_returns: pd.Series,
    forecasts: pd.Series,
    *,
    threshold_bps: float,
    cost_bps: float,
    annualization: int = 252,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    threshold = threshold_bps / 10_000
    costs = cost_bps / 10_000
    position = pd.Series(
        np.select([forecasts > threshold, forecasts < -threshold], [1.0, -1.0], default=0.0),
        index=forecasts.index,
        name="position",
    )
    turnover = position.diff().abs()
    turnover.iloc[0] = abs(position.iloc[0])
    strategy_gross = position * actual_returns
    strategy_net = strategy_gross - turnover * costs
    buy_hold_net = actual_returns.copy()
    buy_hold_net.iloc[0] -= costs

    result = pd.DataFrame(
        {
            "actual_return": actual_returns,
            "forecast": forecasts,
            "position": position,
            "turnover": turnover,
            "cost": turnover * costs,
            "strategy_gross": strategy_gross,
            "strategy_net": strategy_net,
            "buy_hold_net": buy_hold_net,
        }
    )
    result["strategy_wealth"] = (1 + result["strategy_net"]).cumprod()
    result["buy_hold_wealth"] = (1 + result["buy_hold_net"]).cumprod()

    strategy_metrics = return_metrics(strategy_net, annualization)
    strategy_metrics["annual_turnover"] = float(turnover.mean() * annualization)
    strategy_metrics["time_in_market"] = float((position != 0).mean())
    strategy_metrics["long_fraction"] = float((position > 0).mean())
    strategy_metrics["short_fraction"] = float((position < 0).mean())
    strategy_metrics.update(newey_west_mean_test(strategy_net))

    benchmark_metrics = return_metrics(buy_hold_net, annualization)
    benchmark_metrics.update(newey_west_mean_test(buy_hold_net))
    active_metrics = newey_west_mean_test(strategy_net - buy_hold_net)
    active_metrics["correlation_with_benchmark"] = (
        float(strategy_net.corr(buy_hold_net))
        if strategy_net.std(ddof=1) > 0 and buy_hold_net.std(ddof=1) > 0
        else np.nan
    )
    return result, {
        "strategy_net": strategy_metrics,
        "buy_and_hold": benchmark_metrics,
        "strategy_minus_buy_hold": active_metrics,
    }


def robustness_grid(
    actual_returns: pd.Series,
    forecasts: pd.Series,
    *,
    annualization: int,
) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for threshold in (0.0, 2.5, 5.0, 10.0, 20.0):
        for cost in (0.0, 2.5, 5.0, 10.0, 20.0):
            _, metrics = run_backtest(
                actual_returns,
                forecasts,
                threshold_bps=threshold,
                cost_bps=cost,
                annualization=annualization,
            )
            row = {
                "threshold_bps": threshold,
                "cost_bps": cost,
                **metrics["strategy_net"],
            }
            rows.append(row)
    return pd.DataFrame(rows)
