from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PortfolioConfig
from .features import TARGET_COLUMN
from .metrics import newey_west_mean_test
from .monte_carlo import paired_block_bootstrap
from .panel import build_panel_dataset, load_panel
from .panel_model import walk_forward_panel
from .portfolio import (
    cross_sectional_metrics,
    equal_weight_benchmark,
    portfolio_from_scores,
    regime_metrics,
    strategy_metrics,
)
from .portfolio_plotting import create_portfolio_figure


def _native(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def _write_report(path: Path, summary: dict[str, object]) -> None:
    config = summary["config"]
    predictive = summary["predictive_metrics"]
    performance = summary["performance_metrics"]
    bootstrap = summary["bootstrap"]
    rf = performance["random_forest"]
    ridge = performance["ridge"]
    momentum = performance["momentum"]
    benchmark = performance["equal_weight_buy_hold"]
    text = f"""# Cross-sectional portfolio experiment

## Identification and design

- Universe: {', '.join(config['tickers'])}
- Usable sample: {summary['sample']['first_date']} to {summary['sample']['last_date']}
- Untouched OOS period begins: {summary['sample']['test_start_date']}
- Target: open t+1 to open t+2 return from signals observed after close t
- Validation: expanding, date-grouped, {config['embargo_dates']}-session purged folds
- Portfolio: volatility-scaled top/bottom {config['tail_fraction']:.0%}, dollar neutral
- Constraints: {config['gross_leverage']:.2f} target gross leverage, {config['max_weight']:.0%} asset cap
- Costs: {config['transaction_cost_bps']:.1f} bps per unit turnover
- Inference: {config['bootstrap_samples']:,} paired moving-block paths of length {config['bootstrap_block_size']}

## Predictive evidence

| Model | Pooled OOS R-squared | Mean daily rank IC | Rank-IC t-stat |
|---|---:|---:|---:|
| Random Forest | {predictive['random_forest']['pooled_r2_oos_zero']:.4f} | {predictive['random_forest']['mean_daily_rank_ic']:.4f} | {predictive['random_forest']['rank_ic_t_stat']:.2f} |
| Ridge | {predictive['ridge']['pooled_r2_oos_zero']:.4f} | {predictive['ridge']['mean_daily_rank_ic']:.4f} | {predictive['ridge']['rank_ic_t_stat']:.2f} |

## Economic evidence after costs

| Strategy | Annual return | Volatility | Sharpe | Max drawdown | Annual turnover |
|---|---:|---:|---:|---:|---:|
| Random Forest L/S | {rf['annual_return']:.2%} | {rf['annual_volatility']:.2%} | {rf['sharpe']:.2f} | {rf['max_drawdown']:.2%} | {rf['annual_turnover']:.1f}x |
| Ridge L/S | {ridge['annual_return']:.2%} | {ridge['annual_volatility']:.2%} | {ridge['sharpe']:.2f} | {ridge['max_drawdown']:.2%} | {ridge['annual_turnover']:.1f}x |
| Momentum L/S | {momentum['annual_return']:.2%} | {momentum['annual_volatility']:.2%} | {momentum['sharpe']:.2f} | {momentum['max_drawdown']:.2%} | {momentum['annual_turnover']:.1f}x |
| Equal-weight buy & hold | {benchmark['annual_return']:.2%} | {benchmark['annual_volatility']:.2%} | {benchmark['sharpe']:.2f} | {benchmark['max_drawdown']:.2%} | {benchmark['annual_turnover']:.1f}x |

## Resampling inference

- P(RF terminal wealth > equal-weight): {bootstrap['rf_vs_equal_weight']['probability_strategy_outperforms_wealth']:.1%}
- P(RF Sharpe > equal-weight): {bootstrap['rf_vs_equal_weight']['probability_strategy_sharpe_exceeds_benchmark']:.1%}
- P(RF terminal wealth > Ridge): {bootstrap['rf_vs_ridge']['probability_strategy_outperforms_wealth']:.1%}
- 95% interval for RF minus equal-weight annual return: [{bootstrap['rf_vs_equal_weight']['annual_return_difference_ci_2_5']:.2%}, {bootstrap['rf_vs_equal_weight']['annual_return_difference_ci_97_5']:.2%}]

## Scientific interpretation

The correct claim is conditional: this experiment estimates whether a predeclared,
low-capacity nonlinear learner adds cross-sectional information and portfolio value on
this fixed ETF universe. It does not identify a structural risk premium. Static ETF
membership reduces single-stock survivorship and delisting problems but introduces its
own design limitation: this is a multi-asset allocation laboratory, not a CRSP-scale
individual-equity replication. Bootstrap inference addresses dependent sampling error,
not future regime changes, market impact, borrow recalls, taxes, or research multiplicity.
"""
    path.write_text(text, encoding="utf-8")


def run_portfolio_experiment(config: PortfolioConfig) -> dict[str, object]:
    config.validate()
    output = config.output_path
    output.mkdir(parents=True, exist_ok=True)
    prices = load_panel(config.tickers, config.start, config.end, config.data_dir)
    panel, features = build_panel_dataset(prices)
    forecast = walk_forward_panel(
        panel,
        features,
        TARGET_COLUMN,
        test_fraction=config.test_fraction,
        embargo_dates=config.embargo_dates,
        cv_splits=config.cv_splits,
        search_iterations=config.search_iterations,
        refit_every=config.refit_every,
        n_estimators=config.n_estimators,
        seed=config.seed,
        n_jobs=config.n_jobs,
    )
    predictions = forecast.predictions
    daily: dict[str, pd.DataFrame] = {}
    weights: dict[str, pd.DataFrame] = {}
    for name, score in (
        ("random_forest", "rf_forecast"),
        ("ridge", "ridge_forecast"),
        ("momentum", "momentum_21"),
    ):
        daily[name], weights[name] = portfolio_from_scores(
            predictions,
            score,
            tail_fraction=config.tail_fraction,
            gross_leverage=config.gross_leverage,
            max_weight=config.max_weight,
            cost_bps=config.transaction_cost_bps,
            target_column=TARGET_COLUMN,
        )
    daily["equal_weight_buy_hold"] = equal_weight_benchmark(
        predictions, TARGET_COLUMN, config.transaction_cost_bps
    )
    returns = pd.DataFrame({name: frame["net_return"] for name, frame in daily.items()})

    predictive = {
        "random_forest": cross_sectional_metrics(predictions, "rf_forecast", TARGET_COLUMN),
        "ridge": cross_sectional_metrics(predictions, "ridge_forecast", TARGET_COLUMN),
    }
    performance = {name: strategy_metrics(frame, config.annualization) for name, frame in daily.items()}
    for comparator in ("ridge", "momentum", "equal_weight_buy_hold"):
        performance[f"rf_minus_{comparator}"] = newey_west_mean_test(
            returns["random_forest"] - returns[comparator]
        )

    mc_equal = paired_block_bootstrap(
        returns["random_forest"],
        returns["equal_weight_buy_hold"],
        n_samples=config.bootstrap_samples,
        block_size=config.bootstrap_block_size,
        annualization=config.annualization,
        seed=config.seed,
    )
    mc_ridge = paired_block_bootstrap(
        returns["random_forest"],
        returns["ridge"],
        n_samples=config.bootstrap_samples,
        block_size=config.bootstrap_block_size,
        annualization=config.annualization,
        seed=config.seed + 1,
    )
    market_vol = predictions.groupby(level="decision_date")["market_volatility_21"].first()
    regimes = regime_metrics(returns, market_vol, config.annualization)

    summary: dict[str, object] = {
        "config": config.to_dict(),
        "sample": {
            "observations": len(panel),
            "dates": panel.index.get_level_values("decision_date").nunique(),
            "first_date": str(panel.index.get_level_values("decision_date").min().date()),
            "last_date": str(panel.index.get_level_values("decision_date").max().date()),
            "test_start_date": str(forecast.test_start_date.date()),
            "oos_dates": predictions.index.get_level_values("decision_date").nunique(),
        },
        "best_parameters": {
            "random_forest": forecast.best_rf_params,
            "ridge": forecast.best_ridge_params,
        },
        "predictive_metrics": predictive,
        "performance_metrics": performance,
        "bootstrap": {
            "rf_vs_equal_weight": mc_equal.summary,
            "rf_vs_ridge": mc_ridge.summary,
        },
    }

    predictions.to_csv(output / "panel_oos_predictions.csv")
    returns.to_csv(output / "portfolio_returns.csv", index_label="decision_date")
    for name, frame in weights.items():
        frame.to_csv(output / f"weights_{name}.csv", index_label="decision_date")
    forecast.importances.to_csv(output / "feature_importance.csv", header=True)
    forecast.cv_results.to_csv(output / "rf_cv_results.csv", index=False)
    regimes.to_csv(output / "regime_performance.csv", index=False)
    mc_equal.distributions.to_csv(output / "bootstrap_rf_vs_equal_weight.csv", index=False)
    mc_ridge.distributions.to_csv(output / "bootstrap_rf_vs_ridge.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_native), encoding="utf-8"
    )
    _write_report(output / "REPORT.md", summary)
    create_portfolio_figure(
        returns, predictions, mc_equal, forecast.importances, output / "portfolio_diagnostics.png"
    )
    return summary
