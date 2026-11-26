from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .backtest import robustness_grid, run_backtest
from .config import ExperimentConfig
from .data import load_price_data
from .features import TARGET_COLUMN, build_features
from .metrics import predictive_metrics
from .model import walk_forward_forest
from .monte_carlo import paired_block_bootstrap
from .plotting import create_research_figure


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def _write_report(
    path: Path,
    config: ExperimentConfig,
    data: pd.DataFrame,
    features: list[str],
    prediction_metrics: dict[str, float],
    performance: dict[str, dict[str, float]],
    monte_carlo: dict[str, float],
) -> None:
    strategy = performance["strategy_net"]
    benchmark = performance["buy_and_hold"]
    active = performance["strategy_minus_buy_hold"]
    text = f"""# Experiment report: {config.ticker}

## Design

- Sample: {data.index.min().date()} to {data.index.max().date()} ({len(data):,} usable decisions)
- Forecast target: return from open t+1 to open t+2, using information available after close t
- Estimator: Random Forest with temporally ordered, embargoed cross-validation
- Test protocol: expanding-window refits every {config.refit_every} sessions; final {config.test_fraction:.0%} held out
- Trading rule: long/flat/short outside +/-{config.signal_threshold_bps:.1f} bps
- Costs: {config.transaction_cost_bps:.1f} bps per unit turnover
- Uncertainty: {config.bootstrap_samples:,} paired moving-block bootstrap paths, block length {config.bootstrap_block_size}
- Features: {len(features)} price, momentum, moving-average, RSI, volatility, range, and volume signals

## Predictive results

| Measure | Value |
|---|---:|
| OOS R-squared vs zero | {prediction_metrics["r2_oos_zero"]:.4f} |
| OOS R-squared vs historical mean | {prediction_metrics["r2_oos_historical_mean"]:.4f} |
| RMSE | {prediction_metrics["rmse"]:.6f} |
| Pearson information coefficient | {prediction_metrics["pearson_ic"]:.4f} |
| Spearman information coefficient | {prediction_metrics["spearman_ic"]:.4f} |
| Directional accuracy | {prediction_metrics["directional_accuracy"]:.2%} |

## Economic results

| Measure | RF strategy (net) | Buy & hold (net) |
|---|---:|---:|
| Annual return | {strategy["annual_return"]:.2%} | {benchmark["annual_return"]:.2%} |
| Annual volatility | {strategy["annual_volatility"]:.2%} | {benchmark["annual_volatility"]:.2%} |
| Sharpe ratio | {strategy["sharpe"]:.3f} | {benchmark["sharpe"]:.3f} |
| Maximum drawdown | {strategy["max_drawdown"]:.2%} | {benchmark["max_drawdown"]:.2%} |
| HAC t-stat of daily mean | {strategy["hac_t_stat"]:.3f} | {benchmark["hac_t_stat"]:.3f} |

The HAC t-stat of strategy minus buy-and-hold returns is {active["hac_t_stat"]:.3f}.

## Monte Carlo inference

- Probability strategy terminal wealth exceeds buy & hold: {monte_carlo["probability_strategy_outperforms_wealth"]:.1%}
- Probability strategy Sharpe exceeds buy & hold: {monte_carlo["probability_strategy_sharpe_exceeds_benchmark"]:.1%}
- Median annualized return difference: {monte_carlo["annual_return_difference_median"]:.2%}
- 95% interval for annualized return difference: [{monte_carlo["annual_return_difference_ci_2_5"]:.2%}, {monte_carlo["annual_return_difference_ci_97_5"]:.2%}]

## Interpretation discipline

This is a conditional historical experiment, not evidence of a deployable anomaly. The
bootstrap quantifies sampling uncertainty under approximately stationary dependence; it
does not model structural breaks, data-vendor revisions, market impact, borrow constraints,
taxes, or hyperparameter-selection multiplicity. A live claim requires locked specifications,
new forward data, and a benchmark appropriate to the intended mandate.
"""
    path.write_text(text, encoding="utf-8")


def run_experiment(config: ExperimentConfig) -> dict[str, object]:
    config.validate()
    output = config.output_path
    output.mkdir(parents=True, exist_ok=True)

    prices = load_price_data(
        config.ticker,
        config.start,
        config.end,
        config.csv_path,
        cache_dir=output / "data",
    )
    dataset, feature_names = build_features(prices)
    forecast = walk_forward_forest(
        dataset,
        feature_names,
        TARGET_COLUMN,
        test_fraction=config.test_fraction,
        embargo=config.embargo,
        cv_splits=config.cv_splits,
        search_iterations=config.search_iterations,
        refit_every=config.refit_every,
        n_estimators=config.n_estimators,
        seed=config.seed,
        n_jobs=config.n_jobs,
    )
    test = dataset.loc[forecast.predictions.index].copy()
    test["forecast"] = forecast.predictions
    test["historical_mean_forecast"] = forecast.historical_mean
    prediction_stats = predictive_metrics(
        test[TARGET_COLUMN], test["forecast"], test["historical_mean_forecast"]
    )
    backtest, performance = run_backtest(
        test[TARGET_COLUMN],
        test["forecast"],
        threshold_bps=config.signal_threshold_bps,
        cost_bps=config.transaction_cost_bps,
        annualization=config.annualization,
    )
    monte_carlo = paired_block_bootstrap(
        backtest["strategy_net"],
        backtest["buy_hold_net"],
        n_samples=config.bootstrap_samples,
        block_size=config.bootstrap_block_size,
        annualization=config.annualization,
        seed=config.seed,
    )
    robustness = robustness_grid(
        test[TARGET_COLUMN], test["forecast"], annualization=config.annualization
    )

    final_train_end = len(dataset) - config.embargo
    final_model = RandomForestRegressor(
        n_estimators=config.n_estimators,
        criterion="squared_error",
        bootstrap=True,
        random_state=config.seed,
        n_jobs=config.n_jobs,
        **forecast.best_params,
    )
    final_model.fit(
        dataset.iloc[:final_train_end][feature_names],
        dataset.iloc[:final_train_end][TARGET_COLUMN],
    )

    dataset.to_csv(output / "modeling_dataset.csv", index_label="decision_date")
    backtest.to_csv(output / "oos_predictions_and_backtest.csv", index_label="decision_date")
    forecast.importances.to_csv(output / "feature_importance.csv", header=True)
    forecast.cv_results.to_csv(output / "cv_results.csv", index=False)
    robustness.to_csv(output / "robustness_grid.csv", index=False)
    monte_carlo.distributions.to_csv(output / "monte_carlo_distributions.csv", index=False)
    monte_carlo.fan.to_csv(output / "monte_carlo_fan.csv", index=False)
    joblib.dump(
        {"model": final_model, "features": feature_names, "config": config.to_dict()},
        output / "final_model.joblib",
    )
    summary = {
        "config": config.to_dict(),
        "sample": {
            "raw_observations": len(prices),
            "modeling_observations": len(dataset),
            "test_observations": len(test),
            "first_date": str(dataset.index.min().date()),
            "last_date": str(dataset.index.max().date()),
        },
        "best_parameters": forecast.best_params,
        "predictive_metrics": prediction_stats,
        "performance_metrics": performance,
        "monte_carlo": monte_carlo.summary,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default), encoding="utf-8"
    )
    _write_report(
        output / "REPORT.md",
        config,
        dataset,
        feature_names,
        prediction_stats,
        performance,
        monte_carlo.summary,
    )
    create_research_figure(
        backtest, monte_carlo, forecast.importances, output / "research_diagnostics.png"
    )
    return summary
