from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MonteCarloResult:
    summary: dict[str, float]
    distributions: pd.DataFrame
    fan: pd.DataFrame


def _moving_block_indices(
    n_observations: int, n_samples: int, block_size: int, rng: np.random.Generator
) -> np.ndarray:
    n_blocks = int(np.ceil(n_observations / block_size))
    maximum_start = n_observations - block_size
    starts = rng.integers(0, maximum_start + 1, size=(n_samples, n_blocks))
    offsets = np.arange(block_size)
    return (starts[:, :, None] + offsets).reshape(n_samples, -1)[:, :n_observations]


def _path_statistics(paths: np.ndarray, annualization: int) -> tuple[np.ndarray, ...]:
    n = paths.shape[1]
    wealth = np.cumprod(1 + paths, axis=1)
    terminal = wealth[:, -1]
    annual_return = np.where(terminal > 0, terminal ** (annualization / n) - 1, -1)
    standard_deviation = np.std(paths, axis=1, ddof=1)
    sharpe = np.divide(
        np.mean(paths, axis=1) * np.sqrt(annualization),
        standard_deviation,
        out=np.full_like(standard_deviation, np.nan),
        where=standard_deviation > 0,
    )
    drawdown = wealth / np.maximum.accumulate(wealth, axis=1) - 1
    max_drawdown = np.min(drawdown, axis=1)
    return wealth, terminal, annual_return, sharpe, max_drawdown


def paired_block_bootstrap(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    n_samples: int,
    block_size: int,
    annualization: int = 252,
    seed: int = 42,
) -> MonteCarloResult:
    """Resample paired contiguous blocks, preserving dependence and relative returns."""
    paired = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna().to_numpy()
    n = len(paired)
    if not 2 <= block_size <= n:
        raise ValueError("block_size must be between 2 and the number of observations")
    rng = np.random.default_rng(seed)
    indices = _moving_block_indices(n, n_samples, block_size, rng)
    strategy_paths = paired[indices, 0]
    benchmark_paths = paired[indices, 1]
    sw, st, sa, ss, sd = _path_statistics(strategy_paths, annualization)
    _, bt, ba, bs, bd = _path_statistics(benchmark_paths, annualization)

    distributions = pd.DataFrame(
        {
            "strategy_terminal_wealth": st,
            "benchmark_terminal_wealth": bt,
            "strategy_annual_return": sa,
            "benchmark_annual_return": ba,
            "strategy_sharpe": ss,
            "benchmark_sharpe": bs,
            "strategy_max_drawdown": sd,
            "benchmark_max_drawdown": bd,
            "annual_return_difference": sa - ba,
            "sharpe_difference": ss - bs,
        }
    )
    quantiles = [0.025, 0.25, 0.5, 0.75, 0.975]
    fan = pd.DataFrame(
        np.quantile(sw, quantiles, axis=0).T,
        columns=[f"q{int(q * 1000):03d}" for q in quantiles],
    )

    summary: dict[str, float] = {
        "n_resamples": float(n_samples),
        "block_size": float(block_size),
        "probability_strategy_outperforms_wealth": float(np.mean(st > bt)),
        "probability_strategy_sharpe_exceeds_benchmark": float(np.mean(ss > bs)),
        "probability_strategy_profitable": float(np.mean(st > 1)),
    }
    for column in distributions.columns:
        values = distributions[column].to_numpy()
        summary[f"{column}_median"] = float(np.nanmedian(values))
        summary[f"{column}_ci_2_5"] = float(np.nanquantile(values, 0.025))
        summary[f"{column}_ci_97_5"] = float(np.nanquantile(values, 0.975))
    return MonteCarloResult(summary=summary, distributions=distributions, fan=fan)

