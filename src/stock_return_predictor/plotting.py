from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .monte_carlo import MonteCarloResult


def create_research_figure(
    backtest: pd.DataFrame,
    monte_carlo: MonteCarloResult,
    importances: pd.Series,
    output_path: str | Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)

    axes[0, 0].plot(backtest.index, backtest["strategy_wealth"], label="RF strategy, net")
    axes[0, 0].plot(backtest.index, backtest["buy_hold_wealth"], label="Buy & hold, net")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Observed out-of-sample wealth (log scale)")
    axes[0, 0].legend()

    fan = monte_carlo.fan
    x = np.arange(1, len(fan) + 1)
    axes[0, 1].fill_between(x, fan["q025"], fan["q975"], alpha=0.18, label="95% interval")
    axes[0, 1].fill_between(x, fan["q250"], fan["q750"], alpha=0.3, label="50% interval")
    axes[0, 1].plot(x, fan["q500"], linewidth=2, label="Median")
    axes[0, 1].axhline(1, color="black", linewidth=0.8)
    axes[0, 1].set_title("Paired moving-block bootstrap: strategy wealth")
    axes[0, 1].set_xlabel("Resampled trading sessions")
    axes[0, 1].legend()

    distributions = monte_carlo.distributions
    axes[1, 0].hist(
        distributions["annual_return_difference"],
        bins=45,
        alpha=0.8,
        color="#4c72b0",
    )
    axes[1, 0].axvline(0, color="black", linewidth=1)
    axes[1, 0].set_title("Monte Carlo annual return: strategy minus buy & hold")
    axes[1, 0].set_xlabel("Annualized return difference")

    top = importances.head(15).sort_values()
    axes[1, 1].barh(top.index, top.values, color="#55a868")
    axes[1, 1].set_title("Mean walk-forward impurity importance")
    axes[1, 1].set_xlabel("Importance")

    figure.suptitle("Leakage-safe next-day return research diagnostics", fontsize=16)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
