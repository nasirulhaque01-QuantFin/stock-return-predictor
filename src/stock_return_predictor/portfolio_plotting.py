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


def create_portfolio_figure(
    returns: pd.DataFrame,
    predictions: pd.DataFrame,
    monte_carlo: MonteCarloResult,
    importances: pd.Series,
    output_path: str | Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    wealth = (1 + returns).cumprod()
    for name in wealth.columns:
        axes[0, 0].plot(wealth.index, wealth[name], label=name)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Strictly out-of-sample net wealth")
    axes[0, 0].legend()

    fan = monte_carlo.fan
    x = np.arange(1, len(fan) + 1)
    axes[0, 1].fill_between(x, fan["q025"], fan["q975"], alpha=0.18, label="95%")
    axes[0, 1].fill_between(x, fan["q250"], fan["q750"], alpha=0.3, label="50%")
    axes[0, 1].plot(x, fan["q500"], linewidth=2, label="median")
    axes[0, 1].axhline(1, color="black", linewidth=0.8)
    axes[0, 1].set_title("RF market-neutral block-bootstrap wealth")
    axes[0, 1].legend()

    daily_ic = predictions.groupby(level="decision_date").apply(
        lambda x: x["rf_forecast"].corr(x["target_next_open_to_open"], method="spearman")
        if x["rf_forecast"].nunique() > 1
        and x["target_next_open_to_open"].nunique() > 1
        else np.nan,
        include_groups=False,
    ).dropna()
    axes[1, 0].plot(daily_ic.index, daily_ic.expanding(60).mean(), color="#4c72b0")
    axes[1, 0].axhline(0, color="black", linewidth=0.8)
    axes[1, 0].set_title("Expanding mean daily cross-sectional rank IC")

    top = importances.head(15).sort_values()
    axes[1, 1].barh(top.index, top.values, color="#55a868")
    axes[1, 1].set_title("Mean walk-forward RF importance")
    axes[1, 1].set_xlabel("Impurity importance")

    figure.suptitle("Cross-sectional ML portfolio research diagnostics", fontsize=16)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
