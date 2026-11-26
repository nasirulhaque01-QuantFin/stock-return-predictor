from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    ticker: str = "SPY"
    start: str = "2005-01-01"
    end: str | None = None
    csv_path: str | None = None
    output_dir: str = "outputs/spy"
    test_fraction: float = 0.25
    embargo: int = 2
    cv_splits: int = 5
    search_iterations: int = 16
    refit_every: int = 63
    n_estimators: int = 500
    signal_threshold_bps: float = 5.0
    transaction_cost_bps: float = 5.0
    annualization: int = 252
    bootstrap_samples: int = 2_000
    bootstrap_block_size: int = 20
    seed: int = 42
    n_jobs: int = -1

    def validate(self) -> None:
        if not 0.1 <= self.test_fraction <= 0.5:
            raise ValueError("test_fraction must be between 0.10 and 0.50")
        if self.embargo < 2:
            raise ValueError("embargo must be at least 2 for the executable next-day label")
        if self.cv_splits < 2:
            raise ValueError("cv_splits must be at least 2")
        if self.refit_every < 1:
            raise ValueError("refit_every must be positive")
        if self.bootstrap_samples < 100:
            raise ValueError("bootstrap_samples must be at least 100")
        if self.bootstrap_block_size < 2:
            raise ValueError("bootstrap_block_size must be at least 2")

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PortfolioConfig:
    """Configuration for the pooled cross-sectional portfolio experiment."""

    tickers: tuple[str, ...] = (
        "SPY",
        "QQQ",
        "IWM",
        "EFA",
        "EEM",
        "TLT",
        "IEF",
        "GLD",
        "DBC",
        "VNQ",
    )
    start: str = "2008-01-01"
    end: str | None = None
    data_dir: str = "data/portfolio"
    output_dir: str = "outputs/portfolio"
    test_fraction: float = 0.25
    embargo_dates: int = 2
    cv_splits: int = 4
    search_iterations: int = 12
    refit_every: int = 63
    n_estimators: int = 400
    tail_fraction: float = 0.20
    gross_leverage: float = 1.0
    max_weight: float = 0.25
    transaction_cost_bps: float = 5.0
    bootstrap_samples: int = 2_000
    bootstrap_block_size: int = 20
    annualization: int = 252
    seed: int = 42
    n_jobs: int = -1

    def validate(self) -> None:
        if len(set(self.tickers)) < 5:
            raise ValueError("The portfolio experiment requires at least five unique assets")
        if not 0.1 <= self.test_fraction <= 0.5:
            raise ValueError("test_fraction must be between 0.10 and 0.50")
        if self.embargo_dates < 2:
            raise ValueError("embargo_dates must be at least 2")
        if not 0 < self.tail_fraction <= 0.4:
            raise ValueError("tail_fraction must be in (0, 0.4]")
        if self.gross_leverage <= 0:
            raise ValueError("gross_leverage must be positive")
        if not 0 < self.max_weight <= 0.5:
            raise ValueError("max_weight must be in (0, 0.5]")
        if self.bootstrap_samples < 100:
            raise ValueError("bootstrap_samples must be at least 100")

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["tickers"] = list(self.tickers)
        return result
