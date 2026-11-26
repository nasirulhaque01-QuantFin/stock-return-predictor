from __future__ import annotations

import numpy as np
import pandas as pd

from stock_return_predictor.monte_carlo import paired_block_bootstrap


def test_bootstrap_is_seeded_and_has_expected_shapes() -> None:
    rng = np.random.default_rng(11)
    index = pd.bdate_range("2020-01-01", periods=300)
    strategy = pd.Series(rng.normal(0.0003, 0.01, len(index)), index=index)
    benchmark = pd.Series(rng.normal(0.0002, 0.012, len(index)), index=index)
    first = paired_block_bootstrap(
        strategy, benchmark, n_samples=200, block_size=10, seed=123
    )
    second = paired_block_bootstrap(
        strategy, benchmark, n_samples=200, block_size=10, seed=123
    )
    pd.testing.assert_frame_equal(first.distributions, second.distributions)
    assert first.distributions.shape == (200, 10)
    assert first.fan.shape == (300, 5)


def test_paired_bootstrap_preserves_identical_relative_paths() -> None:
    rng = np.random.default_rng(22)
    returns = pd.Series(rng.normal(0.0002, 0.01, 250))
    result = paired_block_bootstrap(
        returns, returns, n_samples=100, block_size=15, seed=9
    )
    np.testing.assert_allclose(
        result.distributions["annual_return_difference"], 0, atol=1e-14
    )
    assert result.summary["probability_strategy_outperforms_wealth"] == 0.0

