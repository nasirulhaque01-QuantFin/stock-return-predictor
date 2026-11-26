from __future__ import annotations

import numpy as np
import pandas as pd

from stock_return_predictor.features import TARGET_COLUMN, build_features


def test_target_is_executable_next_open_to_open(synthetic_prices: pd.DataFrame) -> None:
    dataset, features = build_features(synthetic_prices)
    decision_date = dataset.index[10]
    location = synthetic_prices.index.get_loc(decision_date)
    expected = (
        synthetic_prices["Open"].iloc[location + 2]
        / synthetic_prices["Open"].iloc[location + 1]
        - 1
    )
    assert dataset.loc[decision_date, TARGET_COLUMN] == expected
    assert len(features) >= 25
    assert dataset[features].notna().all().all()


def test_future_prices_cannot_change_past_features(synthetic_prices: pd.DataFrame) -> None:
    original, features = build_features(synthetic_prices)
    cutoff = original.index[len(original) // 2]
    changed = synthetic_prices.copy()
    changed.loc[changed.index > cutoff, ["Open", "High", "Low", "Close"]] *= 5
    changed.loc[changed.index > cutoff, "Volume"] *= 10
    rebuilt, _ = build_features(changed)
    pd.testing.assert_series_equal(
        original.loc[cutoff, features],
        rebuilt.loc[cutoff, features],
        check_names=False,
    )


def test_all_feature_values_are_finite(synthetic_prices: pd.DataFrame) -> None:
    dataset, features = build_features(synthetic_prices)
    assert np.isfinite(dataset[features].to_numpy()).all()

