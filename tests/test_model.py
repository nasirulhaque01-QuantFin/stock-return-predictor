from __future__ import annotations

import pandas as pd

from stock_return_predictor.features import TARGET_COLUMN, build_features
from stock_return_predictor.model import walk_forward_forest


def test_walk_forward_forecasts_only_the_held_out_tail(
    synthetic_prices: pd.DataFrame,
) -> None:
    dataset, features = build_features(synthetic_prices)
    result = walk_forward_forest(
        dataset,
        features,
        TARGET_COLUMN,
        test_fraction=0.2,
        embargo=2,
        cv_splits=3,
        search_iterations=2,
        refit_every=100,
        n_estimators=20,
        seed=4,
        n_jobs=1,
    )
    assert result.predictions.index[0] == dataset.index[result.test_start]
    assert result.predictions.index[-1] == dataset.index[-1]
    assert len(result.predictions) == len(dataset) - result.test_start
    assert result.predictions.notna().all()
    assert set(result.importances.index) == set(features)

