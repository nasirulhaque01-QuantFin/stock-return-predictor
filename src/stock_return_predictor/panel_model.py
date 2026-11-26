from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import BaseCrossValidator, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class PurgedDateSplit(BaseCrossValidator):
    """Expanding validation folds that never split observations from one date."""

    def __init__(self, n_splits: int = 4, gap: int = 2):
        self.n_splits = n_splits
        self.gap = gap

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("PurgedDateSplit requires decision dates through groups")
        dates = pd.Index(groups)
        unique_dates = dates.unique().sort_values()
        test_size = len(unique_dates) // (self.n_splits + 1)
        if test_size < 1:
            raise ValueError("Too few unique dates for the requested folds")
        for fold in range(self.n_splits):
            test_start = len(unique_dates) - (self.n_splits - fold) * test_size
            test_stop = test_start + test_size
            train_stop = test_start - self.gap
            train_dates = unique_dates[:train_stop]
            test_dates = unique_dates[test_start:test_stop]
            yield np.flatnonzero(dates.isin(train_dates)), np.flatnonzero(dates.isin(test_dates))


@dataclass
class PanelForecastResult:
    predictions: pd.DataFrame
    importances: pd.Series
    best_rf_params: dict[str, object]
    best_ridge_params: dict[str, object]
    cv_results: pd.DataFrame
    test_start_date: pd.Timestamp


def _date_weights(index: pd.MultiIndex) -> np.ndarray:
    dates = index.get_level_values("decision_date")
    counts = pd.Series(dates).map(pd.Series(dates).value_counts()).to_numpy(dtype=float)
    return 1.0 / counts


def walk_forward_panel(
    panel: pd.DataFrame,
    features: list[str],
    target: str,
    *,
    test_fraction: float,
    embargo_dates: int,
    cv_splits: int,
    search_iterations: int,
    refit_every: int,
    n_estimators: int,
    seed: int,
    n_jobs: int,
) -> PanelForecastResult:
    dates = panel.index.get_level_values("decision_date").unique().sort_values()
    test_pos = int(np.floor(len(dates) * (1 - test_fraction)))
    test_start_date = dates[test_pos]
    initial_train_dates = dates[: test_pos - embargo_dates]
    initial = panel.loc[panel.index.get_level_values("decision_date").isin(initial_train_dates)]
    splitter = PurgedDateSplit(cv_splits, embargo_dates)
    groups = initial.index.get_level_values("decision_date")

    forest = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=n_jobs,
        bootstrap=True,
    )
    search = RandomizedSearchCV(
        forest,
        {
            "max_depth": [3, 5, 8, None],
            "min_samples_leaf": [10, 25, 50, 100],
            "max_features": [0.35, 0.6, 1.0],
            "min_samples_split": [2, 20, 50],
        },
        n_iter=search_iterations,
        scoring="neg_mean_squared_error",
        cv=splitter,
        random_state=seed,
        n_jobs=n_jobs,
        refit=False,
        return_train_score=True,
    )
    search.fit(
        initial[features],
        initial[target],
        groups=groups,
        sample_weight=_date_weights(initial.index),
    )
    ridge = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": [0.1, 1.0, 10.0, 100.0, 1_000.0]},
        scoring="neg_mean_squared_error",
        cv=splitter,
        n_jobs=n_jobs,
        refit=False,
    )
    ridge.fit(initial[features], initial[target], groups=groups)

    rf_params = dict(search.best_params_)
    ridge_params = dict(ridge.best_params_)
    cv_results = pd.DataFrame(search.cv_results_)[
        ["rank_test_score", "mean_test_score", "std_test_score", "params"]
    ].sort_values("rank_test_score")

    outputs: list[pd.DataFrame] = []
    importances: list[np.ndarray] = []
    test_dates = dates[test_pos:]
    for start in range(0, len(test_dates), refit_every):
        block_dates = test_dates[start : start + refit_every]
        first_position = dates.get_loc(block_dates[0])
        train_dates = dates[: first_position - embargo_dates]
        train = panel.loc[panel.index.get_level_values("decision_date").isin(train_dates)]
        test = panel.loc[panel.index.get_level_values("decision_date").isin(block_dates)]

        rf_model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=seed,
            n_jobs=n_jobs,
            bootstrap=True,
            **rf_params,
        )
        rf_model.fit(
            train[features], train[target], sample_weight=_date_weights(train.index)
        )
        ridge_model: BaseEstimator = make_pipeline(StandardScaler(), Ridge())
        ridge_model.set_params(**ridge_params)
        ridge_model.fit(train[features], train[target])
        predicted = test[[target, "volatility_21", "momentum_21", "market_volatility_21"]].copy()
        predicted["rf_forecast"] = rf_model.predict(test[features])
        predicted["ridge_forecast"] = ridge_model.predict(test[features])
        outputs.append(predicted)
        importances.append(rf_model.feature_importances_)

    return PanelForecastResult(
        predictions=pd.concat(outputs).sort_index(),
        importances=pd.Series(
            np.mean(np.vstack(importances), axis=0), index=features, name="importance"
        ).sort_values(ascending=False),
        best_rf_params=rf_params,
        best_ridge_params=ridge_params,
        cv_results=cv_results,
        test_start_date=test_start_date,
    )
