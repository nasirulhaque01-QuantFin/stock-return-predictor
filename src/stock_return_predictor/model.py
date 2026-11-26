from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit


@dataclass
class ForecastResult:
    predictions: pd.Series
    historical_mean: pd.Series
    importances: pd.Series
    best_params: dict[str, object]
    cv_results: pd.DataFrame
    test_start: int


def _forest(seed: int, n_jobs: int, n_estimators: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        criterion="squared_error",
        bootstrap=True,
        random_state=seed,
        n_jobs=n_jobs,
    )


def tune_forest(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    cv_splits: int,
    embargo: int,
    iterations: int,
    n_estimators: int,
    seed: int,
    n_jobs: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    splitter = TimeSeriesSplit(n_splits=cv_splits, gap=embargo)
    search_space = {
        "max_depth": [3, 5, 8, 12, None],
        "min_samples_leaf": [3, 5, 10, 20, 40],
        "max_features": [0.4, 0.6, 0.8, 1.0],
        "min_samples_split": [2, 10, 30],
    }
    search = RandomizedSearchCV(
        estimator=_forest(seed, n_jobs, n_estimators),
        param_distributions=search_space,
        n_iter=iterations,
        scoring="neg_mean_squared_error",
        cv=splitter,
        random_state=seed,
        n_jobs=n_jobs,
        refit=True,
        return_train_score=True,
    )
    search.fit(X, y)
    columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "params",
    ]
    results = pd.DataFrame(search.cv_results_).loc[:, columns].sort_values("rank_test_score")
    return dict(search.best_params_), results


def walk_forward_forest(
    dataset: pd.DataFrame,
    feature_names: list[str],
    target_name: str,
    *,
    test_fraction: float,
    embargo: int,
    cv_splits: int,
    search_iterations: int,
    refit_every: int,
    n_estimators: int,
    seed: int,
    n_jobs: int,
) -> ForecastResult:
    n = len(dataset)
    test_start = int(np.floor(n * (1 - test_fraction)))
    initial_train_end = test_start - embargo
    if initial_train_end < 250:
        raise ValueError("Insufficient training data after split and embargo")

    X = dataset.loc[:, feature_names]
    y = dataset[target_name]
    best_params, cv_results = tune_forest(
        X.iloc[:initial_train_end],
        y.iloc[:initial_train_end],
        cv_splits=cv_splits,
        embargo=embargo,
        iterations=search_iterations,
        n_estimators=n_estimators,
        seed=seed,
        n_jobs=n_jobs,
    )

    predictions: list[pd.Series] = []
    mean_predictions: list[pd.Series] = []
    importances: list[np.ndarray] = []
    for start in range(test_start, n, refit_every):
        stop = min(start + refit_every, n)
        train_end = start - embargo
        model = _forest(seed, n_jobs, n_estimators).set_params(**best_params)
        model.fit(X.iloc[:train_end], y.iloc[:train_end])
        block_index = X.index[start:stop]
        predictions.append(
            pd.Series(model.predict(X.iloc[start:stop]), index=block_index, name="forecast")
        )
        mean_predictions.append(
            pd.Series(float(y.iloc[:train_end].mean()), index=block_index, name="historical_mean")
        )
        importances.append(model.feature_importances_)

    return ForecastResult(
        predictions=pd.concat(predictions),
        historical_mean=pd.concat(mean_predictions),
        importances=pd.Series(
            np.mean(np.vstack(importances), axis=0), index=feature_names, name="importance"
        ).sort_values(ascending=False),
        best_params=best_params,
        cv_results=cv_results,
        test_start=test_start,
    )

