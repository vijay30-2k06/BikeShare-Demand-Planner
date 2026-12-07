from __future__ import annotations

from collections.abc import Mapping

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.modeling import SELECTED_RF_FEATURES


FEATURE_COLUMNS = tuple(SELECTED_RF_FEATURES)
NUMERIC_FEATURES = tuple(
    feature
    for feature in FEATURE_COLUMNS
    if feature not in ("season", "weekday")
)
CATEGORICAL_FEATURES = ("season", "weekday")

HIST_GRADIENT_CONFIGURATIONS = (
    {
        "name": "HGB lr=0.05 iter=100 leaves=15",
        "learning_rate": 0.05,
        "max_iter": 100,
        "max_leaf_nodes": 15,
    },
    {
        "name": "HGB lr=0.10 iter=200 leaves=31",
        "learning_rate": 0.10,
        "max_iter": 200,
        "max_leaf_nodes": 31,
    },
    {
        "name": "HGB lr=0.08 iter=300 leaves=63",
        "learning_rate": 0.08,
        "max_iter": 300,
        "max_leaf_nodes": 63,
    },
)

HIST_GRADIENT_MODEL_NAME = "HistGradientBoosting (lag_24, no lag_168)"
SELECTED_HIST_GRADIENT_CONFIG = {
    "name": "HGB lr=0.10 iter=200 leaves=31",
    "learning_rate": 0.10,
    "max_iter": 200,
    "max_leaf_nodes": 31,
}


def build_hist_gradient_model(
    config: Mapping[str, object],
) -> Pipeline:
    required_parameters = {
        "learning_rate",
        "max_iter",
        "max_leaf_nodes",
    }
    missing_parameters = required_parameters.difference(config)
    if missing_parameters:
        raise ValueError(
            f"Missing HistGradientBoosting parameters: {sorted(missing_parameters)}."
        )
    learning_rate = config["learning_rate"]
    max_iter = config["max_iter"]
    max_leaf_nodes = config["max_leaf_nodes"]
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be a positive number.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if (
        isinstance(max_leaf_nodes, bool)
        or not isinstance(max_leaf_nodes, int)
        or max_leaf_nodes < 2
    ):
        raise ValueError("max_leaf_nodes must be an integer of at least two.")
    if "lag_168" in FEATURE_COLUMNS:
        raise AssertionError("The HistGradientBoosting features must exclude lag_168.")
    if "lag_24" not in FEATURE_COLUMNS:
        raise AssertionError("The HistGradientBoosting features must retain lag_24.")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False,
                        ),
                    ),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ],
        sparse_threshold=0,
    )
    estimator = HistGradientBoostingRegressor(
        learning_rate=float(learning_rate),
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        early_stopping=False,
        random_state=42,
    )
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])
