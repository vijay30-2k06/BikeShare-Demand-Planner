from collections.abc import Mapping, Sequence

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "yr",
    "holiday",
    "workingday",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "lag_24",
    "lag_168",
]

CATEGORICAL_FEATURES = ["season", "weekday"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
HISTORICAL_RF_VERSION = "historical-lag24-lag168"
HISTORICAL_RF_DISPLAY_NAME = "Random Forest (historical: lag_24 + lag_168)"
HISTORICAL_RF_FEATURES = tuple(ALL_FEATURES)
SELECTED_RF_VERSION = "selected-lag24-only"
SELECTED_RF_DISPLAY_NAME = "Random Forest candidate (lag_24, no lag_168)"
SELECTED_RF_EXCLUDED_FEATURES = ("lag_168",)
SELECTED_RF_FEATURES = tuple(
    feature
    for feature in HISTORICAL_RF_FEATURES
    if feature not in SELECTED_RF_EXCLUDED_FEATURES
)
SELECTED_RF_CONFIG = {"n_estimators": 100, "max_depth": 15}


def build_random_forest(
    config: Mapping[str, int],
    additional_numeric_features: Sequence[str] = (),
    additional_categorical_features: Sequence[str] = (),
    excluded_features: Sequence[str] = (),
) -> Pipeline:
    excluded = set(excluded_features)
    unknown_exclusions = excluded.difference(ALL_FEATURES)
    if unknown_exclusions:
        raise ValueError(
            f"Cannot exclude unknown base features: {sorted(unknown_exclusions)}"
        )

    numeric_features = [
        feature for feature in NUMERIC_FEATURES if feature not in excluded
    ] + list(additional_numeric_features)
    categorical_features = [
        feature for feature in CATEGORICAL_FEATURES if feature not in excluded
    ] + list(additional_categorical_features)
    selected_features = numeric_features + categorical_features
    if len(set(selected_features)) != len(selected_features):
        raise ValueError("Random Forest features must be unique.")
    if not numeric_features or not categorical_features:
        raise ValueError("Random Forest requires numeric and categorical features.")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=config["n_estimators"],
                    max_depth=config["max_depth"],
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_selected_random_forest() -> Pipeline:
    """Build the selected 100-tree model without the previous-week lag."""
    return build_random_forest(
        SELECTED_RF_CONFIG,
        excluded_features=SELECTED_RF_EXCLUDED_FEATURES,
    )
