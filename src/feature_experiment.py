from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.forecast import get_forecast_day, predict_day
from src.modeling import ALL_FEATURES, build_random_forest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
TUNING_PATH = PROJECT_ROOT / "results" / "model_tuning_results.csv"
RESULTS_PATH = PROJECT_ROOT / "results" / "feature_experiment_results.csv"
VALIDATION_START = pd.Timestamp("2012-11-06")
VALIDATION_END = pd.Timestamp("2012-12-03")
ROLLING_MEAN_24H = "history_mean_24h"
ROLLING_MEAN_168H = "history_mean_168h"
HOUR_WEEKDAY_INTERACTION = "hour_weekday"
ADDITIONAL_NUMERIC_FEATURES = (ROLLING_MEAN_24H, ROLLING_MEAN_168H)
ADDITIONAL_CATEGORICAL_FEATURES = (HOUR_WEEKDAY_INTERACTION,)
MORNING_PEAK_HOURS = (7, 8, 9)
EVENING_PEAK_HOURS = (16, 17, 18, 19)


@dataclass(frozen=True)
class FeatureConfiguration:
    name: str
    description: str
    excluded_features: tuple[str, ...] = ()
    additional_numeric_features: tuple[str, ...] = ()
    additional_categorical_features: tuple[str, ...] = ()

    @property
    def feature_columns(self) -> list[str]:
        return [
            feature for feature in ALL_FEATURES
            if feature not in self.excluded_features
        ] + list(self.additional_numeric_features) + list(
            self.additional_categorical_features
        )


CONFIGURATIONS = (
    FeatureConfiguration(
        name="Current Random Forest",
        description="Existing calendar, lag-24, and lag-168 features.",
    ),
    FeatureConfiguration(
        name="Without previous-day same-hour lag",
        description="Ablation: remove lag-24 while keeping lag-168.",
        excluded_features=("lag_24",),
    ),
    FeatureConfiguration(
        name="Without previous-week same-hour lag",
        description="Ablation: remove lag-168 while keeping lag-24.",
        excluded_features=("lag_168",),
    ),
    FeatureConfiguration(
        name="With rolling historical averages",
        description="Add mean demand from the previous 24 and 168 hours.",
        additional_numeric_features=ADDITIONAL_NUMERIC_FEATURES,
    ),
    FeatureConfiguration(
        name="With hour-weekday interaction",
        description="Add a categorical hour-by-weekday combination.",
        additional_categorical_features=ADDITIONAL_CATEGORICAL_FEATURES,
    ),
    FeatureConfiguration(
        name="Rolling averages and hour-weekday interaction",
        description="Add both historical means and the hour-weekday combination.",
        additional_numeric_features=ADDITIONAL_NUMERIC_FEATURES,
        additional_categorical_features=ADDITIONAL_CATEGORICAL_FEATURES,
    ),
)


def load_experiment_data() -> pd.DataFrame:
    raw_data = pd.read_csv(
        DATA_PATH,
        usecols=[
            "dteday",
            "hr",
            "mnth",
            "season",
            "yr",
            "holiday",
            "weekday",
            "workingday",
            "cnt",
        ],
        parse_dates=["dteday"],
    )
    data = raw_data[raw_data["dteday"] <= VALIDATION_END].copy()
    if data["dteday"].max() > VALIDATION_END:
        raise ValueError("Data after the validation period must not be used.")

    data["datetime"] = data["dteday"] + pd.to_timedelta(data["hr"], unit="h")
    data = data.sort_values("datetime").reset_index(drop=True)
    data["hour_sin"] = np.sin(2 * np.pi * data["hr"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hr"] / 24)
    data["month_sin"] = np.sin(2 * np.pi * data["mnth"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["mnth"] / 12)

    demand_lookup = data.set_index("datetime")["cnt"]
    data["lag_24"] = demand_lookup.reindex(
        data["datetime"] - pd.Timedelta(hours=24)
    ).to_numpy()
    data["lag_168"] = demand_lookup.reindex(
        data["datetime"] - pd.Timedelta(hours=168)
    ).to_numpy()
    return data


def add_origin_available_features(
    rows: pd.DataFrame,
    historical_data: pd.DataFrame,
    configuration: FeatureConfiguration,
) -> pd.DataFrame:
    featured = rows.copy()
    if configuration.additional_categorical_features:
        featured[HOUR_WEEKDAY_INTERACTION] = (
            "weekday_"
            + featured["weekday"].astype(int).astype(str)
            + "_hour_"
            + featured["hr"].astype(int).map(lambda hour: f"{hour:02d}")
        )

    if configuration.additional_numeric_features:
        demand_lookup = historical_data.set_index("datetime")["cnt"].sort_index()
        rolling_values = {}
        for forecast_date in pd.DatetimeIndex(
            pd.to_datetime(featured["dteday"]).dt.normalize().unique()
        ):
            origin_history = demand_lookup[demand_lookup.index < forecast_date]
            rolling_values[forecast_date] = {}
            for window, feature_name in (
                (24, ROLLING_MEAN_24H),
                (168, ROLLING_MEAN_168H),
            ):
                history_timestamps = pd.date_range(
                    end=forecast_date - pd.Timedelta(hours=1),
                    periods=window,
                    freq="h",
                )
                rolling_values[forecast_date][feature_name] = (
                    origin_history.reindex(history_timestamps).mean()
                )

        date_values = pd.to_datetime(featured["dteday"]).dt.normalize()
        for feature_name in configuration.additional_numeric_features:
            featured[feature_name] = date_values.map(
                {
                    date: values[feature_name]
                    for date, values in rolling_values.items()
                }
            )

    if "cnt" in configuration.feature_columns:
        raise ValueError("Target demand cannot be included as a model feature.")
    return featured


def _validate_feature_columns(
    configuration: FeatureConfiguration,
    training_rows: pd.DataFrame,
) -> None:
    missing_features = set(configuration.feature_columns).difference(
        training_rows.columns
    )
    if missing_features:
        raise ValueError(
            f"Feature values are missing: {sorted(missing_features)}"
        )


def _score_predictions(
    configuration: FeatureConfiguration,
    predictions: pd.DataFrame,
    common_timestamps: pd.DataFrame,
    fit_seconds: float,
    rolling_seconds: float,
    n_estimators: int,
    max_depth: int,
) -> dict:
    scored = common_timestamps[["datetime", "actual_cnt"]].merge(
        predictions[["datetime", "predicted_cnt"]],
        on="datetime",
        how="left",
        validate="one_to_one",
    ).dropna(subset=["actual_cnt", "predicted_cnt"])

    morning = scored[scored["datetime"].dt.hour.isin(MORNING_PEAK_HOURS)]
    evening = scored[scored["datetime"].dt.hour.isin(EVENING_PEAK_HOURS)]
    actual = scored["actual_cnt"]
    predicted = scored["predicted_cnt"]

    return {
        "configuration": configuration.name,
        "feature_description": configuration.description,
        "feature_columns": "|".join(configuration.feature_columns),
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "training_end": (VALIDATION_START - pd.Timedelta(days=1)).date(),
        "validation_start": VALIDATION_START.date(),
        "validation_end": VALIDATION_END.date(),
        "forecast_days": (VALIDATION_END - VALIDATION_START).days + 1,
        "forecast_hours": len(predictions),
        "predicted_hours": int(predictions["predicted_cnt"].notna().sum()),
        "prediction_coverage_pct": round(
            100 * predictions["predicted_cnt"].notna().mean(),
            2,
        ),
        "scored_observations": len(scored),
        "MAE": round(float(mean_absolute_error(actual, predicted)), 2),
        "RMSE": round(
            float(np.sqrt(mean_squared_error(actual, predicted))),
            2,
        ),
        "bias": round(float((predicted - actual).mean()), 2),
        "morning_peak_hours": "07:00-09:00",
        "morning_peak_observations": len(morning),
        "morning_peak_MAE": round(
            float(mean_absolute_error(morning["actual_cnt"], morning["predicted_cnt"])),
            2,
        ),
        "evening_peak_hours": "16:00-19:00",
        "evening_peak_observations": len(evening),
        "evening_peak_MAE": round(
            float(mean_absolute_error(evening["actual_cnt"], evening["predicted_cnt"])),
            2,
        ),
        "fit_seconds": round(fit_seconds, 2),
        "rolling_seconds": round(rolling_seconds, 2),
        "runtime_seconds": round(fit_seconds + rolling_seconds, 2),
    }


def run_feature_experiment(
    data: pd.DataFrame,
    configurations: tuple[FeatureConfiguration, ...] = CONFIGURATIONS,
    model_config: dict[str, int] | None = None,
) -> pd.DataFrame:
    if model_config is None:
        tuning_results = pd.read_csv(TUNING_PATH).sort_values(
            ["MAE", "RMSE", "runtime_seconds"]
        )
        best = tuning_results.iloc[0]
        model_config = {
            "n_estimators": int(best["n_estimators"]),
            "max_depth": int(best["max_depth"]),
        }

    validation_dates = pd.date_range(
        VALIDATION_START,
        VALIDATION_END,
        freq="D",
    )
    if data["dteday"].max() > VALIDATION_END:
        raise ValueError("Rows after validation end are not allowed.")
    training_data = data[data["dteday"] < VALIDATION_START].copy()
    if training_data.empty or training_data["dteday"].max() >= VALIDATION_START:
        raise ValueError("Training data must end before validation starts.")

    actual_lookup = data.set_index("datetime")["cnt"]
    expected_timestamps = pd.DatetimeIndex([
        timestamp
        for forecast_date in validation_dates
        for timestamp in pd.date_range(forecast_date, periods=24, freq="h")
    ])
    target_actuals = actual_lookup.reindex(expected_timestamps)
    common_timestamps = pd.DataFrame({
        "datetime": expected_timestamps,
        "actual_cnt": target_actuals.to_numpy(),
    }).dropna(subset=["actual_cnt"])
    if common_timestamps.empty:
        raise ValueError("Validation period has no observed actual demand.")

    result_rows = []
    for configuration in configurations:
        fit_start = time.perf_counter()
        training_features = add_origin_available_features(
            training_data,
            data,
            configuration,
        )
        _validate_feature_columns(configuration, training_features)
        model = build_random_forest(
            model_config,
            additional_numeric_features=configuration.additional_numeric_features,
            additional_categorical_features=(
                configuration.additional_categorical_features
            ),
            excluded_features=configuration.excluded_features,
        )
        model.fit(
            training_features[configuration.feature_columns],
            training_data["cnt"],
        )
        fit_seconds = time.perf_counter() - fit_start

        rolling_start = time.perf_counter()
        daily_predictions = []
        for forecast_date in validation_dates:
            forecast_rows, _ = get_forecast_day(data, forecast_date)
            forecast_rows = add_origin_available_features(
                forecast_rows,
                data,
                configuration,
            )
            predicted = predict_day(
                model,
                forecast_rows,
                feature_columns=configuration.feature_columns,
            )
            daily_predictions.append(
                predicted[["datetime", "predicted_cnt"]].copy()
            )

        predictions = pd.concat(daily_predictions, ignore_index=True)
        rolling_seconds = time.perf_counter() - rolling_start
        if len(predictions) != len(expected_timestamps):
            raise AssertionError("Each validation day must have 24 predictions.")
        if not pd.DatetimeIndex(predictions["datetime"]).equals(
            expected_timestamps
        ):
            raise AssertionError("Validation predictions are not timestamp-aligned.")

        result_rows.append(_score_predictions(
            configuration,
            predictions,
            common_timestamps,
            fit_seconds,
            rolling_seconds,
            model_config["n_estimators"],
            model_config["max_depth"],
        ))

    results = pd.DataFrame(result_rows)
    if results["scored_observations"].nunique() != 1:
        raise AssertionError("All feature configurations must use paired targets.")
    return results


def main() -> None:
    data = load_experiment_data()
    results = run_feature_experiment(data)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    print(f"Training ends: {(VALIDATION_START - pd.Timedelta(days=1)).date()}")
    print(f"Validation period: {VALIDATION_START.date()} to {VALIDATION_END.date()}")
    print("Final test-period rows used: 0")
    print("Target-day weather inputs used: 0")
    print("\n--- Random Forest Feature Experiments ---")
    print(results.to_string(index=False))
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
