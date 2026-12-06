from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.feature_experiment import (
    FeatureConfiguration,
    add_origin_available_features,
)
from src.forecast import get_forecast_day, predict_day
from src.modeling import build_random_forest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
RESULTS_PATH = PROJECT_ROOT / "results" / "final_feature_validation.csv"
VALIDATION_START = pd.Timestamp("2012-10-09")
VALIDATION_END = pd.Timestamp("2012-11-05")
TRAINING_END = VALIDATION_START - pd.Timedelta(days=1)
MODEL_CONFIG = {"n_estimators": 100, "max_depth": 15}
CURRENT_MODEL_NAME = "Current Random Forest"
CANDIDATE_MODEL_NAME = "Random Forest without lag_168"
MORNING_PEAK_HOURS = (7, 8, 9)
EVENING_PEAK_HOURS = (16, 17, 18, 19)

CURRENT_CONFIGURATION = FeatureConfiguration(
    name=CURRENT_MODEL_NAME,
    description="Existing features including lag_24 and lag_168.",
)
CANDIDATE_CONFIGURATION = FeatureConfiguration(
    name=CANDIDATE_MODEL_NAME,
    description="Existing features with lag_168 removed; lag_24 retained.",
    excluded_features=("lag_168",),
)
CONFIGURATIONS = (CURRENT_CONFIGURATION, CANDIDATE_CONFIGURATION)


def load_validation_data() -> pd.DataFrame:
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


def split_chronological_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    if data.empty:
        raise ValueError("No observations are available for the experiment.")
    if data["dteday"].max() > VALIDATION_END:
        raise ValueError("Rows after Nov 5, 2012 are not allowed.")

    training_data = data[data["dteday"] < VALIDATION_START].copy()
    validation_dates = pd.date_range(
        VALIDATION_START,
        VALIDATION_END,
        freq="D",
    )
    available_dates = pd.DatetimeIndex(data["dteday"].drop_duplicates())
    if not validation_dates.isin(available_dates).all():
        raise ValueError("Data does not cover every validation date.")
    if training_data.empty or training_data["dteday"].max() > TRAINING_END:
        raise ValueError("Training data must end on or before Oct 8, 2012.")
    return training_data, validation_dates


def build_common_sample(
    actuals: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    if not predictions:
        raise ValueError("At least one prediction series is required.")
    if actuals["datetime"].duplicated().any():
        raise ValueError("Actuals must be unique by timestamp.")

    common = actuals[["datetime", "actual_cnt"]].copy()
    prediction_columns = []
    for model_name, model_predictions in predictions.items():
        if model_predictions["datetime"].duplicated().any():
            raise ValueError(f"{model_name} predictions contain duplicate times.")
        prediction_column = f"prediction_{len(prediction_columns)}"
        common = common.merge(
            model_predictions[["datetime", "predicted_cnt"]].rename(
                columns={"predicted_cnt": prediction_column}
            ),
            on="datetime",
            how="left",
            validate="one_to_one",
        )
        prediction_columns.append(prediction_column)

    return common.dropna(
        subset=["actual_cnt", *prediction_columns]
    ).reset_index(drop=True)


def _calculate_metrics(
    common_sample: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    fit_seconds: dict[str, float],
    rolling_seconds: dict[str, float],
    actual_observations: int,
    forecast_hours: int,
) -> pd.DataFrame:
    if common_sample.empty:
        raise ValueError("No common observed timestamps are available for scoring.")

    rows = []
    for index, (model_name, model_predictions) in enumerate(predictions.items()):
        prediction_column = f"prediction_{index}"
        scored = common_sample.copy()
        scored["predicted_cnt"] = scored[prediction_column]
        errors = scored["predicted_cnt"] - scored["actual_cnt"]
        morning = scored[
            scored["datetime"].dt.hour.isin(MORNING_PEAK_HOURS)
        ]
        evening = scored[
            scored["datetime"].dt.hour.isin(EVENING_PEAK_HOURS)
        ]
        rows.append({
            "configuration": model_name,
            "feature_columns": "|".join(
                CONFIGURATION_BY_NAME[model_name].feature_columns
            ),
            "n_estimators": MODEL_CONFIG["n_estimators"],
            "max_depth": MODEL_CONFIG["max_depth"],
            "training_end": TRAINING_END.date(),
            "validation_start": VALIDATION_START.date(),
            "validation_end": VALIDATION_END.date(),
            "forecast_days": (VALIDATION_END - VALIDATION_START).days + 1,
            "forecast_hours": forecast_hours,
            "predicted_hours": int(
                model_predictions["predicted_cnt"].notna().sum()
            ),
            "prediction_coverage_pct": round(
                100 * model_predictions["predicted_cnt"].notna().sum()
                / forecast_hours,
                2,
            ),
            "actual_observations": actual_observations,
            "scored_observations": len(scored),
            "MAE": round(
                float(mean_absolute_error(
                    scored["actual_cnt"],
                    scored["predicted_cnt"],
                )),
                2,
            ),
            "RMSE": round(
                float(np.sqrt(mean_squared_error(
                    scored["actual_cnt"],
                    scored["predicted_cnt"],
                ))),
                2,
            ),
            "morning_peak_hours": "07:00-09:00",
            "morning_peak_observations": len(morning),
            "morning_peak_MAE": round(
                float(mean_absolute_error(
                    morning["actual_cnt"],
                    morning["predicted_cnt"],
                )),
                2,
            ),
            "evening_peak_hours": "16:00-19:00",
            "evening_peak_observations": len(evening),
            "evening_peak_MAE": round(
                float(mean_absolute_error(
                    evening["actual_cnt"],
                    evening["predicted_cnt"],
                )),
                2,
            ),
            "bias": round(float(errors.mean()), 2),
            "fit_seconds": round(fit_seconds[model_name], 2),
            "rolling_seconds": round(rolling_seconds[model_name], 2),
            "runtime_seconds": round(
                fit_seconds[model_name] + rolling_seconds[model_name],
                2,
            ),
        })
    return pd.DataFrame(rows)


CONFIGURATION_BY_NAME = {
    configuration.name: configuration
    for configuration in CONFIGURATIONS
}


def run_final_validation(data: pd.DataFrame) -> pd.DataFrame:
    training_data, validation_dates = split_chronological_data(data)
    actual_lookup = data.set_index("datetime")["cnt"]
    expected_timestamps = pd.DatetimeIndex([
        timestamp
        for forecast_date in validation_dates
        for timestamp in pd.date_range(forecast_date, periods=24, freq="h")
    ])
    actuals = pd.DataFrame({
        "datetime": expected_timestamps,
        "actual_cnt": actual_lookup.reindex(expected_timestamps).to_numpy(),
    })
    actual_observations = int(actuals["actual_cnt"].notna().sum())
    predictions_by_model = {}
    fit_seconds = {}
    rolling_seconds = {}

    for configuration in CONFIGURATIONS:
        fit_start = time.perf_counter()
        training_features = add_origin_available_features(
            training_data,
            data,
            configuration,
        )
        model = build_random_forest(
            MODEL_CONFIG,
            excluded_features=configuration.excluded_features,
        )
        model.fit(
            training_features[configuration.feature_columns],
            training_data["cnt"],
        )
        fit_seconds[configuration.name] = time.perf_counter() - fit_start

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
        rolling_seconds[configuration.name] = time.perf_counter() - rolling_start
        predictions_by_model[configuration.name] = pd.concat(
            daily_predictions,
            ignore_index=True,
        )

        if len(predictions_by_model[configuration.name]) != len(expected_timestamps):
            raise AssertionError("Each validation day must produce 24 predictions.")
        if not pd.DatetimeIndex(
            predictions_by_model[configuration.name]["datetime"]
        ).equals(expected_timestamps):
            raise AssertionError("Forecast timestamps are not aligned.")

    common_sample = build_common_sample(actuals, predictions_by_model)
    results = _calculate_metrics(
        common_sample,
        predictions_by_model,
        fit_seconds,
        rolling_seconds,
        actual_observations,
        len(expected_timestamps),
    )
    if results["scored_observations"].nunique() != 1:
        raise AssertionError("Both models must use the same scored timestamps.")
    return results


def main() -> None:
    data = load_validation_data()
    results = run_final_validation(data)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    print(f"Training ends: {TRAINING_END.date()}")
    print(f"Validation period: {VALIDATION_START.date()} to {VALIDATION_END.date()}")
    print("Final test-period rows used: 0")
    print("Target-day actual/weather features used: 0")
    print("\n--- Final Chronological Feature Validation ---")
    print(results.to_string(index=False))
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
