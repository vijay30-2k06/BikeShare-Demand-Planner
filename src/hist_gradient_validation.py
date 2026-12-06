from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline

from src.forecast import get_forecast_day, predict_day
from src.hist_gradient_model import (
    FEATURE_COLUMNS,
    HIST_GRADIENT_CONFIGURATIONS,
    build_hist_gradient_model,
)
from src.modeling import (
    SELECTED_RF_CONFIG,
    build_selected_random_forest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
RESULTS_PATH = PROJECT_ROOT / "results" / "hist_gradient_experiment_results.csv"
LATEST_ALLOWED_DATE = pd.Timestamp("2012-12-03")
MORNING_PEAK_HOURS = (7, 8, 9)
EVENING_PEAK_HOURS = (16, 17, 18, 19)
RANDOM_FOREST_NAME = "Selected Random Forest (lag_24, no lag_168)"
FORBIDDEN_INPUT_COLUMNS = {
    "casual",
    "registered",
    "lag_168",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
}


@dataclass(frozen=True)
class ValidationFold:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    status: str


VALIDATION_FOLDS = (
    ValidationFold(
        name="earlier_2012-09-11_to_2012-10-08",
        start=pd.Timestamp("2012-09-11"),
        end=pd.Timestamp("2012-10-08"),
        status="Earlier fold; not used in the prior feature-selection experiments.",
    ),
    ValidationFold(
        name="previous_2012-10-09_to_2012-11-05",
        start=pd.Timestamp("2012-10-09"),
        end=pd.Timestamp("2012-11-05"),
        status="Previously used for Random Forest feature selection.",
    ),
    ValidationFold(
        name="previous_2012-11-06_to_2012-12-03",
        start=pd.Timestamp("2012-11-06"),
        end=pd.Timestamp("2012-12-03"),
        status=(
            "Previously used for Random Forest feature selection and "
            "original Random Forest hyperparameter tuning."
        ),
    ),
)


def load_validation_data() -> pd.DataFrame:
    data = pd.read_csv(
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
    data = data[data["dteday"] <= LATEST_ALLOWED_DATE].copy()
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
    return data


def split_chronological_data(
    data: pd.DataFrame,
    fold: ValidationFold,
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    if data.empty:
        raise ValueError("No observations are available for the experiment.")
    if "dteday" not in data or "datetime" not in data or "cnt" not in data:
        raise ValueError("Experiment data must include dteday, datetime, and cnt.")
    if data["datetime"].duplicated().any():
        raise ValueError("Experiment data must be unique by timestamp.")
    forbidden = FORBIDDEN_INPUT_COLUMNS.intersection(data.columns)
    if forbidden:
        raise ValueError(
            f"Experiment data includes forbidden inputs: {sorted(forbidden)}."
        )
    if data["dteday"].max() > LATEST_ALLOWED_DATE:
        raise ValueError("Rows after Dec 3, 2012 are not allowed.")
    if fold.end > LATEST_ALLOWED_DATE or fold.start > fold.end:
        raise ValueError("Validation fold is outside the permitted date range.")

    training_data = data[data["dteday"] < fold.start].copy()
    validation_dates = pd.date_range(fold.start, fold.end, freq="D")
    available_dates = pd.DatetimeIndex(data["dteday"].drop_duplicates())
    if not validation_dates.isin(available_dates).all():
        raise ValueError(f"Data does not cover every date in {fold.name}.")
    if training_data.empty or training_data["dteday"].max() >= fold.start:
        raise ValueError("Training data must end before the validation fold.")
    missing_features = set(FEATURE_COLUMNS).difference(training_data.columns)
    if missing_features:
        raise ValueError(
            f"Training data is missing model features: {sorted(missing_features)}."
        )
    return training_data, validation_dates


def build_common_validation_sample(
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


def _metric_row(
    fold: ValidationFold | None,
    model_name: str,
    config: Mapping[str, object] | None,
    common_sample: pd.DataFrame,
    prediction_column: str,
    expected_forecast_hours: int,
    predicted_hours: int,
    actual_observations: int,
    fit_seconds: float,
    rolling_seconds: float,
) -> dict[str, object]:
    if common_sample.empty:
        raise ValueError("No common observed timestamps are available for scoring.")
    scored = common_sample.copy()
    predicted = scored[prediction_column]
    errors = predicted - scored["actual_cnt"]
    morning = scored[scored["datetime"].dt.hour.isin(MORNING_PEAK_HOURS)]
    evening = scored[scored["datetime"].dt.hour.isin(EVENING_PEAK_HOURS)]
    if morning.empty or evening.empty:
        raise ValueError("Common sample must include both peak-hour periods.")

    row: dict[str, object] = {
        "fold": fold.name if fold else "all_validation_folds",
        "validation_status": fold.status if fold else (
            "Combined folds; includes periods previously used for "
            "feature selection and hyperparameter tuning."
        ),
        "training_end": (
            (fold.start - pd.Timedelta(days=1)).date()
            if fold
            else "fold-specific"
        ),
        "validation_start": fold.start.date() if fold else VALIDATION_FOLDS[0].start.date(),
        "validation_end": fold.end.date() if fold else VALIDATION_FOLDS[-1].end.date(),
        "model": model_name,
        "learning_rate": config.get("learning_rate") if config else None,
        "max_iter": config.get("max_iter") if config else None,
        "max_leaf_nodes": config.get("max_leaf_nodes") if config else None,
        "random_forest_n_estimators": SELECTED_RF_CONFIG["n_estimators"],
        "random_forest_max_depth": SELECTED_RF_CONFIG["max_depth"],
        "early_stopping": False if config else None,
        "feature_columns": "|".join(FEATURE_COLUMNS),
        "validation_protocol": (
            "Expanding chronological fit; rolling 24-hour daily forecasts using "
            "only demand observed before each forecast day."
        ),
        "runtime_scope": (
            "Model fit plus rolling predictions; shared day-row construction "
            "and CSV I/O excluded."
        ),
        "explanation_note": (
            "Existing Random Forest explanation only."
            if config is None
            else (
                "Random Forest explanations are not applied; use a separate "
                "HistGradientBoosting-faithful explanation method."
            )
        ),
        "forecast_days": (
            (fold.end - fold.start).days + 1
            if fold
            else sum((item.end - item.start).days + 1 for item in VALIDATION_FOLDS)
        ),
        "expected_forecast_hours": expected_forecast_hours,
        "predicted_hours": predicted_hours,
        "prediction_coverage_pct": round(
            100 * predicted_hours / expected_forecast_hours,
            2,
        ),
        "actual_observations": actual_observations,
        "scored_observations": len(scored),
        "MAE": round(float(mean_absolute_error(scored["actual_cnt"], predicted)), 2),
        "RMSE": round(
            float(np.sqrt(mean_squared_error(scored["actual_cnt"], predicted))),
            2,
        ),
        "bias": round(float(errors.mean()), 2),
        "morning_peak_hours": "07:00-09:00",
        "morning_peak_observations": len(morning),
        "morning_peak_MAE": round(
            float(mean_absolute_error(
                morning["actual_cnt"],
                morning[prediction_column],
            )),
            2,
        ),
        "evening_peak_hours": "16:00-19:00",
        "evening_peak_observations": len(evening),
        "evening_peak_MAE": round(
            float(mean_absolute_error(
                evening["actual_cnt"],
                evening[prediction_column],
            )),
            2,
        ),
        "fit_seconds": round(fit_seconds, 2),
        "rolling_seconds": round(rolling_seconds, 2),
        "runtime_seconds": round(fit_seconds + rolling_seconds, 2),
    }
    if config is None:
        row["learning_rate"] = None
        row["max_iter"] = None
        row["max_leaf_nodes"] = None
    return row


def run_hist_gradient_validation(data: pd.DataFrame) -> pd.DataFrame:
    fold_results: list[dict[str, object]] = []
    all_fold_samples: list[tuple[
        ValidationFold,
        pd.DataFrame,
        dict[str, float],
        dict[str, float],
        dict[str, int],
        int,
        int,
    ]] = []

    for fold in VALIDATION_FOLDS:
        training_data, validation_dates = split_chronological_data(data, fold)
        expected_timestamps = pd.DatetimeIndex([
            timestamp
            for forecast_date in validation_dates
            for timestamp in pd.date_range(forecast_date, periods=24, freq="h")
        ])
        actual_lookup = data.set_index("datetime")["cnt"]
        actuals = pd.DataFrame({
            "datetime": expected_timestamps,
            "actual_cnt": actual_lookup.reindex(expected_timestamps).to_numpy(),
        })
        actual_observations = int(actuals["actual_cnt"].notna().sum())
        forecast_rows_by_day: list[pd.DataFrame] = []
        for forecast_date in validation_dates:
            forecast_rows, history = get_forecast_day(data, forecast_date)
            if not history.empty and history["datetime"].max() >= forecast_date:
                raise AssertionError("Forecast history must precede its forecast day.")
            if "cnt" in forecast_rows or "actual_cnt" in forecast_rows:
                raise AssertionError("Forecast rows must not contain target-day actuals.")
            forecast_rows = forecast_rows.drop(columns=["lag_168"], errors="ignore")
            forecast_rows_by_day.append(forecast_rows)

        model_predictions: dict[str, pd.DataFrame] = {}
        fit_seconds: dict[str, float] = {}
        rolling_seconds: dict[str, float] = {}
        predicted_hours: dict[str, int] = {}
        configurations: dict[str, Mapping[str, object] | None] = {}

        models: list[
            tuple[str, Pipeline, Mapping[str, object] | None]
        ] = [
            (
                RANDOM_FOREST_NAME,
                build_selected_random_forest(),
                None,
            ),
        ]
        models.extend(
            (
                str(configuration["name"]),
                build_hist_gradient_model(configuration),
                configuration,
            )
            for configuration in HIST_GRADIENT_CONFIGURATIONS
        )

        for model_name, model, configuration in models:
            fit_start = time.perf_counter()
            model.fit(
                training_data.loc[:, FEATURE_COLUMNS],
                training_data["cnt"],
            )
            fit_seconds[model_name] = time.perf_counter() - fit_start
            configurations[model_name] = configuration

            rolling_start = time.perf_counter()
            daily_predictions = []
            for original_forecast_rows in forecast_rows_by_day:
                forecast_rows = predict_day(
                    model,
                    original_forecast_rows.copy(),
                    feature_columns=FEATURE_COLUMNS,
                )
                daily_predictions.append(
                    forecast_rows[["datetime", "predicted_cnt"]]
                )
            rolling_seconds[model_name] = time.perf_counter() - rolling_start
            model_predictions[model_name] = pd.concat(
                daily_predictions,
                ignore_index=True,
            )
            predicted_hours[model_name] = int(
                model_predictions[model_name]["predicted_cnt"].notna().sum()
            )

        common_sample = build_common_validation_sample(actuals, model_predictions)
        all_fold_samples.append((
            fold,
            common_sample,
            fit_seconds,
            rolling_seconds,
            predicted_hours,
            len(expected_timestamps),
            actual_observations,
        ))

        for index, (model_name, predictions) in enumerate(model_predictions.items()):
            fold_results.append(_metric_row(
                fold=fold,
                model_name=model_name,
                config=configurations[model_name],
                common_sample=common_sample,
                prediction_column=f"prediction_{index}",
                expected_forecast_hours=len(expected_timestamps),
                predicted_hours=predicted_hours[model_name],
                actual_observations=actual_observations,
                fit_seconds=fit_seconds[model_name],
                rolling_seconds=rolling_seconds[model_name],
            ))

    combined_samples = pd.concat(
        [sample for _, sample, *_ in all_fold_samples],
        ignore_index=True,
    )
    model_names = [
        RANDOM_FOREST_NAME,
        *(str(configuration["name"]) for configuration in HIST_GRADIENT_CONFIGURATIONS),
    ]
    pooled_common = combined_samples[
        ["datetime", "actual_cnt", *[
            f"prediction_{index}" for index in range(len(model_names))
        ]]
    ].reset_index(drop=True)

    for index, model_name in enumerate(model_names):
        configuration = next(
            (
                item for item in HIST_GRADIENT_CONFIGURATIONS
                if item["name"] == model_name
            ),
            None,
        )
        expected_hours = sum(item[5] for item in all_fold_samples)
        actual_observations = sum(item[6] for item in all_fold_samples)
        fit_total = sum(item[2][model_name] for item in all_fold_samples)
        rolling_total = sum(item[3][model_name] for item in all_fold_samples)
        predicted_total = sum(item[4][model_name] for item in all_fold_samples)
        fold_results.append(_metric_row(
            fold=None,
            model_name=model_name,
            config=configuration,
            common_sample=pooled_common,
            prediction_column=f"prediction_{index}",
            expected_forecast_hours=expected_hours,
            predicted_hours=predicted_total,
            actual_observations=actual_observations,
            fit_seconds=fit_total,
            rolling_seconds=rolling_total,
        ))

    return pd.DataFrame(fold_results)


def main() -> None:
    results = run_hist_gradient_validation(load_validation_data())
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    print(results.to_string(index=False))
    print(f"\nSaved separate experiment results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
