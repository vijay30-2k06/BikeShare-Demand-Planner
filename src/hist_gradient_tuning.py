from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.forecast import get_forecast_day, predict_day
from src.hist_gradient_model import (
    FEATURE_COLUMNS,
    SELECTED_HIST_GRADIENT_CONFIG,
    build_hist_gradient_model,
)
from src.hist_gradient_validation import (
    ValidationFold,
    build_common_validation_sample,
    load_validation_data,
    split_chronological_data,
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "results" / "hist_gradient_tuning_results.csv"
TUNED_HIST_GRADIENT_CONFIG = {
    "name": "HGB lr=0.15 iter=200 leaves=15",
    "learning_rate": 0.15,
    "max_iter": 200,
    "max_leaf_nodes": 15,
}
TUNED_HIST_GRADIENT_ARTIFACT_CONFIG = {
    "name": "HGB lr=0.10 iter=200 leaves=15",
    "learning_rate": 0.10,
    "max_iter": 200,
    "max_leaf_nodes": 15,
}
TUNED_HIST_GRADIENT_MODEL_NAME = (
    "HistGradientBoosting tuned (lag_24, no lag_168)"
)
TUNED_HIST_GRADIENT_FORECASTS_PATH = (
    PROJECT_ROOT / "results" / "rolling_forecasts_hgb_tuned.csv"
)
TUNED_HIST_GRADIENT_EVALUATION_PATH = (
    PROJECT_ROOT / "results" / "hist_gradient_december_evaluation_tuned.csv"
)
FINAL_HIST_GRADIENT_MODEL_NAME = (
    "HistGradientBoosting (lr=0.15, iter=200, leaves=15)"
)
FINAL_HIST_GRADIENT_FORECASTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "rolling_forecasts_hgb_lr015_iter200_leaves15.csv"
)
FINAL_HIST_GRADIENT_EVALUATION_PATH = (
    PROJECT_ROOT
    / "results"
    / "hist_gradient_december_evaluation_hgb_lr015_iter200_leaves15.csv"
)
FINAL_HIST_GRADIENT_COMPARISON_PATH = (
    PROJECT_ROOT
    / "results"
    / "model_comparison_hgb_lr015_iter200_leaves15.csv"
)
TUNING_FOLDS = (
    ValidationFold(
        name="new_2012-07-17_to_2012-08-13",
        start=pd.Timestamp("2012-07-17"),
        end=pd.Timestamp("2012-08-13"),
        status="New pre-September rolling-origin tuning fold.",
    ),
    ValidationFold(
        name="new_2012-08-14_to_2012-09-10",
        start=pd.Timestamp("2012-08-14"),
        end=pd.Timestamp("2012-09-10"),
        status="New pre-September rolling-origin tuning fold.",
    ),
)
TUNING_CONFIGURATIONS = tuple(
    {
        "name": (
            f"HGB lr={learning_rate:.2f} iter={max_iter} "
            f"leaves={max_leaf_nodes}"
        ),
        "learning_rate": learning_rate,
        "max_iter": max_iter,
        "max_leaf_nodes": max_leaf_nodes,
    }
    for learning_rate in (0.05, 0.10)
    for max_iter in (100, 200)
    for max_leaf_nodes in (15, 31)
) + (TUNED_HIST_GRADIENT_CONFIG,)
if TUNED_HIST_GRADIENT_CONFIG not in TUNING_CONFIGURATIONS:
    raise AssertionError("The tuned HGB configuration must come from the tuning grid.")
TUNING_RUNTIME_SCOPE = (
    "Model fit plus rolling predictions; shared day-row construction and "
    "CSV I/O excluded."
)


def _validate_tuning_plan(
    folds: Sequence[ValidationFold],
    configurations: Sequence[Mapping[str, object]],
) -> None:
    if not folds:
        raise ValueError("At least one chronological tuning fold is required.")
    if not configurations:
        raise ValueError("At least one HGB configuration is required.")
    if len({configuration["name"] for configuration in configurations}) != len(
        configurations
    ):
        raise ValueError("HGB tuning configuration names must be unique.")

    ordered_folds = sorted(folds, key=lambda fold: fold.start)
    for index, fold in enumerate(ordered_folds):
        if fold.start > fold.end:
            raise ValueError(f"Tuning fold {fold.name} has an invalid date range.")
        if fold.end >= pd.Timestamp("2012-09-11"):
            raise ValueError(
                "New HGB tuning folds must end before the previously used "
                "September 11 validation period."
            )
        if index and fold.start <= ordered_folds[index - 1].end:
            raise ValueError("Chronological tuning folds must not overlap.")


def run_hist_gradient_tuning(
    data: pd.DataFrame,
    *,
    folds: Sequence[ValidationFold] = TUNING_FOLDS,
    configurations: Sequence[Mapping[str, object]] = TUNING_CONFIGURATIONS,
) -> pd.DataFrame:
    _validate_tuning_plan(folds, configurations)
    if data.empty:
        raise ValueError("No observations are available for HGB tuning.")

    results_by_name: dict[str, dict[str, object]] = {}
    pooled_samples = []
    expected_forecast_hours = 0
    available_actual_hours = 0

    for fold in sorted(folds, key=lambda item: item.start):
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
        available_actual_hours += int(actuals["actual_cnt"].notna().sum())
        expected_forecast_hours += len(expected_timestamps)

        forecast_rows_by_day = []
        for forecast_date in validation_dates:
            forecast_rows, history = get_forecast_day(data, forecast_date)
            if not history.empty and history["datetime"].max() >= forecast_date:
                raise AssertionError(
                    "Tuning forecast history must precede its forecast day."
                )
            if "cnt" in forecast_rows or "actual_cnt" in forecast_rows:
                raise AssertionError(
                    "Tuning forecast rows must not contain target-day actuals."
                )
            forecast_rows = forecast_rows.drop(
                columns=["lag_168"],
                errors="ignore",
            )
            forecast_rows_by_day.append(forecast_rows)

        predictions_by_name = {}
        runtimes_by_name = {}
        for configuration in configurations:
            model_name = str(configuration["name"])
            model = build_hist_gradient_model(configuration)

            fit_started = time.perf_counter()
            model.fit(
                training_data.loc[:, FEATURE_COLUMNS],
                training_data["cnt"],
            )
            fit_seconds = time.perf_counter() - fit_started

            rolling_started = time.perf_counter()
            daily_predictions = []
            for forecast_rows in forecast_rows_by_day:
                predicted_rows = predict_day(
                    model,
                    forecast_rows.copy(),
                    feature_columns=FEATURE_COLUMNS,
                )
                daily_predictions.append(
                    predicted_rows[["datetime", "predicted_cnt"]]
                )
            model_predictions = pd.concat(daily_predictions, ignore_index=True)
            rolling_seconds = time.perf_counter() - rolling_started
            predictions_by_name[model_name] = model_predictions

            result = results_by_name.setdefault(
                model_name,
                {
                    "model_name": model_name,
                    "learning_rate": configuration["learning_rate"],
                    "max_iter": configuration["max_iter"],
                    "max_leaf_nodes": configuration["max_leaf_nodes"],
                    "feature_columns": "|".join(FEATURE_COLUMNS),
                    "fit_seconds": 0.0,
                    "rolling_seconds": 0.0,
                    "predicted_hours": 0,
                },
            )
            result["fit_seconds"] += fit_seconds
            result["rolling_seconds"] += rolling_seconds
            result["predicted_hours"] += int(
                model_predictions["predicted_cnt"].notna().sum()
            )
            runtimes_by_name[model_name] = (fit_seconds, rolling_seconds)

        common_sample = build_common_validation_sample(
            actuals,
            predictions_by_name,
        )
        if common_sample.empty:
            raise ValueError(
                f"No common actual timestamps are available for {fold.name}."
            )
        prediction_columns = {
            model_name: f"prediction_{index}"
            for index, model_name in enumerate(predictions_by_name)
        }
        fold_samples = common_sample.copy()
        fold_samples["fold"] = fold.name
        pooled_samples.append(fold_samples)

        for model_name, prediction_column in prediction_columns.items():
            predicted = common_sample[prediction_column]
            errors = predicted - common_sample["actual_cnt"]
            result = results_by_name[model_name]
            result[f"{fold.name}_MAE"] = float(errors.abs().mean())
            result[f"{fold.name}_RMSE"] = float(
                np.sqrt(np.square(errors).mean())
            )
            fit_seconds, rolling_seconds = runtimes_by_name[model_name]
            result[f"{fold.name}_runtime_seconds"] = (
                fit_seconds + rolling_seconds
            )

    pooled = pd.concat(pooled_samples, ignore_index=True)
    result_rows = []
    for index, configuration in enumerate(configurations):
        model_name = str(configuration["name"])
        prediction_column = f"prediction_{index}"
        errors = pooled[prediction_column] - pooled["actual_cnt"]
        result = results_by_name[model_name]
        result.update({
            "validation_folds": "|".join(
                fold.name for fold in sorted(folds, key=lambda item: item.start)
            ),
            "validation_start": min(fold.start for fold in folds).date(),
            "validation_end": max(fold.end for fold in folds).date(),
            "forecast_days": sum(
                (fold.end - fold.start).days + 1 for fold in folds
            ),
            "forecast_hours": expected_forecast_hours,
            "prediction_coverage_pct": (
                100.0 * result["predicted_hours"] / expected_forecast_hours
            ),
            "available_actual_hours": available_actual_hours,
            "common_evaluation_timestamps": len(pooled),
            "MAE": float(errors.abs().mean()),
            "RMSE": float(np.sqrt(np.square(errors).mean())),
            "bias": float(errors.mean()),
            "runtime_seconds": (
                float(result["fit_seconds"]) + float(result["rolling_seconds"])
            ),
            "runtime_scope": TUNING_RUNTIME_SCOPE,
            "selection_note": (
                "Validation-only ranking; does not replace the frozen "
                "December HGB model or its final-test evaluation."
            ),
        })
        result_rows.append(result)

    results = pd.DataFrame(result_rows)
    results["MAE_rank"] = results["MAE"].rank(method="min").astype(int)
    return results.sort_values(
        ["MAE_rank", "RMSE", "model_name"],
    ).reset_index(drop=True)


def save_hist_gradient_tuning_results(
    results: pd.DataFrame,
    output_path: Path = RESULTS_PATH,
) -> Path:
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing HGB tuning results: {output_path}"
        )
    required = {
        "model_name",
        "learning_rate",
        "max_iter",
        "max_leaf_nodes",
        "MAE",
        "RMSE",
        "runtime_seconds",
        "common_evaluation_timestamps",
    }
    missing_columns = required.difference(results.columns)
    if results.empty or missing_columns:
        raise ValueError(
            f"HGB tuning results are empty or missing columns: "
            f"{sorted(missing_columns)}."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    results = run_hist_gradient_tuning(load_validation_data())
    output_path = save_hist_gradient_tuning_results(results)
    print(results.to_string(index=False))
    print(f"\nSaved separate tuning results to {output_path}")


if __name__ == "__main__":
    main()
