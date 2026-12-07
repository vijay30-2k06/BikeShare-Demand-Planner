from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.explain import BASELINE, RANDOM_FOREST, SARIMAX
from src.forecast import get_forecast_day, predict_day
from src.hist_gradient_model import (
    FEATURE_COLUMNS,
    HIST_GRADIENT_MODEL_NAME,
    SELECTED_HIST_GRADIENT_CONFIG,
    build_hist_gradient_model,
)
from src.modeling import SELECTED_RF_DISPLAY_NAME


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HIST_GRADIENT_FORECASTS_PATH = (
    PROJECT_ROOT / "results" / "rolling_forecasts_hgb.csv"
)
HIST_GRADIENT_EVALUATION_PATH = (
    PROJECT_ROOT / "results" / "hist_gradient_december_evaluation.csv"
)
FINAL_TEST_START = pd.Timestamp("2012-12-04")
FINAL_TEST_END = pd.Timestamp("2012-12-31")
FINAL_TEST_DATES = pd.date_range(FINAL_TEST_START, FINAL_TEST_END, freq="D")
COMMON_EVALUATION_MODELS = (
    RANDOM_FOREST,
    SARIMAX,
    BASELINE,
    SELECTED_RF_DISPLAY_NAME,
)
FORECAST_COLUMNS = ("datetime", "forecast_date", "model_name", "predicted_cnt")


def generate_hist_gradient_forecasts(
    data: pd.DataFrame,
    forecast_dates: Iterable[object],
    *,
    allow_final_test_period: bool = False,
    model_config: Mapping[str, object] = SELECTED_HIST_GRADIENT_CONFIG,
    model_name: str = HIST_GRADIENT_MODEL_NAME,
) -> tuple[pd.DataFrame, Pipeline, pd.DataFrame]:
    dates = pd.DatetimeIndex(pd.to_datetime(list(forecast_dates))).normalize()
    if dates.empty:
        raise ValueError("At least one forecast date is required.")
    if dates.isna().any():
        raise ValueError("Forecast dates must be valid calendar dates.")
    if dates.has_duplicates:
        raise ValueError("Forecast dates must be unique.")
    dates = dates.sort_values()
    if dates[-1] >= FINAL_TEST_START and not allow_final_test_period:
        raise ValueError(
            "Dec 4–31 is the protected final test period; explicit approval "
            "is required before generating HGB forecasts for those dates."
        )
    if data.empty:
        raise ValueError("No observations are available for HGB forecasting.")
    if not {"dteday", "datetime", "cnt"}.issubset(data.columns):
        raise ValueError("Data must include dteday, datetime, and cnt.")
    if data["datetime"].duplicated().any():
        raise ValueError("Input data must be unique by timestamp.")
    missing_features = set(FEATURE_COLUMNS).difference(data.columns)
    if missing_features:
        raise ValueError(
            f"Input data is missing HGB features: {sorted(missing_features)}."
        )

    training_data = data[data["dteday"] < dates[0]].copy()
    if training_data.empty or training_data["dteday"].max() >= dates[0]:
        raise ValueError("HGB training data must precede the forecast period.")
    training_features = training_data.loc[:, FEATURE_COLUMNS].copy()

    model = build_hist_gradient_model(model_config)
    model.fit(training_features, training_data["cnt"])

    daily_predictions = []
    for forecast_date in dates:
        forecast_rows, history = get_forecast_day(data, forecast_date)
        if not history.empty and history["datetime"].max() >= forecast_date:
            raise AssertionError("Forecast history must precede its forecast day.")
        if "cnt" in forecast_rows or "actual_cnt" in forecast_rows:
            raise AssertionError("Forecast rows must not contain actual demand.")
        forecast_rows = forecast_rows.drop(columns=["lag_168"], errors="ignore")
        forecast_rows = predict_day(
            model,
            forecast_rows,
            feature_columns=FEATURE_COLUMNS,
        )
        if len(forecast_rows) != 24:
            raise AssertionError("Each daily forecast must contain 24 hours.")
        forecast_rows["forecast_date"] = forecast_date
        forecast_rows["model_name"] = model_name
        daily_predictions.append(
            forecast_rows.loc[:, FORECAST_COLUMNS]
        )

    return (
        pd.concat(daily_predictions, ignore_index=True),
        model,
        training_features,
    )


def validate_hist_gradient_forecasts(
    forecasts: pd.DataFrame,
    *,
    model_name: str = HIST_GRADIENT_MODEL_NAME,
) -> None:
    missing_columns = set(FORECAST_COLUMNS).difference(forecasts.columns)
    if missing_columns:
        raise ValueError(
            f"HGB forecasts are missing columns: {sorted(missing_columns)}."
        )
    if forecasts.empty:
        raise ValueError("HGB forecast output cannot be empty.")
    if set(forecasts["model_name"].dropna().unique()) != {model_name}:
        raise ValueError("Forecast file must contain only the HGB model identity.")
    if forecasts.duplicated(["forecast_date", "datetime"]).any():
        raise ValueError("HGB forecasts contain duplicate timestamps.")
    timestamps = pd.to_datetime(forecasts["datetime"])
    forecast_dates = pd.to_datetime(forecasts["forecast_date"]).dt.normalize()
    predictions = pd.to_numeric(forecasts["predicted_cnt"], errors="coerce")
    if not (timestamps.dt.normalize() == forecast_dates).all():
        raise ValueError("Forecast timestamps must match their forecast dates.")
    if predictions.isna().any() or not np.isfinite(predictions).all():
        raise ValueError("HGB predictions must be finite numeric values.")
    for forecast_date, daily_forecasts in forecasts.groupby(forecast_dates):
        expected = pd.date_range(forecast_date, periods=24, freq="h")
        actual = pd.DatetimeIndex(
            pd.to_datetime(daily_forecasts["datetime"]).sort_values()
        )
        if not actual.equals(expected):
            raise ValueError(
                f"Forecast date {forecast_date.date()} must contain all 24 hours."
            )


def evaluate_hist_gradient_forecasts(
    forecasts: pd.DataFrame,
    data: pd.DataFrame,
    existing_forecasts: pd.DataFrame,
    runtime_seconds: float,
    *,
    model_config: Mapping[str, object] = SELECTED_HIST_GRADIENT_CONFIG,
    model_name: str = HIST_GRADIENT_MODEL_NAME,
) -> dict[str, object]:
    validate_hist_gradient_forecasts(forecasts, model_name=model_name)
    if not np.isfinite(runtime_seconds) or runtime_seconds < 0:
        raise ValueError("Runtime must be a finite non-negative value.")

    forecast_dates = pd.DatetimeIndex(
        pd.to_datetime(forecasts["forecast_date"]).dt.normalize().unique()
    ).sort_values()
    if not forecast_dates.equals(FINAL_TEST_DATES):
        raise ValueError("HGB predictions must cover Dec 4–31, 2012 exactly.")
    expected_timestamps = pd.date_range(
        FINAL_TEST_START,
        FINAL_TEST_END + pd.Timedelta(hours=23),
        freq="h",
    )
    if not pd.DatetimeIndex(pd.to_datetime(forecasts["datetime"])).sort_values().equals(
        expected_timestamps
    ):
        raise ValueError("HGB predictions must cover all 672 test timestamps.")

    if not {"dteday", "datetime", "cnt"}.issubset(data.columns):
        raise ValueError("Evaluation data must include dteday, datetime, and cnt.")
    actuals = data.loc[
        data["dteday"].between(FINAL_TEST_START, FINAL_TEST_END),
        ["datetime", "cnt"],
    ].copy()
    if actuals["datetime"].duplicated().any():
        raise ValueError("Evaluation actuals contain duplicate timestamps.")

    required_existing_columns = {
        "datetime",
        "forecast_date",
        "model_name",
        "predicted_cnt",
    }
    if not required_existing_columns.issubset(existing_forecasts.columns):
        raise ValueError("Existing forecasts are missing required evaluation columns.")
    existing = existing_forecasts.loc[
        pd.to_datetime(existing_forecasts["forecast_date"])
        .dt.normalize()
        .between(FINAL_TEST_START, FINAL_TEST_END)
    ].copy()
    if set(existing["model_name"].dropna().unique()) != set(
        COMMON_EVALUATION_MODELS
    ):
        raise ValueError("Existing forecasts do not contain all comparison models.")
    if existing.duplicated(["datetime", "model_name"]).any():
        raise ValueError("Existing forecasts contain duplicate model timestamps.")
    existing_counts = existing.groupby(
        ["forecast_date", "model_name"]
    ).size()
    if (
        len(existing_counts) != 28 * len(COMMON_EVALUATION_MODELS)
        or not existing_counts.eq(24).all()
    ):
        raise ValueError("Existing model forecasts must cover 24 hours per date.")
    existing_wide = existing.pivot(
        index="datetime",
        columns="model_name",
        values="predicted_cnt",
    )

    hgb_predictions = forecasts.set_index("datetime")["predicted_cnt"].rename(
        model_name
    )
    paired = hgb_predictions.to_frame().join(existing_wide, how="inner")
    paired = paired.join(
        actuals.set_index("datetime")["cnt"].rename("actual_cnt"),
        how="left",
    )
    common = paired.dropna(
        subset=["actual_cnt", model_name, *COMMON_EVALUATION_MODELS]
    )
    if common.empty:
        raise ValueError("No common timestamps are available for HGB evaluation.")

    errors = (
        pd.to_numeric(common[model_name])
        - pd.to_numeric(common["actual_cnt"])
    )
    return {
        "evaluation_type": "Retrospective final-test evaluation",
        "forecast_period": "2012-12-04 through 2012-12-31",
        "model_name": model_name,
        "model_configuration": str(model_config["name"]),
        "forecast_hours": len(expected_timestamps),
        "predicted_hours": len(forecasts),
        "prediction_coverage_pct": (
            100.0 * len(forecasts) / len(expected_timestamps)
        ),
        "available_actual_hours": int(actuals["cnt"].notna().sum()),
        "common_evaluation_hours": len(common),
        "MAE": float(errors.abs().mean()),
        "RMSE": float(np.sqrt(np.square(errors).mean())),
        "runtime_seconds": float(runtime_seconds),
    }


def validate_hist_gradient_evaluation(
    evaluation: pd.DataFrame,
    forecasts: pd.DataFrame,
    *,
    model_config: Mapping[str, object] = SELECTED_HIST_GRADIENT_CONFIG,
    model_name: str = HIST_GRADIENT_MODEL_NAME,
) -> None:
    required_columns = {
        "evaluation_type",
        "forecast_period",
        "model_name",
        "model_configuration",
        "forecast_hours",
        "predicted_hours",
        "prediction_coverage_pct",
        "available_actual_hours",
        "common_evaluation_hours",
        "MAE",
        "RMSE",
        "runtime_seconds",
    }
    missing_columns = required_columns.difference(evaluation.columns)
    if missing_columns:
        raise ValueError(
            f"HGB evaluation is missing columns: {sorted(missing_columns)}."
        )
    if len(evaluation) != 1:
        raise ValueError("HGB evaluation must contain exactly one summary row.")
    row = evaluation.iloc[0]
    if row["evaluation_type"] != "Retrospective final-test evaluation":
        raise ValueError("HGB evaluation must be labeled as retrospective.")
    if row["forecast_period"] != "2012-12-04 through 2012-12-31":
        raise ValueError("HGB evaluation has an unexpected forecast period.")
    if row["model_name"] != model_name:
        raise ValueError("HGB evaluation has an invalid model identity.")
    if row["model_configuration"] != str(model_config["name"]):
        raise ValueError("HGB evaluation does not use the frozen configuration.")
    if int(row["forecast_hours"]) != 672:
        raise ValueError("HGB evaluation must expect 672 forecast hours.")
    if int(row["predicted_hours"]) != len(forecasts):
        raise ValueError("HGB evaluation prediction coverage does not match forecasts.")
    if int(row["predicted_hours"]) != 672:
        raise ValueError("HGB evaluation must contain all 672 predictions.")
    expected_coverage = 100.0 * int(row["predicted_hours"]) / 672
    if not np.isclose(float(row["prediction_coverage_pct"]), expected_coverage):
        raise ValueError("HGB evaluation coverage percentage is inconsistent.")
    if not (
        0 < int(row["common_evaluation_hours"])
        <= int(row["available_actual_hours"])
        <= int(row["predicted_hours"])
    ):
        raise ValueError("HGB evaluation common sample size is invalid.")
    metric_values = pd.to_numeric(
        row[["MAE", "RMSE", "runtime_seconds"]],
        errors="coerce",
    ).to_numpy(dtype=float)
    if not np.isfinite(metric_values).all() or (metric_values < 0).any():
        raise ValueError("HGB evaluation metrics must be finite and non-negative.")


def save_hist_gradient_evaluation(
    evaluation_metrics: dict[str, object],
    forecasts: pd.DataFrame,
    output_path: Path = HIST_GRADIENT_EVALUATION_PATH,
    *,
    model_config: Mapping[str, object] = SELECTED_HIST_GRADIENT_CONFIG,
    model_name: str = HIST_GRADIENT_MODEL_NAME,
) -> Path:
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing HGB evaluation: {output_path}"
        )
    evaluation = pd.DataFrame([evaluation_metrics])
    validate_hist_gradient_evaluation(
        evaluation,
        forecasts,
        model_config=model_config,
        model_name=model_name,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation.to_csv(output_path, index=False)
    return output_path


def save_hist_gradient_forecasts(
    forecasts: pd.DataFrame,
    output_path: Path = HIST_GRADIENT_FORECASTS_PATH,
    *,
    allow_final_test_period: bool = False,
    model_name: str = HIST_GRADIENT_MODEL_NAME,
) -> Path:
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing forecast file: {output_path}"
        )
    validate_hist_gradient_forecasts(forecasts, model_name=model_name)
    forecast_dates = pd.to_datetime(forecasts["forecast_date"]).dt.normalize()
    if (
        not allow_final_test_period
        and forecast_dates.max() >= FINAL_TEST_START
    ):
        raise ValueError(
            "Dec 4–31 is the protected final test period; explicit approval "
            "is required before saving HGB forecasts for those dates."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.loc[:, FORECAST_COLUMNS].to_csv(output_path, index=False)
    return output_path
