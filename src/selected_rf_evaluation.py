from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.dashboard_data import load_prepared_hourly_data
from src.explain import RANDOM_FOREST_CANDIDATE
from src.forecast import get_forecast_day, predict_day
from src.modeling import (
    SELECTED_RF_CONFIG,
    SELECTED_RF_FEATURES,
    build_selected_random_forest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORECASTS_PATH = PROJECT_ROOT / "results" / "rolling_forecasts_selected_rf.csv"
METRICS_PATH = PROJECT_ROOT / "results" / "model_comparison_selected_rf.csv"
REFERENCE_FORECASTS_PATH = PROJECT_ROOT / "results" / "rolling_forecasts.csv"
FORECAST_START = pd.Timestamp("2012-12-04")
FORECAST_END = pd.Timestamp("2012-12-31")
TRAINING_END = FORECAST_START - pd.Timedelta(days=1)
REFERENCE_MODELS = (
    "Random Forest",
    "Same-hour-last-week baseline",
    "SARIMAX",
)


def build_common_scoring_sample(
    actuals: pd.DataFrame,
    candidate_forecasts: pd.DataFrame,
    reference_forecasts: pd.DataFrame,
) -> pd.DataFrame:
    if actuals["datetime"].duplicated().any():
        raise ValueError("Actuals must be unique by timestamp.")
    if candidate_forecasts["datetime"].duplicated().any():
        raise ValueError("Candidate predictions must be unique by timestamp.")
    reference_models = set(reference_forecasts["model_name"].dropna().unique())
    if reference_models != set(REFERENCE_MODELS):
        raise ValueError("Historical reference forecasts must include all three models.")
    if reference_forecasts.duplicated(["datetime", "model_name"]).any():
        raise ValueError("Historical reference predictions contain duplicate times.")

    reference_wide = reference_forecasts.pivot(
        index="datetime",
        columns="model_name",
        values="predicted_cnt",
    ).reset_index()
    common = actuals[["datetime", "actual_cnt"]].merge(
        candidate_forecasts[["datetime", "predicted_cnt"]].rename(
            columns={"predicted_cnt": "candidate_predicted_cnt"}
        ),
        on="datetime",
        how="inner",
        validate="one_to_one",
    )
    common = common.merge(
        reference_wide,
        on="datetime",
        how="inner",
        validate="one_to_one",
    )
    return common.dropna(
        subset=["actual_cnt", "candidate_predicted_cnt", *REFERENCE_MODELS]
    ).reset_index(drop=True)


def training_data_before_forecast_start(data: pd.DataFrame) -> pd.DataFrame:
    if "dteday" not in data:
        raise ValueError("Hourly data must include dteday.")
    return data[data["dteday"] < FORECAST_START].copy()


def run_selected_rf_evaluation(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if data.empty:
        raise ValueError("No hourly data is available for candidate evaluation.")
    if not {"datetime", "dteday", "cnt"}.issubset(data.columns):
        raise ValueError("Hourly data must include datetime, dteday, and cnt.")
    if data["dteday"].max() < FORECAST_END:
        raise ValueError("Data does not cover the full December evaluation period.")

    training_data = training_data_before_forecast_start(data)
    if training_data.empty or training_data["dteday"].max() > TRAINING_END:
        raise ValueError("Candidate training data must end by Dec 3, 2012.")
    missing_features = set(SELECTED_RF_FEATURES).difference(training_data.columns)
    if missing_features:
        raise ValueError(
            f"Training data is missing candidate features: {sorted(missing_features)}."
        )

    fit_start = time.perf_counter()
    model = build_selected_random_forest()
    model.fit(
        training_data[list(SELECTED_RF_FEATURES)],
        training_data["cnt"],
    )
    fit_seconds = time.perf_counter() - fit_start

    forecast_dates = pd.date_range(FORECAST_START, FORECAST_END, freq="D")
    expected_timestamps = pd.DatetimeIndex([
        timestamp
        for day in forecast_dates
        for timestamp in pd.date_range(day, periods=24, freq="h")
    ])
    rolling_start = time.perf_counter()
    daily_predictions = []
    for forecast_date in forecast_dates:
        forecast_rows, history = get_forecast_day(data, forecast_date)
        if not history.empty and history["datetime"].max() >= forecast_date:
            raise AssertionError("Forecast history must precede its forecast day.")
        predicted = predict_day(
            model,
            forecast_rows,
            feature_columns=SELECTED_RF_FEATURES,
        )
        daily_predictions.append(pd.DataFrame({
            "datetime": predicted["datetime"],
            "forecast_date": forecast_date,
            "model_name": RANDOM_FOREST_CANDIDATE,
            "predicted_cnt": predicted["predicted_cnt"],
        }))
    rolling_seconds = time.perf_counter() - rolling_start
    forecasts = pd.concat(daily_predictions, ignore_index=True)

    if len(forecasts) != len(expected_timestamps):
        raise AssertionError("Candidate forecasts must cover 24 hours per day.")
    if not pd.DatetimeIndex(forecasts["datetime"]).equals(expected_timestamps):
        raise AssertionError("Candidate forecast timestamps are not aligned.")
    if forecasts["datetime"].duplicated().any():
        raise AssertionError("Candidate forecast timestamps must be unique.")

    actual_lookup = data.set_index("datetime")["cnt"]
    actuals = pd.DataFrame({
        "datetime": expected_timestamps,
        "actual_cnt": actual_lookup.reindex(expected_timestamps).to_numpy(),
    })
    reference_forecasts = pd.read_csv(
        REFERENCE_FORECASTS_PATH,
        usecols=["datetime", "forecast_date", "model_name", "predicted_cnt"],
        parse_dates=["datetime", "forecast_date"],
    )
    reference_forecasts = reference_forecasts[
        reference_forecasts["forecast_date"].between(FORECAST_START, FORECAST_END)
    ]
    common = build_common_scoring_sample(
        actuals,
        forecasts,
        reference_forecasts,
    )
    scored = common.rename(
        columns={"candidate_predicted_cnt": "predicted_cnt"}
    )
    if scored.empty:
        raise ValueError("No observed target hours are available for scoring.")

    errors = scored["predicted_cnt"] - scored["actual_cnt"]
    metrics = pd.DataFrame([{
        "model_name": RANDOM_FOREST_CANDIDATE,
        "feature_columns": "|".join(SELECTED_RF_FEATURES),
        "n_estimators": SELECTED_RF_CONFIG["n_estimators"],
        "max_depth": SELECTED_RF_CONFIG["max_depth"],
        "training_end": TRAINING_END.date(),
        "forecast_start": FORECAST_START.date(),
        "forecast_end": FORECAST_END.date(),
        "forecast_hours": len(expected_timestamps),
        "predicted_hours": int(forecasts["predicted_cnt"].notna().sum()),
        "prediction_coverage_pct": round(
            100 * forecasts["predicted_cnt"].notna().sum()
            / len(expected_timestamps),
            2,
        ),
        "available_actual_hours": int(actuals["actual_cnt"].notna().sum()),
        "evaluated_hours": len(scored),
        "MAE": round(float(mean_absolute_error(
            scored["actual_cnt"], scored["predicted_cnt"]
        )), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(
            scored["actual_cnt"], scored["predicted_cnt"]
        ))), 2),
        "bias": round(float(errors.mean()), 2),
        "fit_seconds": round(fit_seconds, 2),
        "rolling_seconds": round(rolling_seconds, 2),
        "runtime_seconds": round(fit_seconds + rolling_seconds, 2),
    }])
    return forecasts, metrics


def main() -> None:
    data = load_prepared_hourly_data()
    forecasts, metrics = run_selected_rf_evaluation(data)
    FORECASTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(FORECASTS_PATH, index=False)
    metrics.to_csv(METRICS_PATH, index=False)
    print("Historical December results were not modified.")
    print("Target-day actuals were not used as forecast inputs.")
    print(metrics.to_string(index=False))
    print(f"\nSaved candidate forecasts: {FORECASTS_PATH}")
    print(f"Saved candidate metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
