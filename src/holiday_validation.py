from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.dashboard_data import TUNING_PATH, load_prepared_hourly_data
from src.forecast import get_forecast_day, predict_baseline_day, predict_day
from src.modeling import ALL_FEATURES, build_random_forest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "results" / "holiday_validation_results.csv"
VALIDATION_START = pd.Timestamp("2011-12-20")
VALIDATION_END = pd.Timestamp("2011-12-31")
CHRISTMAS_WINDOW_START = pd.Timestamp("2011-12-24")
CHRISTMAS_WINDOW_END = pd.Timestamp("2011-12-28")
HOLIDAY_CONTEXT_FEATURES = ("day_before_holiday", "day_after_holiday")
CURRENT_RF = "Current Random Forest"
HOLIDAY_RF = "Random Forest with holiday context"
BASELINE = "Same-hour-last-week baseline"


def add_holiday_context_features(
    rows: pd.DataFrame,
    holiday_calendar: pd.Series,
) -> pd.DataFrame:
    dates = pd.DatetimeIndex(pd.to_datetime(rows["dteday"]).dt.normalize())
    context = rows.copy()
    adjacent_dates = {
        "day_after_holiday": dates - pd.Timedelta(days=1),
        "day_before_holiday": dates + pd.Timedelta(days=1),
    }

    for feature, calendar_dates in adjacent_dates.items():
        holiday_values = holiday_calendar.reindex(calendar_dates)
        if holiday_values.isna().any():
            raise ValueError(
                f"Holiday calendar is missing dates required for {feature}."
            )
        context[feature] = holiday_values.to_numpy(dtype=int)

    return context


def _score_scope(
    forecasts: pd.DataFrame,
    scope: str,
    fit_seconds: dict[str, float],
    forecast_seconds: dict[str, float],
) -> list[dict]:
    if scope == "All validation days":
        scoped_forecasts = forecasts
    else:
        scoped_forecasts = forecasts[
            forecasts["forecast_date"].between(
                CHRISTMAS_WINDOW_START,
                CHRISTMAS_WINDOW_END,
            )
        ]

    rows = []
    for model_name in (CURRENT_RF, HOLIDAY_RF, BASELINE):
        scored = scoped_forecasts[
            scoped_forecasts["model_name"] == model_name
        ].dropna(subset=["predicted_cnt", "actual_cnt"])
        if scored.empty:
            raise ValueError(f"No scored observations for {model_name} in {scope}.")

        errors = (
            pd.to_numeric(scored["predicted_cnt"])
            - pd.to_numeric(scored["actual_cnt"])
        )
        fit_time = fit_seconds[model_name]
        rolling_time = forecast_seconds[model_name]
        rows.append({
            "validation_scope": scope,
            "model_name": model_name,
            "validation_days": int(scored["forecast_date"].nunique()),
            "evaluated_hours": len(scored),
            "MAE": round(float(errors.abs().mean()), 2),
            "RMSE": round(float(np.sqrt(np.square(errors).mean())), 2),
            "bias": round(float(errors.mean()), 2),
            "fit_seconds": round(fit_time, 2),
            "rolling_seconds": round(rolling_time, 2),
            "runtime_seconds": round(fit_time + rolling_time, 2),
        })
    return rows


def run_holiday_validation(
    data: pd.DataFrame,
    config: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    holiday_calendar = (
        data.drop_duplicates("dteday")
        .set_index("dteday")["holiday"]
        .astype(int)
    )
    data = data[data["dteday"] <= VALIDATION_END].copy()
    validation_dates = pd.date_range(
        VALIDATION_START,
        VALIDATION_END,
        freq="D",
    )
    available_dates = pd.DatetimeIndex(data["dteday"].drop_duplicates())
    if not validation_dates.isin(available_dates).all():
        raise ValueError("The source data does not cover the full validation period.")

    training_data = data[data["dteday"] < VALIDATION_START].copy()
    calendar_start = holiday_calendar.index.min()
    calendar_end = holiday_calendar.index.max()
    training_data = training_data[
        training_data["dteday"].gt(calendar_start)
        & training_data["dteday"].lt(calendar_end)
    ].copy()
    training_data = add_holiday_context_features(
        training_data,
        holiday_calendar,
    )
    if training_data.empty or training_data["dteday"].max() >= VALIDATION_START:
        raise ValueError("Training data must end before the validation period.")

    holiday_features = list(ALL_FEATURES) + list(HOLIDAY_CONTEXT_FEATURES)
    fit_seconds = {CURRENT_RF: 0.0, HOLIDAY_RF: 0.0, BASELINE: 0.0}
    forecast_seconds = {CURRENT_RF: 0.0, HOLIDAY_RF: 0.0, BASELINE: 0.0}

    started_at = time.perf_counter()
    current_model = build_random_forest(config)
    current_model.fit(training_data[ALL_FEATURES], training_data["cnt"])
    fit_seconds[CURRENT_RF] = time.perf_counter() - started_at

    started_at = time.perf_counter()
    holiday_model = build_random_forest(
        config,
        additional_numeric_features=HOLIDAY_CONTEXT_FEATURES,
    )
    holiday_model.fit(training_data[holiday_features], training_data["cnt"])
    fit_seconds[HOLIDAY_RF] = time.perf_counter() - started_at

    actual_lookup = data.set_index("datetime")["cnt"]
    daily_forecasts = []
    for forecast_date in validation_dates:
        forecast_rows, _ = get_forecast_day(data, forecast_date)
        timestamps = pd.DatetimeIndex(forecast_rows["datetime"])

        started_at = time.perf_counter()
        current_rows = predict_day(current_model, forecast_rows.copy())
        forecast_seconds[CURRENT_RF] += time.perf_counter() - started_at

        started_at = time.perf_counter()
        holiday_rows = add_holiday_context_features(
            forecast_rows,
            holiday_calendar,
        )
        holiday_rows = predict_day(
            holiday_model,
            holiday_rows,
            feature_columns=holiday_features,
        )
        forecast_seconds[HOLIDAY_RF] += time.perf_counter() - started_at

        started_at = time.perf_counter()
        baseline_rows = predict_baseline_day(forecast_rows.copy())
        forecast_seconds[BASELINE] += time.perf_counter() - started_at

        actuals = actual_lookup.reindex(timestamps).to_numpy()
        for model_name, prediction_rows in (
            (CURRENT_RF, current_rows),
            (HOLIDAY_RF, holiday_rows),
            (BASELINE, baseline_rows),
        ):
            daily_forecasts.append(pd.DataFrame({
                "datetime": timestamps,
                "forecast_date": forecast_date,
                "model_name": model_name,
                "predicted_cnt": prediction_rows["predicted_cnt"].to_numpy(),
                "actual_cnt": actuals,
            }))

    forecasts = pd.concat(daily_forecasts, ignore_index=True)
    summary_rows = []
    for scope in ("All validation days", "Christmas window (Dec 24-28)"):
        summary_rows.extend(_score_scope(
            forecasts,
            scope,
            fit_seconds,
            forecast_seconds,
        ))

    return forecasts, pd.DataFrame(summary_rows)


def main() -> None:
    data = load_prepared_hourly_data()
    tuning_results = pd.read_csv(TUNING_PATH).sort_values(
        ["MAE", "RMSE", "runtime_seconds"]
    )
    best_config = {
        "n_estimators": int(tuning_results.iloc[0]["n_estimators"]),
        "max_depth": int(tuning_results.iloc[0]["max_depth"]),
    }
    _, summary = run_holiday_validation(data, best_config)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_PATH, index=False)
    print(f"Validation period: {VALIDATION_START.date()}–{VALIDATION_END.date()}")
    print(f"Training ends: {(VALIDATION_START - pd.Timedelta(days=1)).date()}")
    print("Target-day weather inputs used: 0")
    print("\n--- Holiday Context Screening Results ---")
    print(summary.to_string(index=False))
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
