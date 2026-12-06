from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
RESULTS_PATH = PROJECT_ROOT / "results" / "sarimax_validation_results.csv"

VALIDATION_START = pd.Timestamp("2012-11-06")
VALIDATION_END = pd.Timestamp("2012-12-03")
TRAINING_END = VALIDATION_START - pd.Timedelta(hours=1)
MAX_ITERATIONS = 50


def build_calendar_features(
    timestamps: pd.DatetimeIndex,
    daily_calendar: pd.DataFrame,
    include_weekday_indicators: bool,
) -> pd.DataFrame:
    date_values = daily_calendar.reindex(timestamps.normalize())
    features = pd.DataFrame(index=timestamps)
    features["holiday"] = date_values["holiday"].to_numpy()
    features["workingday"] = date_values["workingday"].to_numpy()
    features["hour_sin"] = np.sin(2 * np.pi * timestamps.hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * timestamps.hour / 24)
    features["month_sin"] = np.sin(2 * np.pi * timestamps.month / 12)
    features["month_cos"] = np.cos(2 * np.pi * timestamps.month / 12)

    if include_weekday_indicators:
        weekdays = date_values["weekday"].to_numpy()
        for weekday in range(1, 7):
            features[f"weekday_{weekday}"] = (weekdays == weekday).astype(int)

    return features.astype(float)


def rolling_forecast(
    initial_results,
    forecast_dates: list[pd.Timestamp],
    actual_lookup: pd.Series,
    daily_calendar: pd.DataFrame,
    include_weekday_indicators: bool,
    update_method: str,
) -> tuple[pd.DataFrame, float]:
    state = initial_results
    daily_predictions = []
    last_observed_time = TRAINING_END
    started_at = time.perf_counter()

    for forecast_date in forecast_dates:
        timestamps = pd.date_range(
            start=forecast_date,
            periods=24,
            freq="h"
        )
        if timestamps[0] <= last_observed_time:
            raise ValueError("A forecast must start after the available history.")

        exog = build_calendar_features(
            timestamps,
            daily_calendar,
            include_weekday_indicators
        )
        prediction = state.get_forecast(
            steps=24,
            exog=exog
        ).predicted_mean

        if not pd.DatetimeIndex(prediction.index).equals(timestamps):
            raise ValueError("SARIMAX prediction timestamps do not match the forecast day.")

        daily_predictions.append(pd.DataFrame({
            "datetime": timestamps,
            "forecast_date": forecast_date,
            "predicted_cnt": np.maximum(
                0,
                prediction.to_numpy()
            )
        }))

        # Current-day actuals are fetched only after that day's prediction.
        observed = actual_lookup.reindex(timestamps)
        if update_method == "append":
            state = state.append(
                endog=observed,
                exog=exog,
                refit=False
            )
        elif update_method == "extend":
            state = state.extend(
                endog=observed,
                exog=exog
            )
        else:
            raise ValueError(f"Unsupported state update method: {update_method}")

        last_observed_time = timestamps[-1]

    forecasts = pd.concat(daily_predictions, ignore_index=True)
    forecasts["actual_cnt"] = actual_lookup.reindex(
        forecasts["datetime"]
    ).to_numpy()
    runtime_seconds = time.perf_counter() - started_at
    return forecasts, runtime_seconds


def fit_sarimax(
    target: pd.Series,
    exog: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
):
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")
        model = SARIMAX(
            target,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        started_at = time.perf_counter()
        results = model.fit(disp=False, maxiter=MAX_ITERATIONS)
        fit_seconds = time.perf_counter() - started_at

    convergence_messages = [
        str(item.message)
        for item in captured_warnings
        if issubclass(item.category, ConvergenceWarning)
    ]
    converged = bool(results.mle_retvals.get("converged", False))
    if not converged and not convergence_messages:
        convergence_messages.append(
            "Optimizer results report converged=False."
        )

    return results, fit_seconds, converged, convergence_messages


def summarize_validation(
    name: str,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    include_weekday_indicators: bool,
    forecasts: pd.DataFrame,
    fit_seconds: float,
    rolling_seconds: float,
    converged: bool,
    convergence_messages: list[str],
) -> dict:
    scored = forecasts.dropna(subset=["actual_cnt"])
    weekend_morning = scored[
        (scored["datetime"].dt.dayofweek >= 5)
        & scored["datetime"].dt.hour.isin([7, 8, 9])
    ]
    weekend_morning_error = (
        weekend_morning["predicted_cnt"]
        - weekend_morning["actual_cnt"]
    )

    return {
        "configuration": name,
        "order": str(order),
        "seasonal_order": str(seasonal_order),
        "weekday_indicators": include_weekday_indicators,
        "validation_days": forecasts["forecast_date"].nunique(),
        "validation_observations": len(scored),
        "MAE": round(mean_absolute_error(
            scored["actual_cnt"],
            scored["predicted_cnt"]
        ), 2),
        "RMSE": round(mean_squared_error(
            scored["actual_cnt"],
            scored["predicted_cnt"]
        ) ** 0.5, 2),
        "weekend_morning_observations": len(weekend_morning),
        "weekend_morning_MAE": round(mean_absolute_error(
            weekend_morning["actual_cnt"],
            weekend_morning["predicted_cnt"]
        ), 2),
        "weekend_morning_bias": round(weekend_morning_error.mean(), 2),
        "fit_seconds": round(fit_seconds, 2),
        "rolling_seconds": round(rolling_seconds, 2),
        "runtime_seconds": round(fit_seconds + rolling_seconds, 2),
        "fit_converged": converged,
        "convergence_warnings": " | ".join(convergence_messages)
    }


def main() -> None:
    raw_data = pd.read_csv(
        DATA_PATH,
        parse_dates=["dteday"],
        usecols=[
            "dteday",
            "hr",
            "weekday",
            "holiday",
            "workingday",
            "cnt"
        ]
    )
    # Discard all rows after the validation period before building any inputs.
    data = raw_data[raw_data["dteday"] <= VALIDATION_END].copy()
    data["datetime"] = data["dteday"] + pd.to_timedelta(data["hr"], unit="h")
    data = data.sort_values("datetime").reset_index(drop=True)

    daily_calendar = data.drop_duplicates("dteday").set_index("dteday")
    actual_lookup = data.set_index("datetime")["cnt"]
    training_timeline = pd.date_range(
        start=data["datetime"].min(),
        end=TRAINING_END,
        freq="h"
    )
    training_target = actual_lookup.reindex(training_timeline)
    validation_dates = list(pd.date_range(
        start=VALIDATION_START,
        end=VALIDATION_END,
        freq="D"
    ))

    configurations = [
        {
            "name": "Current SARIMAX",
            "order": (1, 1, 1),
            "seasonal_order": (1, 1, 1, 24),
            "weekday_indicators": False
        },
        {
            "name": "SARIMAX with weekday indicators",
            "order": (1, 1, 1),
            "seasonal_order": (1, 1, 1, 24),
            "weekday_indicators": True
        },
        {
            "name": "SARIMAX without seasonal differencing",
            "order": (1, 1, 1),
            "seasonal_order": (1, 0, 1, 24),
            "weekday_indicators": False
        }
    ]

    results = []
    current_fit = None

    for config in configurations:
        training_exog = build_calendar_features(
            training_timeline,
            daily_calendar,
            config["weekday_indicators"]
        )
        fit, fit_seconds, converged, convergence_messages = fit_sarimax(
            training_target,
            training_exog,
            config["order"],
            config["seasonal_order"]
        )
        forecasts, rolling_seconds = rolling_forecast(
            fit,
            validation_dates,
            actual_lookup,
            daily_calendar,
            config["weekday_indicators"],
            update_method="extend"
        )

        if len(forecasts) != 24 * len(validation_dates):
            raise AssertionError("Validation must include 24 forecasts per day.")
        if forecasts["datetime"].duplicated().any():
            raise AssertionError("Validation forecasts contain duplicate timestamps.")

        results.append(summarize_validation(
            config["name"],
            config["order"],
            config["seasonal_order"],
            config["weekday_indicators"],
            forecasts,
            fit_seconds,
            rolling_seconds,
            converged,
            convergence_messages
        ))

        if config["name"] == "Current SARIMAX":
            current_fit = fit

    if current_fit is None:
        raise RuntimeError("The current SARIMAX validation run was not produced.")

    benchmark_dates = validation_dates[:7]
    append_forecasts, append_seconds = rolling_forecast(
        current_fit,
        benchmark_dates,
        actual_lookup,
        daily_calendar,
        include_weekday_indicators=False,
        update_method="append"
    )
    extend_forecasts, extend_seconds = rolling_forecast(
        current_fit,
        benchmark_dates,
        actual_lookup,
        daily_calendar,
        include_weekday_indicators=False,
        update_method="extend"
    )
    forecast_comparison = append_forecasts.merge(
        extend_forecasts,
        on=["datetime", "forecast_date", "actual_cnt"],
        suffixes=("_append", "_extend")
    )
    max_update_difference = float(
        (
            forecast_comparison["predicted_cnt_append"]
            - forecast_comparison["predicted_cnt_extend"]
        ).abs().max()
    )

    current_row = next(
        row for row in results
        if row["configuration"] == "Current SARIMAX"
    )
    current_row.update({
        "update_method_for_validation": "extend",
        "update_benchmark_days": len(benchmark_dates),
        "append_benchmark_seconds": round(append_seconds, 2),
        "extend_benchmark_seconds": round(extend_seconds, 2),
        "append_extend_max_prediction_difference": round(
            max_update_difference,
            10
        )
    })

    output = pd.DataFrame(results)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(RESULTS_PATH, index=False)

    print(f"Validation period: {VALIDATION_START.date()} to {VALIDATION_END.date()}")
    print(f"Training ends: {TRAINING_END}")
    print("Final test-period rows used: 0")
    print("\n--- SARIMAX Validation Experiments ---")
    print(output.to_string(index=False))
    print("\nSaved:", RESULTS_PATH)
    print(
        "Append vs extend maximum prediction difference:",
        round(max_update_difference, 10)
    )


if __name__ == "__main__":
    main()
