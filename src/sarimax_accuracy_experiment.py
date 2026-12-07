from __future__ import annotations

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
RF_RESULTS_PATH = (
    PROJECT_ROOT / "results" / "controlled_rf_validation_results.csv"
)
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_PATH = RESULTS_DIR / "sarimax_accuracy_experiment_results.csv"
SEGMENTS_PATH = RESULTS_DIR / "sarimax_accuracy_experiment_segments.csv"
REPORT_PATH = RESULTS_DIR / "sarimax_accuracy_experiment_report.md"

VALIDATION_WINDOWS = (
    (pd.Timestamp("2012-10-09"), pd.Timestamp("2012-11-05")),
    (pd.Timestamp("2012-11-06"), pd.Timestamp("2012-12-03")),
)
MORNING_PEAK_HOURS = (7, 8, 9)
EVENING_PEAK_HOURS = (16, 17, 18, 19)

CONFIGURATIONS = (
    {
        "name": "Current SARIMAX",
        "order": (1, 1, 1),
        "seasonal_order": (1, 1, 1, 24),
        "weekday_indicators": False,
    },
    {
        "name": "SARIMAX reduced MA/seasonal",
        "order": (0, 1, 1),
        "seasonal_order": (0, 1, 1, 24),
        "weekday_indicators": False,
    },
    {
        "name": "SARIMAX reduced AR",
        "order": (1, 1, 0),
        "seasonal_order": (1, 1, 0, 24),
        "weekday_indicators": False,
    },
    {
        "name": "Current SARIMAX + weekday indicators",
        "order": (1, 1, 1),
        "seasonal_order": (1, 1, 1, 24),
        "weekday_indicators": True,
    },
)


def build_calendar_features(
    timestamps: pd.DatetimeIndex,
    daily_calendar: pd.DataFrame,
    weekday_indicators: bool,
) -> pd.DataFrame:
    date_values = daily_calendar.reindex(timestamps.normalize())
    features = pd.DataFrame(index=timestamps)
    features["holiday"] = date_values["holiday"].to_numpy()
    features["workingday"] = date_values["workingday"].to_numpy()
    features["hour_sin"] = np.sin(2 * np.pi * timestamps.hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * timestamps.hour / 24)
    features["month_sin"] = np.sin(2 * np.pi * timestamps.month / 12)
    features["month_cos"] = np.cos(2 * np.pi * timestamps.month / 12)
    if weekday_indicators:
        weekdays = date_values["weekday"].to_numpy()
        for weekday in range(1, 7):
            features[f"weekday_{weekday}"] = (
                weekdays == weekday
            ).astype(int)
    return features.astype(float)


def load_data(validation_end: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(
        DATA_PATH,
        parse_dates=["dteday"],
        usecols=["dteday", "hr", "weekday", "holiday", "workingday", "cnt"],
    )
    data = raw[raw["dteday"] <= validation_end].copy()
    data["datetime"] = data["dteday"] + pd.to_timedelta(data["hr"], unit="h")
    data = data.sort_values("datetime").reset_index(drop=True)
    actual_lookup = data.set_index("datetime")["cnt"]
    return data, actual_lookup


def fit_sarimax(
    target: pd.Series,
    exog: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
) -> tuple:
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model = SARIMAX(
            target,
            exog=exog,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        started = time.perf_counter()
        results = model.fit(disp=False, maxiter=50)
        fit_seconds = time.perf_counter() - started

    convergence_warnings = [
        str(item.message)
        for item in captured
        if issubclass(item.category, ConvergenceWarning)
    ]
    converged = bool(results.mle_retvals.get("converged", False))
    if not converged and not convergence_warnings:
        convergence_warnings.append(
            "Optimizer results report converged=False."
        )
    return results, fit_seconds, converged, convergence_warnings


def segment_table(
    window_label: str,
    configuration: str,
    scored: pd.DataFrame,
) -> pd.DataFrame:
    frame = scored.copy()
    frame["hour"] = frame["datetime"].dt.hour
    frame["signed_error"] = frame["predicted_cnt"] - frame["actual_cnt"]

    day_type = np.select(
        [frame["weekday"] == 0, frame["weekday"] == 6],
        ["Sunday", "Saturday"],
        default="Weekday",
    )
    frame["day_type"] = day_type

    groups = [("All timestamps", frame)]
    groups.extend(
        (f"Weekday ({name})", rows)
        for name, rows in frame.groupby("day_type", sort=True)
    )
    frame["peak"] = np.select(
        [
            frame["hour"].isin(MORNING_PEAK_HOURS),
            frame["hour"].isin(EVENING_PEAK_HOURS),
        ],
        ["Morning peak", "Evening peak"],
        default="Other",
    )
    groups.extend(
        (name, rows)
        for name, rows in frame.groupby("peak", sort=True)
    )

    daily_actual = frame.groupby("forecast_date")["actual_cnt"].sum()
    low_cutoff = daily_actual.quantile(0.25)
    low_dates = set(daily_actual[daily_actual <= low_cutoff].index)
    groups.append(
        ("Low-demand days", frame[
            frame["forecast_date"].isin(low_dates)
        ])
    )

    rows = []
    for segment_name, segment in groups:
        if segment.empty:
            continue
        errors = segment["signed_error"]
        rows.append({
            "window": window_label,
            "configuration": configuration,
            "segment": segment_name,
            "observed_hours": len(errors),
            "MAE": float(errors.abs().mean()),
            "RMSE": float(np.sqrt(np.square(errors).mean())),
            "bias": float(errors.mean()),
            "overprediction_hours": int((errors > 0).sum()),
            "underprediction_hours": int((errors < 0).sum()),
        })
    return pd.DataFrame(rows)


def run_window(
    validation_start: pd.Timestamp,
    validation_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data, actual_lookup = load_data(validation_end)
    daily_calendar = data.drop_duplicates("dteday").set_index("dteday")
    training_end = validation_start - pd.Timedelta(hours=1)
    training_timeline = pd.date_range(
        start=data["datetime"].min(),
        end=training_end,
        freq="h",
    )
    training_target = actual_lookup.reindex(training_timeline)
    validation_dates = list(pd.date_range(
        validation_start,
        validation_end,
        freq="D",
    ))

    actual_rows = []
    for forecast_date in validation_dates:
        timestamps = pd.date_range(
            start=forecast_date,
            periods=24,
            freq="h",
        )
        actual_rows.append(pd.DataFrame({
            "datetime": timestamps,
            "forecast_date": forecast_date,
            "actual_cnt": actual_lookup.reindex(timestamps).to_numpy(),
        }))
    common_actual = pd.concat(actual_rows, ignore_index=True).dropna(
        subset=["actual_cnt"]
    )
    calendar_lookup = data.drop_duplicates("dteday").set_index("dteday")
    common_actual["weekday"] = common_actual["forecast_date"].map(
        calendar_lookup["weekday"]
    )

    result_rows = []
    segment_frames = []
    window_label = f"{validation_start:%Y-%m-%d} to {validation_end:%Y-%m-%d}"

    for config in CONFIGURATIONS:
        training_exog = build_calendar_features(
            training_timeline,
            daily_calendar,
            config["weekday_indicators"],
        )
        state, fit_seconds, converged, warnings_list = fit_sarimax(
            training_target,
            training_exog,
            config["order"],
            config["seasonal_order"],
        )

        forecast_rows = []
        rolling_start = time.perf_counter()
        last_observed = training_end
        for forecast_date in validation_dates:
            timestamps = pd.date_range(
                start=forecast_date,
                periods=24,
                freq="h",
            )
            if timestamps[0] <= last_observed:
                raise ValueError("Forecast origin violates chronology.")
            exog = build_calendar_features(
                timestamps,
                daily_calendar,
                config["weekday_indicators"],
            )
            prediction = state.get_forecast(
                steps=24,
                exog=exog,
            ).predicted_mean
            forecast_rows.append(pd.DataFrame({
                "datetime": timestamps,
                "forecast_date": forecast_date,
                "predicted_cnt": np.maximum(
                    0,
                    prediction.to_numpy(),
                ),
            }))
            observed = actual_lookup.reindex(timestamps)
            state = state.extend(endog=observed, exog=exog)
            last_observed = timestamps[-1]
        rolling_seconds = time.perf_counter() - rolling_start

        forecasts = pd.concat(forecast_rows, ignore_index=True)
        scored = common_actual.merge(
            forecasts,
            on=["datetime", "forecast_date"],
            how="left",
            validate="one_to_one",
        ).dropna(subset=["actual_cnt", "predicted_cnt"])
        errors = scored["predicted_cnt"] - scored["actual_cnt"]

        morning = scored[
            scored["datetime"].dt.hour.isin(MORNING_PEAK_HOURS)
        ]
        evening = scored[
            scored["datetime"].dt.hour.isin(EVENING_PEAK_HOURS)
        ]

        result_rows.append({
            "window": window_label,
            "configuration": config["name"],
            "order": str(config["order"]),
            "seasonal_order": str(config["seasonal_order"]),
            "weekday_indicators": config["weekday_indicators"],
            "validation_days": len(validation_dates),
            "forecast_hours": len(forecasts),
            "predicted_hours": int(
                forecasts["predicted_cnt"].notna().sum()
            ),
            "prediction_coverage_pct": 100 * (
                forecasts["predicted_cnt"].notna().sum()
                / len(forecasts)
            ),
            "scored_observations": len(scored),
            "MAE": float(mean_absolute_error(
                scored["actual_cnt"], scored["predicted_cnt"]
            )),
            "RMSE": float(np.sqrt(mean_squared_error(
                scored["actual_cnt"], scored["predicted_cnt"]
            ))),
            "bias": float(errors.mean()),
            "overprediction_hours": int((errors > 0).sum()),
            "underprediction_hours": int((errors < 0).sum()),
            "exact_hours": int((errors == 0).sum()),
            "morning_peak_MAE": float(
                (morning["predicted_cnt"] - morning["actual_cnt"])
                .abs().mean()
            ),
            "evening_peak_MAE": float(
                (evening["predicted_cnt"] - evening["actual_cnt"])
                .abs().mean()
            ),
            "fit_seconds": fit_seconds,
            "rolling_seconds": rolling_seconds,
            "runtime_seconds": fit_seconds + rolling_seconds,
            "fit_converged": converged,
            "convergence_warnings": " | ".join(warnings_list),
        })
        segment_frames.append(segment_table(
            window_label,
            config["name"],
            scored,
        ))

    return pd.DataFrame(result_rows), pd.concat(
        segment_frames,
        ignore_index=True,
    )


def create_report(
    results: pd.DataFrame,
    segments: pd.DataFrame,
) -> str:
    lines = [
        "# SARIMAX Accuracy Improvement Experiment",
        "",
        "Existing configuration: `order=(1,1,1)`, "
        "`seasonal_order=(1,1,1,24)`, no weekday indicators, "
        "calendar exogenous inputs for holiday, working day, and cyclic "
        "hour/month features.",
        "",
        "The seasonal period is 24 hours. No 168-hour configuration was tested "
        "because the project already establishes 24-hour daily seasonality and "
        "the existing 24-hour seasonal fit is expensive.",
        "",
    ]
    for window, window_results in results.groupby("window", sort=True):
        lines.extend([
            f"## Validation: {window}",
            "",
            "| Configuration | MAE | RMSE | Bias | Fit | Rolling | Runtime | "
            "Converged | Coverage |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|",
        ])
        for row in window_results.sort_values(
            ["MAE", "RMSE", "runtime_seconds"]
        ).itertuples(index=False):
            lines.append(
                f"| {row.configuration} | {row.MAE:.2f} | "
                f"{row.RMSE:.2f} | {row.bias:.2f} | "
                f"{row.fit_seconds:.2f} s | "
                f"{row.rolling_seconds:.2f} s | "
                f"{row.runtime_seconds:.2f} s | "
                f"{'Yes' if row.fit_converged else 'No'} | "
                f"{row.prediction_coverage_pct:.1f}% |"
            )

    lines.extend([
        "",
        "## Existing Model Comparison",
        "",
        "From saved earlier validation results:",
        "",
        "- Random Forest historical: 58.34 MAE / 98.53 RMSE "
        "for Oct 9–Nov 5.",
        "- Random Forest lag24-only: 55.76 MAE / 90.84 RMSE "
        "for Oct 9–Nov 5.",
        "- Random Forest historical: 56.00 MAE / 87.40 RMSE "
        "for Nov 6–Dec 3.",
        "- Random Forest lag24-only: 49.93 MAE / 84.78 RMSE "
        "for Nov 6–Dec 3.",
        "- Saved December comparison: Random Forest 44.45 MAE / "
        "71.32 RMSE; SARIMAX 68.81 / 104.70.",
        "",
        "These final-test figures are reference context only and were not "
        "used for candidate selection.",
        "",
        "## Robustness",
        "",
        "| Window | Configuration | Segment | MAE | RMSE | Bias |",
        "|---|---|---|---:|---:|---:|",
    ])
    selected_segments = segments[
        segments["segment"].isin([
            "Morning peak",
            "Evening peak",
            "Low-demand days",
            "Weekday (Weekday)",
            "Weekday (Saturday)",
            "Weekday (Sunday)",
        ])
    ]
    for row in selected_segments.sort_values(
        ["window", "segment", "MAE"]
    ).itertuples(index=False):
        lines.append(
            f"| {row.window} | {row.configuration} | {row.segment} | "
            f"{row.MAE:.2f} | {row.RMSE:.2f} | {row.bias:.2f} |"
        )

    lines.extend([
        "",
        "## Recommendation",
        "",
        "No SARIMAX candidate should replace the existing configuration "
        "until the saved experiment is reviewed against both earlier windows.",
        "",
        "No December 4–31 forecast was regenerated or used for tuning.",
        "",
    ])
    return "\n".join(lines)


def run_experiment() -> None:
    result_frames = []
    segment_frames = []
    for start, end in VALIDATION_WINDOWS:
        results, segments = run_window(start, end)
        result_frames.append(results)
        segment_frames.append(segments)

    results = pd.concat(result_frames, ignore_index=True)
    segments = pd.concat(segment_frames, ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False, float_format="%.4f")
    segments.to_csv(SEGMENTS_PATH, index=False, float_format="%.4f")
    REPORT_PATH.write_text(
        create_report(results, segments),
        encoding="utf-8",
    )
    print(results.to_string(index=False))
    print(f"\nSaved: {RESULTS_PATH}")
    print(f"Saved: {SEGMENTS_PATH}")
    print(f"Saved: {REPORT_PATH}")


if __name__ == "__main__":
    run_experiment()
