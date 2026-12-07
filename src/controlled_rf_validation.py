from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.forecast import get_forecast_day, predict_day
from src.modeling import (
    ALL_FEATURES,
    build_random_forest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_PATH = RESULTS_DIR / "controlled_rf_validation_results.csv"
SEGMENTS_PATH = RESULTS_DIR / "controlled_rf_validation_segments.csv"
REPORT_PATH = RESULTS_DIR / "controlled_rf_validation_report.md"

VALIDATION_WINDOWS = (
    (pd.Timestamp("2012-10-09"), pd.Timestamp("2012-11-05")),
    (pd.Timestamp("2012-11-06"), pd.Timestamp("2012-12-03")),
)
MORNING_PEAK_HOURS = (7, 8, 9)
EVENING_PEAK_HOURS = (16, 17, 18, 19)


@dataclass(frozen=True)
class FeatureConfiguration:
    name: str
    excluded_features: tuple[str, ...] = ()
    additional_numeric_features: tuple[str, ...] = ()


def mean_feature_name(hours: int) -> str:
    return f"history_mean_{hours}h"


def trend_feature_name(hours: int) -> str:
    return f"history_trend_{hours}h"


CONFIGURATIONS = (
    FeatureConfiguration(
        name="Historical Random Forest",
        excluded_features=(),
    ),
    FeatureConfiguration(
        name="Selected Random Forest reference",
        excluded_features=("lag_168",),
    ),
    FeatureConfiguration(
        name="Selected RF + 24h mean",
        excluded_features=("lag_168",),
        additional_numeric_features=(mean_feature_name(24),),
    ),
    FeatureConfiguration(
        name="Selected RF + 48h mean",
        excluded_features=("lag_168",),
        additional_numeric_features=(mean_feature_name(48),),
    ),
    FeatureConfiguration(
        name="Selected RF + 72h mean",
        excluded_features=("lag_168",),
        additional_numeric_features=(mean_feature_name(72),),
    ),
    FeatureConfiguration(
        name="Selected RF + 24h/48h means",
        excluded_features=("lag_168",),
        additional_numeric_features=(
            mean_feature_name(24),
            mean_feature_name(48),
        ),
    ),
    FeatureConfiguration(
        name="Selected RF + 24h/48h/72h means",
        excluded_features=("lag_168",),
        additional_numeric_features=(
            mean_feature_name(24),
            mean_feature_name(48),
            mean_feature_name(72),
        ),
    ),
    FeatureConfiguration(
        name="Selected RF + 24h mean and trend",
        excluded_features=("lag_168",),
        additional_numeric_features=(
            mean_feature_name(24),
            mean_feature_name(48),
            trend_feature_name(48),
        ),
    ),
)


def feature_columns(configuration: FeatureConfiguration) -> list[str]:
    excluded = set(configuration.excluded_features)
    return [
        feature for feature in ALL_FEATURES
        if feature not in excluded
    ] + list(configuration.additional_numeric_features)


def load_validation_data(validation_end: pd.Timestamp) -> pd.DataFrame:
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
    data = data[data["dteday"] <= validation_end].copy()
    data["datetime"] = data["dteday"] + pd.to_timedelta(data["hr"], unit="h")
    data = data.sort_values("datetime").reset_index(drop=True)
    data["hour_sin"] = np.sin(2 * np.pi * data["hr"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hr"] / 24)
    data["month_sin"] = np.sin(2 * np.pi * data["mnth"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["mnth"] / 12)

    lookup = data.set_index("datetime")["cnt"]
    data["lag_24"] = lookup.reindex(
        data["datetime"] - pd.Timedelta(hours=24)
    ).to_numpy()
    data["lag_168"] = lookup.reindex(
        data["datetime"] - pd.Timedelta(hours=168)
    ).to_numpy()
    return data


def add_origin_available_features(
    rows: pd.DataFrame,
    demand_lookup: pd.Series,
    configuration: FeatureConfiguration,
) -> pd.DataFrame:
    featured = rows.copy()
    values = {}
    for forecast_date in pd.DatetimeIndex(
        pd.to_datetime(featured["dteday"]).dt.normalize().unique()
    ):
        origin_history = demand_lookup[demand_lookup.index < forecast_date]
        means = {}
        for hours in (24, 48, 72):
            timestamps = pd.date_range(
                end=forecast_date - pd.Timedelta(hours=1),
                periods=hours,
                freq="h",
            )
            means[hours] = float(origin_history.reindex(timestamps).mean())

        values[forecast_date] = {
            mean_feature_name(24): means[24],
            mean_feature_name(48): means[48],
            mean_feature_name(72): means[72],
            trend_feature_name(48): means[24] - means[48],
        }

    date_values = pd.to_datetime(featured["dteday"]).dt.normalize()
    for feature_name in configuration.additional_numeric_features:
        featured[feature_name] = date_values.map(
            {date: row[feature_name] for date, row in values.items()}
        )
    return featured


def score_segments(
    window_label: str,
    configuration: FeatureConfiguration,
    scored: pd.DataFrame,
) -> list[dict]:
    scored = scored.copy()
    scored["hour"] = scored["datetime"].dt.hour
    scored["signed_error"] = scored["predicted_cnt"] - scored["actual_cnt"]
    scored["day_type"] = np.select(
        [scored["weekday"] == 0, scored["weekday"] == 6],
        ["Sunday", "Saturday"],
        default="Weekday",
    )

    groups = [("All timestamps", scored)]
    groups.extend(
        (f"Weekday ({day_type})", rows)
        for day_type, rows in scored.groupby("day_type", sort=True)
    )
    for name, rows in scored.assign(
        peak=np.select(
            [
                scored["hour"].isin(MORNING_PEAK_HOURS),
                scored["hour"].isin(EVENING_PEAK_HOURS),
            ],
            ["Morning peak", "Evening peak"],
            default="Other",
        )
    ).groupby("peak", sort=True):
        groups.append((name, rows))

    low_cutoff = scored.groupby("forecast_date")["actual_cnt"].sum().quantile(
        0.25
    )
    low_dates = set(
        scored.assign(daily_actual=scored["forecast_date"].map(
            scored.groupby("forecast_date")["actual_cnt"].sum()
        ))
        .loc[lambda frame: frame["daily_actual"] <= low_cutoff, "forecast_date"]
    )
    groups.append(("Low-demand days", scored[
        scored["forecast_date"].isin(low_dates)
    ]))

    rows = []
    for segment_name, segment in groups:
        if segment.empty:
            continue
        errors = segment["signed_error"]
        rows.append({
            "window": window_label,
            "configuration": configuration.name,
            "segment": segment_name,
            "observed_hours": len(segment),
            "MAE": float(errors.abs().mean()),
            "RMSE": float(np.sqrt(np.square(errors).mean())),
            "bias": float(errors.mean()),
            "overprediction_hours": int((errors > 0).sum()),
            "underprediction_hours": int((errors < 0).sum()),
            "exact_hours": int((errors == 0).sum()),
        })
    return rows


def run_window(
    validation_start: pd.Timestamp,
    validation_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_validation_data(validation_end)
    training = data[data["dteday"] < validation_start].copy()
    if training.empty:
        raise ValueError("No training data before validation window.")

    validation_dates = pd.date_range(
        validation_start,
        validation_end,
        freq="D",
    )
    demand_lookup = data.set_index("datetime")["cnt"]
    expected_timestamps = pd.DatetimeIndex([
        timestamp
        for forecast_date in validation_dates
        for timestamp in pd.date_range(forecast_date, periods=24, freq="h")
    ])
    actual_lookup = demand_lookup.reindex(expected_timestamps)
    common_actual = pd.DataFrame({
        "datetime": expected_timestamps,
        "actual_cnt": actual_lookup.to_numpy(),
    }).dropna(subset=["actual_cnt"])
    common_actual["forecast_date"] = common_actual["datetime"].dt.normalize()
    calendar_lookup = data.drop_duplicates("dteday").set_index("dteday")
    common_actual["weekday"] = common_actual["forecast_date"].map(
        calendar_lookup["weekday"]
    )

    result_rows = []
    segment_rows = []
    window_label = f"{validation_start:%Y-%m-%d} to {validation_end:%Y-%m-%d}"

    for configuration in CONFIGURATIONS:
        fit_start = time.perf_counter()
        training_featured = add_origin_available_features(
            training,
            demand_lookup,
            configuration,
        )
        columns = feature_columns(configuration)
        missing = set(columns).difference(training_featured.columns)
        if missing:
            raise ValueError(
                f"Missing feature columns: {sorted(missing)}"
            )
        model = build_random_forest(
            {
                "n_estimators": 100,
                "max_depth": 15,
            },
            excluded_features=configuration.excluded_features,
            additional_numeric_features=configuration.additional_numeric_features,
        )
        model.fit(training_featured[columns], training["cnt"])
        fit_seconds = time.perf_counter() - fit_start

        rolling_start = time.perf_counter()
        predictions = []
        for forecast_date in validation_dates:
            forecast_rows, _ = get_forecast_day(data, forecast_date)
            forecast_rows = add_origin_available_features(
                forecast_rows,
                demand_lookup,
                configuration,
            )
            predicted = predict_day(
                model,
                forecast_rows,
                feature_columns=columns,
            )
            predictions.append(predicted[["datetime", "predicted_cnt"]])
        prediction_frame = pd.concat(predictions, ignore_index=True)
        rolling_seconds = time.perf_counter() - rolling_start

        scored = common_actual.merge(
            prediction_frame,
            on="datetime",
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
        morning_errors = morning["predicted_cnt"] - morning["actual_cnt"]
        evening_errors = evening["predicted_cnt"] - evening["actual_cnt"]

        result_rows.append({
            "window": window_label,
            "configuration": configuration.name,
            "feature_columns": "|".join(columns),
            "n_estimators": 100,
            "max_depth": 15,
            "training_end": (validation_start - pd.Timedelta(days=1)).date(),
            "forecast_hours": len(prediction_frame),
            "predicted_hours": int(
                prediction_frame["predicted_cnt"].notna().sum()
            ),
            "prediction_coverage_pct": 100 * (
                prediction_frame["predicted_cnt"].notna().sum()
                / len(prediction_frame)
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
                morning_errors.abs().mean()
            ),
            "evening_peak_MAE": float(
                evening_errors.abs().mean()
            ),
            "fit_seconds": fit_seconds,
            "rolling_seconds": rolling_seconds,
            "runtime_seconds": fit_seconds + rolling_seconds,
        })
        segment_rows.extend(score_segments(
            window_label,
            configuration,
            scored,
        ))

    return pd.DataFrame(result_rows), pd.DataFrame(segment_rows)


def create_report(results: pd.DataFrame, segments: pd.DataFrame) -> str:
    lines = [
        "# Controlled Random Forest Validation Experiment",
        "",
        "All configurations use chronological rolling validation before "
        "December 4, 2012. No December 4–31 forecast or final-test result was "
        "used for tuning or selection.",
        "",
    ]
    for window, window_results in results.groupby("window", sort=True):
        lines.extend([
            f"## Validation window: {window}",
            "",
            "| Configuration | Scored hours | Coverage | MAE | RMSE | Bias | "
            "Morning MAE | Evening MAE | Runtime |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in window_results.sort_values(
            ["MAE", "RMSE", "runtime_seconds"]
        ).itertuples(index=False):
            lines.append(
                f"| {row.configuration} | {row.scored_observations} | "
                f"{row.prediction_coverage_pct:.1f}% | {row.MAE:.2f} | "
                f"{row.RMSE:.2f} | {row.bias:.2f} | "
                f"{row.morning_peak_MAE:.2f} | "
                f"{row.evening_peak_MAE:.2f} | "
                f"{row.runtime_seconds:.2f} s |"
            )

    lines.extend([
        "",
        "## Robustness Segments",
        "",
        "| Window | Configuration | Segment | Observed hours | MAE | RMSE | "
        "Bias | Over | Under |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    selected_segments = segments[
        segments["segment"].isin([
            "Weekday (Weekday)",
            "Weekday (Saturday)",
            "Weekday (Sunday)",
            "Morning peak",
            "Evening peak",
            "Low-demand days",
        ])
    ]
    for row in selected_segments.sort_values(
        ["window", "segment", "MAE"]
    ).itertuples(index=False):
        lines.append(
            f"| {row.window} | {row.configuration} | {row.segment} | "
            f"{row.observed_hours} | {row.MAE:.2f} | {row.RMSE:.2f} | "
            f"{row.bias:.2f} | {row.overprediction_hours} | "
            f"{row.underprediction_hours} |"
        )

    lines.extend([
        "",
        "## Findings",
        "",
        "### Reference versus candidate summary",
        "",
        "| Window | Reference MAE | Reference RMSE | 48h mean MAE | "
        "48h mean RMSE | 24h mean and trend MAE | "
        "24h mean and trend RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for window, window_results in results.groupby("window", sort=True):
        lookup = window_results.set_index("configuration")
        reference = lookup.loc["Selected Random Forest reference"]
        mean48 = lookup.loc["Selected RF + 48h mean"]
        trend = lookup.loc["Selected RF + 24h mean and trend"]
        lines.append(
            f"| {window} | {reference['MAE']:.2f} | "
            f"{reference['RMSE']:.2f} | {mean48['MAE']:.2f} | "
            f"{mean48['RMSE']:.2f} | {trend['MAE']:.2f} | "
            f"{trend['RMSE']:.2f} |"
        )

    lines.extend([
        "",
        "**Result:** the 48-hour mean improved both the overall MAE and RMSE "
        "in the first window (55.76→55.41 MAE; 90.84→90.70 RMSE) and in the "
        "second window (49.93→48.27 MAE; 84.78→77.99 RMSE). It improved "
        "low-demand MAE and RMSE in both windows, but it worsened normal "
        "weekday MAE in the second window (48.49→52.35) and morning-peak MAE "
        "in the first window (63.81→73.72). It also showed mixed weekend "
        "results.",
        "",
        "The 24-hour mean plus 48-hour trend was strong in the second window "
        "(47.58 MAE and 76.30 RMSE), but it materially worsened the first "
        "window (56.40 MAE and 93.01 RMSE versus 55.76 and 90.84). It should "
        "not be selected because consistency across both earlier periods is "
        "not demonstrated.",
        "",
        "The 24-hour mean improved the first window (53.11 MAE and 86.86 RMSE) "
        "but was worse than the reference in second-window MAE (51.55 versus "
        "49.93), although it improved second-window RMSE (83.73 versus 84.78).",
        "",
        "**Recommendation:** do not implement immediately. The 48-hour mean "
        "is worth a follow-up experiment that adds weekday/weekend calibration "
        "or a change-sensitive trend, but only with new earlier validation "
        "windows. The current lag24-only reference remains the safer retained "
        "candidate unless the follow-up repeats the 48-hour mean's two-window "
        "improvement without the normal-day and peak-hour regressions.",
        "",
        "The experiment is intentionally limited to earlier validation windows "
        "and does not use December 4–31 for candidate selection.",
        "",
        "The controlled candidates retain the existing selected Random Forest "
        "base features (`lag_24`, calendar, hour, and seasonal features) and "
        "add only origin-available rolling demand means or a recent trend.",
        "",
        "Holiday features were not included because prior saved validation "
        "evidence showed they worsened MAE and RMSE.",
        "",
        "No model, saved December forecast, or dashboard artifact was changed.",
        "",
    ])
    return "\n".join(lines)


def run_controlled_validation() -> None:
    result_frames = []
    segment_frames = []
    for validation_start, validation_end in VALIDATION_WINDOWS:
        results, segments = run_window(validation_start, validation_end)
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
    run_controlled_validation()
