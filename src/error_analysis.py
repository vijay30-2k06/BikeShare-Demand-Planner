from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORECASTS_PATH = PROJECT_ROOT / "results" / "rolling_forecasts.csv"
COMPARISON_PATH = PROJECT_ROOT / "results" / "model_comparison.csv"
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
DAILY_RESULTS_PATH = RESULTS_DIR / "error_analysis.csv"
HOURLY_RESULTS_PATH = RESULTS_DIR / "error_analysis_hourly.csv"
SEGMENT_RESULTS_PATH = RESULTS_DIR / "error_analysis_segments.csv"
PEAK_RESULTS_PATH = RESULTS_DIR / "error_analysis_peak_periods.csv"
CHARTS_PATH = RESULTS_DIR / "error_analysis_charts.html"
TEST_START = pd.Timestamp("2012-12-04")
TEST_END = pd.Timestamp("2012-12-31")
MODEL_NAMES = (
    "Random Forest",
    "SARIMAX",
    "Same-hour-last-week baseline",
)
MORNING_PEAK_HOURS = range(7, 10)
EVENING_PEAK_HOURS = range(16, 20)


def load_day_calendar() -> pd.DataFrame:
    calendar_data = pd.read_csv(
        DATA_PATH,
        usecols=["dteday", "weekday", "holiday"],
        parse_dates=["dteday"],
    )
    inconsistent = calendar_data.groupby("dteday")[
        ["weekday", "holiday"]
    ].nunique().gt(1).any(axis=1)
    if inconsistent.any():
        raise ValueError("Calendar labels are inconsistent within a date.")

    calendar = (
        calendar_data.drop_duplicates("dteday")
        .set_index("dteday")
        .sort_index()
    )
    is_holiday = calendar["holiday"].astype(bool)
    is_weekend = calendar["weekday"].isin([0, 6])
    calendar["day_type"] = np.select(
        [is_holiday, is_weekend],
        ["Holiday", "Weekend"],
        default="Weekday",
    )
    return calendar[["weekday", "holiday", "day_type"]]


def validate_final_test_period(forecasts: pd.DataFrame) -> pd.DataFrame:
    required_columns = {
        "datetime",
        "forecast_date",
        "model_name",
        "predicted_cnt",
        "actual_cnt",
    }
    missing_columns = required_columns.difference(forecasts.columns)
    if missing_columns:
        raise ValueError(f"Forecast file is missing columns: {sorted(missing_columns)}")

    frame = forecasts.copy()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame["forecast_date"] = pd.to_datetime(frame["forecast_date"]).dt.normalize()
    frame["predicted_cnt"] = pd.to_numeric(
        frame["predicted_cnt"], errors="coerce"
    )
    frame["actual_cnt"] = pd.to_numeric(frame["actual_cnt"], errors="coerce")

    expected_dates = pd.date_range(TEST_START, TEST_END, freq="D")
    actual_dates = pd.DatetimeIndex(frame["forecast_date"].drop_duplicates())
    if not actual_dates.sort_values().equals(expected_dates):
        raise ValueError("Saved forecasts must cover Dec 4–31, 2012 exactly.")
    if set(frame["model_name"].dropna().unique()) != set(MODEL_NAMES):
        raise ValueError("Saved forecasts must contain all three expected models.")
    if frame.duplicated(["forecast_date", "model_name", "datetime"]).any():
        raise ValueError("Saved forecasts contain duplicate model timestamps.")
    if not frame["datetime"].dt.normalize().equals(frame["forecast_date"]):
        raise ValueError("Forecast timestamps do not match their forecast dates.")

    counts = frame.groupby(["forecast_date", "model_name"]).size()
    if not counts.eq(24).all() or len(counts) != 28 * len(MODEL_NAMES):
        raise ValueError("Each model must have 24 saved predictions per test date.")
    return frame


def build_paired_hourly(
    forecasts: pd.DataFrame,
    day_calendar: pd.DataFrame,
) -> pd.DataFrame:
    if forecasts.duplicated(["datetime", "model_name"]).any():
        raise ValueError("Forecasts must be unique by timestamp and model.")
    actual_counts = forecasts.groupby("datetime")["actual_cnt"].nunique(
        dropna=True
    )
    if actual_counts.gt(1).any():
        raise ValueError("Models have inconsistent actual values for a timestamp.")

    prediction_wide = forecasts.pivot(
        index="datetime",
        columns="model_name",
        values="predicted_cnt",
    )
    if set(prediction_wide.columns) != set(MODEL_NAMES):
        raise ValueError("Cannot pair forecasts without all three models.")

    paired = prediction_wide.join(
        forecasts.groupby("datetime")["actual_cnt"].first().rename("actual_cnt")
    )
    paired["forecast_date"] = paired.index.normalize()
    paired = paired.reset_index()

    missing_calendar = set(paired["forecast_date"]).difference(day_calendar.index)
    if missing_calendar:
        raise ValueError("Calendar labels are missing for one or more test dates.")
    paired["day_type"] = paired["forecast_date"].map(day_calendar["day_type"])
    paired["weekday"] = paired["forecast_date"].map(day_calendar["weekday"])
    paired["holiday"] = paired["forecast_date"].map(day_calendar["holiday"])
    paired["hour"] = paired["datetime"].dt.hour
    return paired


def common_observations(paired: pd.DataFrame) -> pd.DataFrame:
    return paired.dropna(subset=["actual_cnt", *MODEL_NAMES]).copy()


def _error_values(predicted: pd.Series, actual: pd.Series) -> pd.Series:
    return pd.to_numeric(predicted) - pd.to_numeric(actual)


def daily_error_table(paired: pd.DataFrame) -> pd.DataFrame:
    common = common_observations(paired)
    overall_hourly_absolute_error = {
        model: _error_values(common[model], common["actual_cnt"]).abs().sum()
        for model in MODEL_NAMES
    }

    rows = []
    for forecast_date, day in common.groupby("forecast_date", sort=True):
        actual_total = float(day["actual_cnt"].sum())
        observed_hours = len(day)
        for model in MODEL_NAMES:
            predicted_total = float(day[model].sum())
            signed_error = predicted_total - actual_total
            absolute_error = abs(signed_error)
            hourly_absolute_error = float(
                _error_values(day[model], day["actual_cnt"]).abs().sum()
            )
            rows.append({
                "forecast_date": forecast_date,
                "model_name": model,
                "day_type": day["day_type"].iloc[0],
                "weekday": int(day["weekday"].iloc[0]),
                "holiday": int(day["holiday"].iloc[0]),
                "observed_hours": observed_hours,
                "actual_total_common_hours": actual_total,
                "predicted_total_common_hours": predicted_total,
                "signed_error": signed_error,
                "absolute_error": absolute_error,
                "signed_percentage_error": (
                    100 * signed_error / actual_total
                    if actual_total != 0
                    else np.nan
                ),
                "absolute_percentage_error": (
                    100 * absolute_error / actual_total
                    if actual_total != 0
                    else np.nan
                ),
                "hourly_absolute_error": hourly_absolute_error,
                "share_of_model_hourly_absolute_error_pct": (
                    100 * hourly_absolute_error / overall_hourly_absolute_error[model]
                    if overall_hourly_absolute_error[model] != 0
                    else np.nan
                ),
            })

    daily = pd.DataFrame(rows)
    rf_rank = (
        daily[daily["model_name"] == "Random Forest"]
        .sort_values(
            ["absolute_error", "forecast_date"],
            ascending=[False, True],
        )
        .assign(rf_error_rank=lambda frame: np.arange(1, len(frame) + 1))
        .set_index("forecast_date")["rf_error_rank"]
    )
    daily["rf_error_rank"] = daily["forecast_date"].map(rf_rank).astype(int)
    return daily.sort_values(["forecast_date", "model_name"]).reset_index(drop=True)


def _metric_row(
    group_name: str,
    model: str,
    rows: pd.DataFrame,
) -> dict:
    errors = _error_values(rows[model], rows["actual_cnt"])
    return {
        "group": group_name,
        "model_name": model,
        "observed_hours": len(rows),
        "MAE": float(errors.abs().mean()),
        "RMSE": float(np.sqrt(np.square(errors).mean())),
        "bias": float(errors.mean()),
    }


def error_summary_tables(
    paired: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    common = common_observations(paired)

    segment_groups = [("All test timestamps", common)]
    segment_groups.extend(
        (str(day_type), rows)
        for day_type, rows in common.groupby("day_type", sort=True)
    )
    segment_rows = [
        _metric_row(group_name, model, rows)
        for group_name, rows in segment_groups
        for model in MODEL_NAMES
    ]

    hourly_rows = [
        {
            "hour": int(hour),
            **_metric_row("hour", model, rows),
            "mean_actual": float(rows["actual_cnt"].mean()),
            "mean_predicted": float(rows[model].mean()),
        }
        for hour, rows in common.groupby("hour", sort=True)
        for model in MODEL_NAMES
    ]

    peak_period = pd.Series(
        np.select(
            [
                common["hour"].isin(MORNING_PEAK_HOURS),
                common["hour"].isin(EVENING_PEAK_HOURS),
            ],
            ["Morning peak (07:00-09:00)", "Evening peak (16:00-19:00)"],
            default="Other hours",
        ),
        index=common.index,
    )
    common = common.assign(peak_period=peak_period)
    peak_rows = [
        _metric_row(str(period), model, rows)
        for period, rows in common.groupby("peak_period", sort=True)
        for model in MODEL_NAMES
    ]
    return (
        pd.DataFrame(segment_rows),
        pd.DataFrame(hourly_rows),
        pd.DataFrame(peak_rows),
    )


def validate_against_saved_comparison(
    segments: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    overall = segments[segments["group"] == "All test timestamps"].set_index(
        "model_name"
    )
    saved = comparison.set_index("model_name")
    for model in MODEL_NAMES:
        measured = overall.loc[model]
        reference = saved.loc[model]
        if int(measured["observed_hours"]) != int(reference["evaluated_hours"]):
            raise ValueError(f"Observed timestamp count differs for {model}.")
        for metric in ("MAE", "RMSE"):
            if not np.isclose(
                measured[metric],
                reference[metric],
                atol=0.011,
                rtol=0,
            ):
                raise ValueError(
                    f"Recomputed {metric} for {model} does not match the saved comparison."
                )


def create_charts(
    daily: pd.DataFrame,
    hourly: pd.DataFrame,
    paired: pd.DataFrame,
) -> None:
    daily_pivot = daily.pivot(
        index="forecast_date",
        columns="model_name",
        values="predicted_total_common_hours",
    )
    actual_daily = daily.groupby("forecast_date")[
        "actual_total_common_hours"
    ].first()

    actual_vs_predicted = go.Figure()
    actual_vs_predicted.add_trace(go.Scatter(
        x=actual_daily.index,
        y=actual_daily,
        mode="lines+markers",
        name="Actual",
        line={"color": "#222222", "width": 3},
    ))
    for model in MODEL_NAMES:
        actual_vs_predicted.add_trace(go.Scatter(
            x=daily_pivot.index,
            y=daily_pivot[model],
            mode="lines+markers",
            name=model,
        ))
    actual_vs_predicted.update_layout(
        title="Daily actual vs predicted rentals (common observed hours)",
        xaxis_title="Forecast date",
        yaxis_title="Rentals over observed hours",
        hovermode="x unified",
    )

    daily_error = go.Figure()
    for model in MODEL_NAMES:
        model_rows = daily[daily["model_name"] == model]
        daily_error.add_trace(go.Scatter(
            x=model_rows["forecast_date"],
            y=model_rows["signed_error"],
            mode="lines+markers",
            name=model,
        ))
    daily_error.add_hline(y=0, line_dash="dash", line_color="#555555")
    daily_error.update_layout(
        title="Daily signed prediction error (predicted minus actual)",
        xaxis_title="Forecast date",
        yaxis_title="Difference in rentals",
        hovermode="x unified",
    )

    hourly_error = go.Figure()
    for model in MODEL_NAMES:
        model_rows = hourly[hourly["model_name"] == model]
        hourly_error.add_trace(go.Scatter(
            x=model_rows["hour"],
            y=model_rows["MAE"],
            mode="lines+markers",
            name=model,
        ))
    hourly_error.update_layout(
        title="Hour-wise MAE",
        xaxis_title="Hour of day",
        yaxis_title="MAE (rentals)",
        xaxis={"tickmode": "linear", "dtick": 1},
        hovermode="x unified",
    )

    scatter = go.Figure()
    common = common_observations(paired)
    for model in MODEL_NAMES:
        scatter.add_trace(go.Scatter(
            x=common["actual_cnt"],
            y=common[model],
            mode="markers",
            name=model,
            opacity=0.62,
            marker={"size": 7},
        ))
    maximum = float(
        max(common["actual_cnt"].max(), common[list(MODEL_NAMES)].max().max())
    )
    scatter.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=maximum,
        y1=maximum,
        line={"color": "#222222", "dash": "dash"},
    )
    scatter.update_layout(
        title="Hourly actual vs predicted rentals (common timestamps)",
        xaxis_title="Actual rentals",
        yaxis_title="Predicted rentals",
    )

    charts = [
        ("Daily actual vs predicted", actual_vs_predicted),
        ("Daily prediction error", daily_error),
        ("Hour-wise MAE", hourly_error),
        ("Actual vs predicted scatter", scatter),
    ]
    html_parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Bike-share forecast error analysis</title>",
        "<style>body{font-family:Arial,sans-serif;margin:24px;color:#202124}"
        ".chart{max-width:1200px;margin:0 auto 38px}</style></head><body>",
        "<h1>Bike-Share Demand Planner: Final Test Error Analysis</h1>",
    ]
    for index, (title, figure) in enumerate(charts):
        html_parts.append(
            f"<section class='chart'><h2>{escape(title)}</h2>"
            + figure.to_html(
                full_html=False,
                include_plotlyjs=True if index == 0 else False,
                config={"responsive": True},
            )
            + "</section>"
        )
    html_parts.append("</body></html>")
    CHARTS_PATH.write_text("\n".join(html_parts), encoding="utf-8")


def run_error_analysis() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    forecasts = pd.read_csv(
        FORECASTS_PATH,
        parse_dates=["datetime", "forecast_date"],
    )
    forecasts = validate_final_test_period(forecasts)
    calendar = load_day_calendar()
    paired = build_paired_hourly(forecasts, calendar)
    common = common_observations(paired)
    daily = daily_error_table(paired)
    segments, hourly, peak_periods = error_summary_tables(paired)
    comparison = pd.read_csv(COMPARISON_PATH)
    validate_against_saved_comparison(segments, comparison)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DAILY_RESULTS_PATH, index=False, float_format="%.4f")
    hourly.to_csv(HOURLY_RESULTS_PATH, index=False, float_format="%.4f")
    segments.to_csv(SEGMENT_RESULTS_PATH, index=False, float_format="%.4f")
    peak_periods.to_csv(PEAK_RESULTS_PATH, index=False, float_format="%.4f")
    create_charts(daily, hourly, paired)

    top_rf_dates = daily[
        daily["model_name"] == "Random Forest"
    ].sort_values("rf_error_rank").head(5)
    top_five_error_share = top_rf_dates[
        "share_of_model_hourly_absolute_error_pct"
    ].sum()
    print(f"Common observed timestamps (all models): {len(common)}")
    print("\n--- Overall and day-type metrics ---")
    print(segments.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print("\n--- Five largest Random Forest daily-total errors ---")
    print(top_rf_dates[[
        "forecast_date",
        "observed_hours",
        "actual_total_common_hours",
        "predicted_total_common_hours",
        "absolute_error",
        "absolute_percentage_error",
        "share_of_model_hourly_absolute_error_pct",
    ]].to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(
        "\nTop five dates' share of total Random Forest hourly absolute error: "
        f"{top_five_error_share:.2f}%"
    )
    print("\n--- Peak-period metrics ---")
    print(peak_periods.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"\nCharts: {CHARTS_PATH}")
    return daily, hourly, segments


if __name__ == "__main__":
    run_error_analysis()
