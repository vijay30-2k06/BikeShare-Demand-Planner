from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORECASTS_PATH = PROJECT_ROOT / "results" / "rolling_forecasts.csv"
COMPARISON_PATH = PROJECT_ROOT / "results" / "model_comparison.csv"
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
HOLIDAY_RESULTS_PATH = (
    PROJECT_ROOT / "results" / "holiday_validation_results.csv"
)
FEATURE_RESULTS_PATH = (
    PROJECT_ROOT / "results" / "feature_experiment_results.csv"
)
FINAL_FEATURE_RESULTS_PATH = (
    PROJECT_ROOT / "results" / "final_feature_validation.csv"
)
RESULTS_DIR = PROJECT_ROOT / "results"

START = pd.Timestamp("2012-12-20")
END = pd.Timestamp("2012-12-30")
MODEL_NAMES = (
    "Random Forest",
    "Same-hour-last-week baseline",
    "SARIMAX",
)
MORNING_PEAK_HOURS = range(7, 10)
EVENING_PEAK_HOURS = range(16, 20)


def load_analysis_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    forecasts = pd.read_csv(
        FORECASTS_PATH,
        parse_dates=["datetime", "forecast_date"],
    )
    data = pd.read_csv(
        DATA_PATH,
        parse_dates=["dteday"],
    )
    comparison = pd.read_csv(COMPARISON_PATH)

    forecasts = forecasts[
        forecasts["forecast_date"].between(
            START.normalize(),
            END.normalize(),
            inclusive="both",
        )
    ].copy()
    if set(forecasts["model_name"].dropna().unique()) != set(MODEL_NAMES):
        raise ValueError("Target-period forecasts do not contain all three models.")
    if forecasts.duplicated(["datetime", "model_name"]).any():
        raise ValueError("Target-period forecasts contain duplicate timestamps.")
    return forecasts, data, comparison


def build_common_hourly(
    forecasts: pd.DataFrame,
) -> pd.DataFrame:
    prediction_wide = forecasts.pivot(
        index="datetime",
        columns="model_name",
        values="predicted_cnt",
    )
    actual = forecasts.groupby("datetime")["actual_cnt"].first()
    paired = prediction_wide.join(actual.rename("actual_cnt")).reset_index()
    paired = paired.dropna(
        subset=["actual_cnt", *MODEL_NAMES]
    ).copy()
    paired["forecast_date"] = paired["datetime"].dt.normalize()
    paired["hour"] = paired["datetime"].dt.hour
    return paired


def build_daily_table(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for forecast_date, day in paired.groupby("forecast_date", sort=True):
        actual_total = float(day["actual_cnt"].sum())
        for model in MODEL_NAMES:
            predicted = day[model]
            actual = day["actual_cnt"]
            errors = predicted - actual
            signed_error = float(errors.sum())
            absolute_error = float(errors.abs().sum())
            mae = float(errors.abs().mean())
            rmse = float(np.sqrt(np.square(errors).mean()))
            bias = float(errors.mean())
            rows.append({
                "forecast_date": forecast_date,
                "model_name": model,
                "observed_hours": len(day),
                "actual_daily_rentals": actual_total,
                "predicted_daily_rentals": float(predicted.sum()),
                "signed_error": signed_error,
                "absolute_error": absolute_error,
                "daily_percentage_error": (
                    100 * signed_error / actual_total
                    if actual_total != 0
                    else np.nan
                ),
                "absolute_percentage_error": (
                    100 * absolute_error / actual_total
                    if actual_total != 0
                    else np.nan
                ),
                "MAE": mae,
                "RMSE": rmse,
                "bias": bias,
                "prediction_direction": (
                    "Overpredicted" if signed_error > 0
                    else "Underpredicted" if signed_error < 0
                    else "Exact"
                ),
            })
    return pd.DataFrame(rows).sort_values(
        ["forecast_date", "model_name"]
    ).reset_index(drop=True)


def build_hourly_table(paired: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for hour, hour_rows in paired.groupby("hour", sort=True):
        period = (
            "Morning peak (07:00-09:00)" if hour in MORNING_PEAK_HOURS
            else "Evening peak (16:00-19:00)" if hour in EVENING_PEAK_HOURS
            else "Other hours"
        )
        for model in MODEL_NAMES:
            errors = hour_rows[model] - hour_rows["actual_cnt"]
            positive_days = int((errors > 0).sum())
            negative_days = int((errors < 0).sum())
            exact_days = int((errors == 0).sum())
            max_same_direction = max(positive_days, negative_days)
            consistent_direction = (
                "Overpredicted"
                if positive_days >= 0.8 * len(errors)
                else "Underpredicted"
                if negative_days >= 0.8 * len(errors)
                else "Mixed"
            )
            rows.append({
                "hour": hour,
                "peak_period": period,
                "model_name": model,
                "observed_dates": len(errors),
                "MAE": float(errors.abs().mean()),
                "RMSE": float(np.sqrt(np.square(errors).mean())),
                "bias": float(errors.mean()),
                "overprediction_dates": positive_days,
                "underprediction_dates": negative_days,
                "exact_dates": exact_days,
                "consistency_pct": 100 * max_same_direction / len(errors),
                "consistent_direction": consistent_direction,
                "mean_actual": float(hour_rows["actual_cnt"].mean()),
                "mean_predicted": float(hour_rows[model].mean()),
            })
    return pd.DataFrame(rows).sort_values(
        ["hour", "model_name"]
    ).reset_index(drop=True)


def build_peak_table(paired: pd.DataFrame) -> pd.DataFrame:
    peak = np.select(
        [
            paired["hour"].isin(MORNING_PEAK_HOURS),
            paired["hour"].isin(EVENING_PEAK_HOURS),
        ],
        ["Morning peak (07:00-09:00)", "Evening peak (16:00-19:00)"],
        default="Other hours",
    )
    peak_rows = paired.assign(peak_period=peak)
    rows = []
    for period, period_data in peak_rows.groupby("peak_period", sort=True):
        for model in MODEL_NAMES:
            errors = period_data[model] - period_data["actual_cnt"]
            rows.append({
                "peak_period": period,
                "model_name": model,
                "observed_hours": len(errors),
                "MAE": float(errors.abs().mean()),
                "RMSE": float(np.sqrt(np.square(errors).mean())),
                "bias": float(errors.mean()),
                "prediction_direction": (
                    "Overpredicted" if errors.mean() > 0
                    else "Underpredicted" if errors.mean() < 0
                    else "Exact"
                ),
            })
    return pd.DataFrame(rows).sort_values(
        ["peak_period", "model_name"]
    ).reset_index(drop=True)


def build_period_comparison(
    paired: pd.DataFrame,
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    runtime_lookup = comparison.set_index("model_name")["runtime_seconds"]
    rows = []
    for model in MODEL_NAMES:
        errors = paired[model] - paired["actual_cnt"]
        rows.append({
            "model_name": model,
            "observed_hours": len(errors),
            "predicted_hours": len(paired),
            "prediction_coverage_pct": (
                100 * len(paired.dropna(subset=[model])) / len(paired)
            ),
            "MAE": float(errors.abs().mean()),
            "RMSE": float(np.sqrt(np.square(errors).mean())),
            "bias": float(errors.mean()),
            "runtime_seconds": float(runtime_lookup.loc[model]),
        })
    return pd.DataFrame(rows).sort_values(["MAE", "RMSE"]).reset_index(drop=True)


def build_calendar_summary(data: pd.DataFrame) -> pd.DataFrame:
    period = data[
        data["dteday"].between(START.normalize(), END.normalize(), inclusive="both")
    ].copy()
    columns = [
        "dteday",
        "cnt",
        "weekday",
        "holiday",
        "workingday",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
    ]
    return period.groupby("dteday", sort=True).agg(
        observed_hours=("cnt", "size"),
        actual_daily_rentals=("cnt", "sum"),
        weekday=("weekday", "first"),
        holiday=("holiday", "first"),
        workingday=("workingday", "first"),
        mean_weathersit=("weathersit", "mean"),
        mean_temp=("temp", "mean"),
        mean_atemp=("atemp", "mean"),
        mean_hum=("hum", "mean"),
        mean_windspeed=("windspeed", "mean"),
    ).reset_index()


def markdown_number(value: float, decimals: int = 2) -> str:
    return f"{value:,.{decimals}f}"


def create_report(
    paired: pd.DataFrame,
    daily: pd.DataFrame,
    hourly: pd.DataFrame,
    peak: pd.DataFrame,
    comparison: pd.DataFrame,
    calendar_summary: pd.DataFrame,
) -> str:
    ranked_daily = []
    for model in MODEL_NAMES:
        model_daily = daily[daily["model_name"] == model].sort_values(
            ["absolute_error", "forecast_date"],
            ascending=[False, True],
        )
        ranked_daily.append(model_daily.iloc[0].copy())

    lines = [
        "# December 20–30, 2012 Forecast Error Analysis",
        "",
        "This report uses only saved forecasts and observed data for the "
        "requested December 20–30, 2012 window. Metrics use common timestamps "
        "with both a prediction and an actual observation.",
        "",
        "## Period Comparison",
        "",
        "| Model | Observed hours | Coverage | MAE | RMSE | Bias | Runtime |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {row.model_name} | {row.observed_hours} | "
            f"{row.prediction_coverage_pct:.1f}% | {row.MAE:.2f} | "
            f"{row.RMSE:.2f} | {row.bias:.2f} | "
            f"{row.runtime_seconds:.2f} s |"
        )

    lines.extend([
        "",
        f"Common observed timestamps: **{len(paired)}**.",
        "",
        "## Largest Daily Errors",
        "",
        "| Model | Largest-error date | Actual | Predicted | Absolute error | "
        "Percentage error | MAE | RMSE | Direction |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in ranked_daily:
        lines.append(
            f"| {row['model_name']} | {row['forecast_date']:%Y-%m-%d} | "
            f"{row['actual_daily_rentals']:,.0f} | "
            f"{row['predicted_daily_rentals']:,.0f} | "
            f"{row['absolute_error']:,.0f} | "
            f"{row['absolute_percentage_error']:.1f}% | "
            f"{row['MAE']:.2f} | {row['RMSE']:.2f} | "
            f"{row['prediction_direction']} |"
        )

    lines.extend([
        "",
        "### Daily Error Detail",
        "",
        "| Date | Actual | Model | Predicted | Absolute error | "
        "Percentage error | MAE | RMSE | Bias | Direction |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in daily.itertuples(index=False):
        lines.append(
            f"| {row.forecast_date:%Y-%m-%d} | "
            f"{row.actual_daily_rentals:,.0f} | {row.model_name} | "
            f"{row.predicted_daily_rentals:,.0f} | "
            f"{row.absolute_error:,.0f} | "
            f"{row.absolute_percentage_error:.1f}% | "
            f"{row.MAE:.2f} | {row.RMSE:.2f} | "
            f"{row.bias:.2f} | {row.prediction_direction} |"
        )

    lines.extend([
        "",
        "## Hourly and Peak-Hour Findings",
        "",
    ])
    for model in MODEL_NAMES:
        model_hourly = hourly[hourly["model_name"] == model].sort_values(
            ["MAE", "hour"],
            ascending=[False, True],
        )
        top_hours = model_hourly.head(5)
        lines.append(f"### {model}")
        lines.append("")
        lines.append(
            "| Largest-MAE hour | MAE | RMSE | Bias | Consistent direction "
            "(>=80% of dates) |"
        )
        lines.append("|---:|---:|---:|---:|---|")
        for row in top_hours.itertuples(index=False):
            lines.append(
                f"| {row.hour:02d}:00 | {row.MAE:.2f} | {row.RMSE:.2f} | "
                f"{row.bias:.2f} | {row.consistent_direction} "
                f"({row.consistency_pct:.1f}% same-sign) |"
            )
        lines.append("")

    lines.extend([
        "### Peak Period Summary",
        "",
        "| Period | Model | Observed hours | MAE | RMSE | Bias |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in peak.itertuples(index=False):
        lines.append(
            f"| {row.peak_period} | {row.model_name} | "
            f"{row.observed_hours} | {row.MAE:.2f} | "
            f"{row.RMSE:.2f} | {row.bias:.2f} |"
        )

    lines.extend([
        "",
        "## Calendar and Demand Evidence",
        "",
        "| Date | Observed hours | Actual | Day type | Holiday | Weather "
        "(mean) | Mean temperature |",
        "|---|---:|---:|---|---:|---:|---:|",
    ])
    weekday_names = ["Sunday", "Monday", "Tuesday", "Wednesday",
                     "Thursday", "Friday", "Saturday"]
    for row in calendar_summary.itertuples(index=False):
        day_type = (
            "Holiday" if row.holiday == 1
            else "Weekend" if row.weekday in (0, 6)
            else "Weekday"
        )
        lines.append(
            f"| {row.dteday:%Y-%m-%d} | {row.observed_hours} | "
            f"{row.actual_daily_rentals:,.0f} | "
            f"{weekday_names[row.weekday]} ({day_type}) | "
            f"{int(row.holiday)} | {row.mean_weathersit:.2f} | "
            f"{row.mean_temp:.3f} |"
        )

    lines.extend([
        "",
        "Evidence notes:",
        "",
        "- December 24 has 23 observed hours; hour 04:00 is missing. "
        "December 25 has 23 observed hours; hour 03:00 is missing. "
        "Hourly scores exclude those missing observations.",
        "- December 22–26 contains unusually low actual demand, including "
        "441 rentals on December 26.",
        "- Christmas Day is the only holiday in this window.",
        "- The data contains no missing target-day weather fields, but it also "
        "does not provide archived weather forecasts available at forecast "
        "origin. These observations are descriptive and are not proof that "
        "weather caused the forecast misses.",
        "",
        "## Evidence-Supported Interpretation",
        "",
        "The main supported findings are a sharp drop in actual demand from "
        "December 20–26 and persistent positive model bias: the models generally "
        "predict more than the observed rentals. The baseline uses the previous "
        "week's same-hour demand, so it carries the late-November/early-December "
        "level into this period. Calendar fields identify the holiday and "
        "weekend dates but do not establish causality.",
        "",
        "## Improvements Worth Earlier-Period Testing",
        "",
        "1. Remove `lag_168` from the Random Forest while retaining `lag_24`. "
        "Earlier validation improved MAE and RMSE in both Oct 9–Nov 5 and "
        "Nov 6–Dec 3.",
        "2. Test recent-demand aggregates or an explicit short-run trend feature "
        "against earlier rolling windows. Existing historical-mean and "
        "hour-weekday feature tests did not improve the Nov 6–Dec 3 window.",
        "3. Do not add holiday context yet. Its saved 12-day validation worsened "
        "MAE and RMSE, and it worsened the Christmas subwindow.",
        "4. Do not tune against December 20–30. It is a final test window.",
        "",
        "## Validation Evidence Already Saved",
        "",
    ])

    if HOLIDAY_RESULTS_PATH.exists():
        holiday = pd.read_csv(HOLIDAY_RESULTS_PATH)
        lines.append(
            "| Holiday validation row | MAE | RMSE | Bias |"
        )
        lines.append("|---|---:|---:|---:|")
        for row in holiday.itertuples(index=False):
            lines.append(
                f"| {row.validation_scope} — {row.model_name} | "
                f"{row.MAE:.2f} | {row.RMSE:.2f} | {row.bias:.2f} |"
            )

    if FINAL_FEATURE_RESULTS_PATH.exists():
        features = pd.read_csv(FINAL_FEATURE_RESULTS_PATH)
        lines.extend([
            "",
            "| Earlier validation configuration | MAE | RMSE | Morning peak MAE | "
            "Evening peak MAE |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in features.itertuples(index=False):
            lines.append(
                f"| {row.configuration} | {row.MAE:.2f} | {row.RMSE:.2f} | "
                f"{row.morning_peak_MAE:.2f} | "
                f"{row.evening_peak_MAE:.2f} |"
            )

    if FEATURE_RESULTS_PATH.exists():
        experiments = pd.read_csv(FEATURE_RESULTS_PATH)
        lines.extend([
            "",
            "### Nov 6–Dec 3 Feature Experiments",
            "",
            "| Configuration | MAE | RMSE | Morning peak MAE | Evening peak MAE |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in experiments.itertuples(index=False):
            lines.append(
                f"| {row.configuration} | {row.MAE:.2f} | {row.RMSE:.2f} | "
                f"{row.morning_peak_MAE:.2f} | "
                f"{row.evening_peak_MAE:.2f} |"
            )

    lines.extend([
        "",
        "No production model or forecast file was changed.",
        "",
    ])
    return "\n".join(lines)


def run_analysis() -> None:
    forecasts, data, comparison = load_analysis_data()
    paired = build_common_hourly(forecasts)
    daily = build_daily_table(paired)
    hourly = build_hourly_table(paired)
    peak = build_peak_table(paired)
    period_comparison = build_period_comparison(paired, comparison)
    calendar_summary = build_calendar_summary(data)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(
        RESULTS_DIR / "december20_30_daily_errors.csv",
        index=False,
        float_format="%.4f",
    )
    hourly.to_csv(
        RESULTS_DIR / "december20_30_hourly_errors.csv",
        index=False,
        float_format="%.4f",
    )
    peak.to_csv(
        RESULTS_DIR / "december20_30_peak_errors.csv",
        index=False,
        float_format="%.4f",
    )
    period_comparison.to_csv(
        RESULTS_DIR / "december20_30_model_comparison.csv",
        index=False,
        float_format="%.4f",
    )
    calendar_summary.to_csv(
        RESULTS_DIR / "december20_30_calendar_evidence.csv",
        index=False,
        float_format="%.4f",
    )

    report = create_report(
        paired,
        daily,
        hourly,
        peak,
        period_comparison,
        calendar_summary,
    )
    (RESULTS_DIR / "december20_30_analysis_report.md").write_text(
        report,
        encoding="utf-8",
    )

    print(period_comparison.to_string(index=False))
    print(
        f"\nSaved December 20–30 analysis under: "
        f"{RESULTS_DIR / 'december20_30_analysis_report.md'}"
    )


if __name__ == "__main__":
    run_analysis()
