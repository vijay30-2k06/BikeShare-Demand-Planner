from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_data import (
    available_forecast_dates,
    build_daily_forecast,
    calculate_daily_metrics,
    get_training_feature_reference,
    load_dashboard_assets,
    train_dashboard_selected_random_forest,
)
from src.explain import BASELINE, RANDOM_FOREST_CANDIDATE, SARIMAX


MODEL_LABELS = {
    RANDOM_FOREST_CANDIDATE: "Random Forest Regressor",
    BASELINE: "Seasonal Naive Forecast",
    SARIMAX: "SARIMAX",
}
MODEL_CATEGORIES = {
    RANDOM_FOREST_CANDIDATE: "Feature-based machine learning",
    BASELINE: "Baseline forecasting",
    SARIMAX: "Classical time-series forecasting",
}
MODEL_DESCRIPTIONS = {
    RANDOM_FOREST_CANDIDATE: (
        "Learns relationships between calendar, time, and recent demand "
        "information to estimate each hour."
    ),
    BASELINE: (
        "Repeats demand from the same hour one week earlier; it assumes "
        "weekly demand patterns repeat."
    ),
    SARIMAX: (
        "Uses historical demand patterns, daily seasonality, and known "
        "calendar information."
    ),
}
MODEL_COLORS = {
    RANDOM_FOREST_CANDIDATE: "#2563eb",
    BASELINE: "#16a34a",
    SARIMAX: "#7c3aed",
}
EXPECTED_COMMON_TIMESTAMPS = 668


st.set_page_config(
    page_title="Bike-Share Demand Planner",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .stApp {
        --planner-accent: light-dark(#1d4ed8, #93c5fd);
        --planner-accent-strong: light-dark(#1e40af, #bfdbfe);
        --planner-muted: light-dark(#475569, #cbd5e1);
        --planner-border: light-dark(#cbd5e1, #334155);
        --planner-metric-surface: light-dark(#eff6ff, #17233a);
    }
    button[data-testid="stMainMenuItem-recordScreencast"] {
        display: none !important;
    }
    h1, h2, h3 {
        letter-spacing: -0.02em;
    }
    .stApp h1 {
        color: var(--planner-accent-strong) !important;
        font-weight: 750;
    }
    .stApp h2, .stApp h3, .stApp h4 {
        color: var(--planner-accent) !important;
    }
    section[data-testid="stSidebar"] {
        border-right: 1px solid var(--planner-border);
    }
    div[data-testid="stMetric"] {
        background-color: var(--planner-metric-surface);
        border: 1px solid var(--planner-border);
        border-radius: 0.75rem;
        padding: 0.85rem 1rem;
        color: inherit;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
        color: var(--planner-muted) !important;
        font-weight: 600;
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
        display: block;
        width: 100%;
    }
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
        font-size: 0.9rem !important;
        line-height: 1.2;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] p {
        color: var(--planner-accent-strong) !important;
        font-size: clamp(1rem, 1.6vw, 1.4rem) !important;
        line-height: 1.25;
        white-space: normal !important;
        overflow-wrap: anywhere;
    }
    div[data-testid="stCaptionContainer"] p {
        color: var(--planner-muted) !important;
    }
    div[data-testid="stDataFrame"],
    div[data-testid="stPlotlyChart"] {
        border: 1px solid var(--planner-border);
        border-radius: 0.75rem;
        overflow: hidden;
    }
    div[data-testid="stAlert"] {
        border-radius: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_dashboard_assets():
    return load_dashboard_assets()


@st.cache_resource(show_spinner="Preparing the validated Random Forest model...")
def get_selected_random_forest_bundle():
    return train_dashboard_selected_random_forest(get_dashboard_assets())


@st.cache_data(show_spinner=False)
def get_historical_training_features():
    return get_training_feature_reference(get_dashboard_assets())


def format_metric(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "Not available"
    return f"{value:,.2f}"


def format_demand_total(total: float | None, available_hours: int) -> str:
    if total is None or pd.isna(total):
        return "Not available"
    formatted = f"{int(round(float(total))):,}"
    return formatted if available_hours == 24 else f"{formatted} (partial)"


def _saved_metric_rows(assets) -> dict[str, pd.Series]:
    comparison = assets.model_comparison.set_index("model_name")
    candidate = assets.selected_rf_comparison
    candidate = candidate.loc[
        candidate["model_name"] == RANDOM_FOREST_CANDIDATE
    ]
    if len(candidate) != 1:
        raise ValueError(
            "The saved Random Forest candidate evaluation must have one row."
        )

    required_reference_models = {BASELINE, SARIMAX}
    if not required_reference_models.issubset(comparison.index):
        raise ValueError(
            "Saved comparison results must include the baseline and SARIMAX."
        )
    return {
        RANDOM_FOREST_CANDIDATE: candidate.iloc[0],
        BASELINE: comparison.loc[BASELINE],
        SARIMAX: comparison.loc[SARIMAX],
    }


def build_model_comparison(assets) -> pd.DataFrame:
    forecast_dates = available_forecast_dates(assets)
    if not forecast_dates:
        raise ValueError("No saved forecast dates are available for comparison.")
    forecast_date_set = {
        pd.Timestamp(forecast_date).normalize()
        for forecast_date in forecast_dates
    }
    expected_forecast_hours = 24 * len(forecast_dates)
    actuals = assets.data.loc[
        assets.data["dteday"].dt.normalize().isin(forecast_date_set),
        ["datetime", "cnt"],
    ].rename(columns={"cnt": "actual_cnt"})
    scoring = actuals.copy()

    forecast_counts = {}
    for model_name, label in MODEL_LABELS.items():
        model_forecasts = assets.rolling_forecasts.loc[
            (assets.rolling_forecasts["model_name"] == model_name)
            & assets.rolling_forecasts["forecast_date"]
            .dt.normalize()
            .isin(forecast_date_set),
            ["datetime", "predicted_cnt"],
        ].copy()
        if (
            len(model_forecasts) != expected_forecast_hours
            or model_forecasts["datetime"].duplicated().any()
        ):
            raise ValueError(
                f"{label} must have one saved row per expected forecast hour."
            )
        forecast_counts[model_name] = int(
            model_forecasts["predicted_cnt"].notna().sum()
        )
        scoring = scoring.merge(
            model_forecasts.rename(
                columns={"predicted_cnt": f"prediction_{model_name}"}
            ),
            on="datetime",
            how="inner",
            validate="one_to_one",
        )

    prediction_columns = [
        f"prediction_{model_name}" for model_name in MODEL_LABELS
    ]
    common = scoring.dropna(
        subset=["actual_cnt", *prediction_columns]
    ).reset_index(drop=True)
    if len(common) != EXPECTED_COMMON_TIMESTAMPS:
        raise ValueError(
            "The three models must share exactly "
            f"{EXPECTED_COMMON_TIMESTAMPS} observed evaluation timestamps; "
            f"found {len(common)}."
        )

    saved_metrics = _saved_metric_rows(assets)
    rows = []
    for model_name, label in MODEL_LABELS.items():
        saved = saved_metrics[model_name]
        saved_sample_count = int(saved["evaluated_hours"])
        if saved_sample_count != len(common):
            raise ValueError(
                f"Saved {label} metrics do not use the common evaluation sample."
            )

        errors = common[f"prediction_{model_name}"] - common["actual_cnt"]
        calculated_mae = float(errors.abs().mean())
        calculated_rmse = float(np.sqrt(np.square(errors).mean()))
        if not (
            np.isclose(calculated_mae, float(saved["MAE"]), atol=0.02)
            and np.isclose(calculated_rmse, float(saved["RMSE"]), atol=0.02)
        ):
            raise ValueError(
                f"Saved {label} metrics do not match its common-timestamp forecasts."
            )

        coverage_count = forecast_counts[model_name]
        rows.append({
            "Model Name": label,
            "Forecasting Category": MODEL_CATEGORIES[model_name],
            "MAE": float(saved["MAE"]),
            "RMSE": float(saved["RMSE"]),
            "Runtime (seconds)": float(saved["runtime_seconds"]),
            "Forecast Coverage": (
                f"{100 * coverage_count / expected_forecast_hours:.1f}% "
                f"({coverage_count}/{expected_forecast_hours})"
            ),
            "Evaluation Samples": len(common),
        })

    return pd.DataFrame(rows)


def render_forecast_chart(
    rows: pd.DataFrame,
    forecast_date: pd.Timestamp,
    model_name: str,
) -> None:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=rows["datetime"],
            y=rows["predicted_cnt"],
            mode="lines+markers",
            name="Predicted rentals",
            line={"color": MODEL_COLORS[model_name], "width": 3},
            connectgaps=False,
            hovertemplate=(
                "%{x|%I:%M %p}<br>Predicted rentals: "
                "%{y:.0f}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=rows["datetime"],
            y=rows["actual_cnt"],
            mode="lines+markers",
            name="Actual rentals",
            line={"color": "#f97316", "width": 2, "dash": "dash"},
            marker={"size": 7},
            connectgaps=False,
            hovertemplate=(
                "%{x|%I:%M %p}<br>Actual rentals: "
                "%{y:.0f}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=(
            f"{MODEL_LABELS[model_name]} — "
            f"{forecast_date:%A, %B %d, %Y}"
        ),
        xaxis_title="Hour of day",
        yaxis_title="Rental count",
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
        },
        margin={"l": 10, "r": 10, "t": 70, "b": 10},
    )
    figure.update_xaxes(tickformat="%I %p", dtick=3_600_000)
    st.plotly_chart(figure, width="stretch", theme="streamlit")


def build_hourly_display(rows: pd.DataFrame) -> pd.DataFrame:
    display_rows = []
    for _, row in rows.sort_values("datetime").iterrows():
        prediction = pd.to_numeric(
            pd.Series([row["predicted_cnt"]]), errors="coerce"
        ).iloc[0]
        actual = pd.to_numeric(
            pd.Series([row["actual_cnt"]]), errors="coerce"
        ).iloc[0]
        has_prediction = pd.notna(prediction)
        has_actual = pd.notna(actual)
        if has_prediction and has_actual:
            difference = f"{int(round(float(prediction) - float(actual))):+,}"
            status = "Scored"
        else:
            difference = "Not available"
            if has_prediction:
                status = "Actual unavailable"
            elif has_actual:
                status = "Prediction unavailable"
            else:
                status = "Actual and prediction unavailable"

        display_rows.append({
            "Hour": pd.Timestamp(row["datetime"]).strftime("%I %p").lstrip("0"),
            "Predicted Rentals": (
                f"{int(round(float(prediction))):,}"
                if has_prediction
                else "Not available"
            ),
            "Actual Rentals": (
                f"{int(round(float(actual))):,}"
                if has_actual
                else "Not available"
            ),
            "Difference": difference,
            "Status": status,
        })
    return pd.DataFrame(display_rows)


def render_comparison_chart(
    comparison: pd.DataFrame,
    metric: str,
    title: str,
) -> None:
    figure = go.Figure(
        go.Bar(
            x=comparison[metric],
            y=comparison["Model Name"],
            orientation="h",
            marker_color=[
                MODEL_COLORS[model_name]
                for model_name in (
                    RANDOM_FOREST_CANDIDATE,
                    BASELINE,
                    SARIMAX,
                )
            ],
            text=comparison[metric].map(lambda value: f"{value:.2f}"),
            textposition="outside",
            cliponaxis=False,
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title="Rentals",
        yaxis_title="",
        margin={"l": 10, "r": 35, "t": 55, "b": 10},
        height=300,
    )
    figure.update_yaxes(autorange="reversed")
    st.plotly_chart(figure, width="stretch", theme="streamlit")


def render_operational_recommendations(explanation: dict) -> None:
    peaks = explanation["peak_hours"]
    if not peaks:
        st.info("No hourly predictions are available for recommendations.")
        return

    peak_labels = ", ".join(
        f"{peak['hour']} ({peak['predicted_cnt']:,})"
        for peak in peaks
    )
    st.markdown(
        "- Prepare system-wide bicycle and staffing capacity before the "
        f"forecast peaks: **{peak_labels}**."
    )
    st.markdown(
        "- Monitor observed demand as the day progresses and adjust "
        "redistribution plans if actual demand differs from the forecast."
    )
    st.markdown(
        "- Use station inventory and operations data to choose where to act; "
        "this dataset contains no station-level demand or inventory."
    )


def render_model_specific_guidance(model_name: str) -> None:
    if model_name == BASELINE:
        st.write(
            "Each hourly value repeats the corresponding hour from the "
            "previous week. This is a simple reference forecast and assumes "
            "weekly patterns repeat; holidays or unusual events can break "
            "that assumption."
        )
    elif model_name == RANDOM_FOREST_CANDIDATE:
        st.write(
            "The Random Forest uses calendar, time-of-day, and recent-demand "
            "information. Peak-hour explanations use the existing "
            "one-input-at-a-time model perturbation method. These quantify "
            "model sensitivity, not real-world causes."
        )
    else:
        st.write(
            "SARIMAX uses its historical time-series state, a 24-hour "
            "seasonal pattern, and known calendar information. It does not "
            "provide simple additive feature contributions, so none are "
            "invented here."
        )


def render_selected_day_summary(
    rows: pd.DataFrame,
    mae: float | None,
    rmse: float | None,
) -> None:
    predictions = pd.to_numeric(rows["predicted_cnt"], errors="coerce")
    actuals = pd.to_numeric(rows["actual_cnt"], errors="coerce")
    prediction_count = int(predictions.notna().sum())
    actual_count = int(actuals.notna().sum())
    predicted_total = (
        float(predictions.sum()) if prediction_count else None
    )
    actual_total = float(actuals.sum()) if actual_count else None
    primary_top = st.columns(2)
    primary_top[0].metric(
        "Predicted Daily Rentals",
        format_demand_total(predicted_total, prediction_count),
    )
    primary_top[1].metric(
        "Actual Daily Rentals",
        format_demand_total(actual_total, actual_count),
    )
    primary_bottom = st.columns(2)
    primary_bottom[0].metric("Selected-Day MAE", format_metric(mae))
    primary_bottom[1].metric("Selected-Day RMSE", format_metric(rmse))
    st.caption(
        "Partial daily totals include only available observations; missing "
        "actuals and predictions are never treated as zero."
    )


def render_comparable_day_reference(explanation: dict) -> None:
    reference = explanation["typical_day_total"]
    if reference is None or pd.isna(reference):
        reference_display = "Not available"
        difference_display = "Not available"
    else:
        reference_display = f"{float(reference):,.0f} rentals"
        difference = explanation["difference_from_typical"]
        if difference is None or pd.isna(difference):
            difference_display = "Not available"
        else:
            percentage = (
                100 * float(difference) / float(reference)
                if float(reference) != 0
                else None
            )
            direction = "higher" if difference > 0 else (
                "lower" if difference < 0 else "the same as"
            )
            percentage_display = (
                f" ({percentage:+.1f}%)" if percentage is not None else ""
            )
            difference_display = (
                f"{direction} by {abs(float(difference)):,.0f} rentals"
                f"{percentage_display}"
            )

    reference_columns = st.columns(2)
    reference_columns[0].metric(
        "Recent Comparable-Day Reference",
        reference_display,
    )
    reference_columns[1].metric(
        "Difference from Reference",
        difference_display,
    )


def main() -> None:
    st.title("Bike-Share Demand Planner")
    st.markdown(
        "Predict hourly bike rental demand, understand future demand peaks "
        "and make better operational decisions."
    )

    assets = get_dashboard_assets()
    forecast_dates = available_forecast_dates(assets)
    if not forecast_dates:
        st.error("No saved rolling forecast dates are available.")
        st.stop()

    first_date = forecast_dates[0]
    last_date = forecast_dates[-1]
    model_options = tuple(MODEL_LABELS.values())
    with st.sidebar:
        st.header("Forecast settings")
        selected_date = st.date_input(
            "Forecast date",
            value=first_date.date(),
            min_value=first_date.date(),
            max_value=last_date.date(),
            help="Choose a date with saved hourly forecast results.",
        )
        selected_model_label = st.selectbox(
            "Forecast model",
            model_options,
            index=0,
        )
        selected_model = next(
            model_name
            for model_name, label in MODEL_LABELS.items()
            if label == selected_model_label
        )
        st.caption(MODEL_DESCRIPTIONS[selected_model])
        st.caption(
            f"Saved evaluation dates: {first_date:%b %d, %Y}–"
            f"{last_date:%b %d, %Y}"
        )

    st.info(
        "Retrospective evaluation: Dec 4–31, 2012."
    )
    forecast_date = pd.Timestamp(selected_date).normalize()
    if forecast_date not in forecast_dates:
        st.error("This date has no saved rolling forecasts.")
        st.stop()

    random_forest = None
    training_features = get_historical_training_features()
    if selected_model == RANDOM_FOREST_CANDIDATE:
        random_forest, training_features = get_selected_random_forest_bundle()

    try:
        daily_rows, explanation = build_daily_forecast(
            assets,
            forecast_date,
            selected_model,
            random_forest=random_forest,
            training_features=training_features,
        )
    except (ValueError, KeyError) as error:
        st.error(f"Could not prepare this forecast: {error}")
        st.stop()

    mae, rmse = calculate_daily_metrics(daily_rows)
    st.subheader(
        f"{selected_model_label} · {forecast_date:%A, %B %d, %Y}"
    )
    render_selected_day_summary(daily_rows, mae, rmse)

    st.subheader("Actual vs Predicted — 24 Hours")
    render_forecast_chart(daily_rows, forecast_date, selected_model)
    st.caption(
        "The selected model's saved forecast is shown against actual demand "
        "where available. Actuals for the target day are used only for "
        "comparison and error metrics, never as forecast-time inputs."
    )

    st.subheader("Full 24-Hour Prediction Table")
    st.dataframe(
        build_hourly_display(daily_rows),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Difference is predicted minus actual. Missing values are shown as "
        "Not available and are not replaced with zero."
    )

    st.subheader("Why This Prediction?")
    st.markdown("#### Daily Demand Explanation")
    summary = explanation["day_summary"]
    for internal_name, display_name in MODEL_LABELS.items():
        summary = summary.replace(internal_name, display_name)
    st.info(summary)
    render_comparable_day_reference(explanation)

    st.markdown("#### Model-Specific Explanation")
    render_model_specific_guidance(selected_model)

    st.markdown("#### Top Three Peak Hours")
    if explanation["peak_hours"]:
        peak_table = pd.DataFrame([
            {
                "Rank": rank,
                "Hour": peak["hour"],
                "Predicted Rentals": peak["predicted_cnt"],
                "Explanation": peak["explanation"],
            }
            for rank, peak in enumerate(explanation["peak_hours"], start=1)
        ])
        st.dataframe(peak_table, hide_index=True, width="stretch")
    else:
        st.info("No predicted peak hours are available.")

    st.markdown("#### Operational Recommendations")
    render_operational_recommendations(explanation)

    if explanation["reliability_warnings"]:
        with st.expander("Forecast caveats for this selected day"):
            for warning in explanation["reliability_warnings"]:
                st.warning(warning)

    comparison = build_model_comparison(assets)
    st.subheader("Compare Forecasting Models")
    st.caption(
        "All three models use the same 668 observed hours from Dec 4–31, 2012."
    )
    st.dataframe(comparison, hide_index=True, width="stretch")

    chart_columns = st.columns(2)
    with chart_columns[0]:
        render_comparison_chart(comparison, "MAE", "MAE Comparison")
    with chart_columns[1]:
        render_comparison_chart(comparison, "RMSE", "RMSE Comparison")
    st.caption(
        "Lower MAE means smaller average errors. Lower RMSE means fewer "
        "large errors. Lower runtime means faster forecasting."
    )

    ranked = comparison.sort_values(
        ["MAE", "RMSE", "Runtime (seconds)"],
        ascending=True,
        kind="stable",
    ).reset_index(drop=True)
    best = ranked.iloc[0]
    st.subheader("Recommended Model")
    st.success(
        f"**{best['Model Name']}** is recommended for this comparison, "
        f"with MAE {best['MAE']:.2f} and RMSE {best['RMSE']:.2f}."
    )
    if len(ranked) > 1:
        comparisons = []
        for _, other in ranked.iloc[1:].iterrows():
            mae_gap = float(other["MAE"] - best["MAE"])
            if mae_gap > 0:
                accuracy = f"MAE is {mae_gap:.2f} lower"
            elif mae_gap < 0:
                accuracy = f"MAE is {abs(mae_gap):.2f} higher"
            else:
                accuracy = "MAE is tied"
            runtime_gap = float(other["Runtime (seconds)"]) - float(
                best["Runtime (seconds)"]
            )
            if runtime_gap > 0:
                runtime = f"it is {runtime_gap:.2f} seconds faster"
            elif runtime_gap < 0:
                runtime = f"it is {abs(runtime_gap):.2f} seconds slower"
            else:
                runtime = "runtime is tied"
            comparisons.append(
                f"Compared with {other['Model Name']}, {accuracy} and {runtime}"
            )
        st.write(
            "The recommendation uses MAE first, then RMSE and runtime as "
            "tie-breakers. " + "; ".join(comparisons) + "."
        )

if __name__ == "__main__":
    main()
