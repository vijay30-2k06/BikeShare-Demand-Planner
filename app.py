from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_data import (
    MODEL_NAMES,
    available_forecast_dates,
    build_daily_forecast,
    calculate_daily_metrics,
    get_training_feature_reference,
    load_dashboard_assets,
    train_dashboard_selected_random_forest,
)
from src.explain import (
    BASELINE,
    RANDOM_FOREST,
    RANDOM_FOREST_CANDIDATE,
    SARIMAX,
)
from src.modeling import (
    HISTORICAL_RF_DISPLAY_NAME,
    SELECTED_RF_DISPLAY_NAME,
)

MODEL_CHART_STYLES = {
    RANDOM_FOREST_CANDIDATE: {
        "label": "Random Forest candidate (lag_24 only)",
        "color": "#2563eb",
    },
    BASELINE: {
        "label": "Same-hour-last-week baseline",
        "color": "#16a34a",
    },
    SARIMAX: {
        "label": "SARIMAX",
        "color": "#7c3aed",
    },
}


st.set_page_config(
    page_title="Bike-Share Demand Planner",
    page_icon="🚲",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def get_dashboard_assets_with_candidate():
    return load_dashboard_assets()


@st.cache_resource(show_spinner="Preparing the validated Random Forest model...")
def get_selected_random_forest_bundle():
    return train_dashboard_selected_random_forest(
        get_dashboard_assets_with_candidate()
    )


@st.cache_data(show_spinner=False)
def get_historical_training_features():
    return get_training_feature_reference(
        get_dashboard_assets_with_candidate()
    )


def format_metric(value: float | None) -> str:
    return "Not available" if value is None else f"{value:,.1f}"


def render_forecast_chart(
    rows: pd.DataFrame,
    forecast_date: pd.Timestamp,
    model_name: str,
) -> None:
    chart_style = MODEL_CHART_STYLES[model_name]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=rows["datetime"],
            y=rows["predicted_cnt"],
            mode="lines+markers",
            name=f"{chart_style['label']} forecast",
            line={"color": chart_style["color"], "width": 3},
            connectgaps=False,
            hovertemplate=(
                f"%{{x|%I:%M %p}}<br>{chart_style['label']}: "
                "%{y:.0f}<extra></extra>"
            ),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=rows["datetime"],
            y=rows["actual_cnt"],
            mode="lines+markers",
            name="Actual demand",
            line={"color": "#f97316", "width": 2, "dash": "dash"},
            marker={"size": 7},
            connectgaps=False,
            hovertemplate="%{x|%I:%M %p}<br>Actual: %{y:.0f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=(
            f"{chart_style['label']} forecast — "
            f"{forecast_date:%A, %B %d, %Y}"
        ),
        xaxis_title="Hour",
        yaxis_title="Bike rentals",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 10, "r": 10, "t": 70, "b": 10},
    )
    figure.update_xaxes(tickformat="%I %p", dtick=3_600_000)
    st.plotly_chart(figure, width="stretch")


def render_recommendations(explanation: dict) -> None:
    peaks = explanation["peak_hours"]
    if not peaks:
        st.info("No peak-hour recommendation is available for this forecast.")
        return

    peak_labels = ", ".join(
        f"{peak['hour']} ({peak['predicted_cnt']:,})"
        for peak in peaks
    )
    st.markdown(
        f"- Prepare system-wide staffing and rebalancing capacity ahead of "
        f"the forecast peaks: **{peak_labels}**."
    )
    st.markdown(
        "- Use station inventory and operations data to choose where to act; "
        "this dataset contains no station-level demand or inventory."
    )
    difference = explanation["difference_from_typical"]
    if difference is not None and difference > 0:
        st.markdown(
            "- The daily forecast is above its comparable-day reference; "
            "monitor system-wide availability more closely than on a typical day."
        )
    elif difference is not None and difference < 0:
        st.markdown(
            "- The daily forecast is below its comparable-day reference; "
            "avoid over-redistributing based on this system-wide forecast alone."
        )


def main() -> None:
    st.title("Bike-Share Demand Planner")
    st.caption(
        "Leakage-aware hourly forecasts with model-specific explanations."
    )

    assets = get_dashboard_assets_with_candidate()
    forecast_dates = available_forecast_dates(assets)
    if not forecast_dates:
        st.error("No saved rolling forecast dates are available.")
        st.stop()

    first_date = forecast_dates[0]
    last_date = forecast_dates[-1]
    with st.sidebar:
        st.header("Forecast settings")
        selected_date = st.date_input(
            "Forecast date",
            value=first_date.date(),
            min_value=first_date.date(),
            max_value=last_date.date(),
            help="Choose a date with saved rolling forecasts.",
        )
        selected_model = st.selectbox("Forecast model", MODEL_NAMES)
        st.caption(
            f"The Random Forest option uses {SELECTED_RF_DISPLAY_NAME}. "
            "The weekly baseline still uses lag_168 by definition; SARIMAX "
            "is unchanged."
        )
        st.caption(
            f"Available forecast dates: {first_date:%b %d, %Y}–"
            f"{last_date:%b %d, %Y}"
        )

    forecast_date = pd.Timestamp(selected_date)
    if forecast_date.normalize() not in forecast_dates:
        st.error("This date has no saved rolling forecasts.")
        st.stop()

    random_forest = None
    training_features = get_historical_training_features()
    if selected_model == RANDOM_FOREST_CANDIDATE:
        random_forest, model_training_features = get_selected_random_forest_bundle()
        training_features = model_training_features

    try:
        chart_rows, explanation = build_daily_forecast(
            assets,
            forecast_date,
            selected_model,
            random_forest=random_forest,
            training_features=training_features,
        )
    except (ValueError, KeyError) as error:
        st.error(f"Could not prepare this forecast: {error}")
        st.stop()

    mae, rmse = calculate_daily_metrics(chart_rows)
    daily_total = explanation["predicted_daily_total"]
    available_predictions = int(chart_rows["predicted_cnt"].notna().sum())
    total_display = (
        f"{daily_total:,.0f}"
        if daily_total is not None
        else f"Partial ({available_predictions}/24 hours)"
    )

    display_model_name = selected_model
    st.subheader(f"{display_model_name} · {forecast_date:%A, %B %d, %Y}")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Predicted daily rentals", total_display)
    metric_columns[1].metric("Selected-day MAE", format_metric(mae))
    metric_columns[2].metric("Selected-day RMSE", format_metric(rmse))

    chart_style = MODEL_CHART_STYLES[selected_model]
    render_forecast_chart(chart_rows, forecast_date, selected_model)
    st.caption(
        f"The {chart_style['label']} forecast is generated without target-day "
        "actuals. Actual demand is fixed for the selected date and shown only "
        "for comparison and error metrics."
    )

    explanation_column, recommendation_column = st.columns([3, 2])
    with explanation_column:
        st.subheader("Daily explanation")
        st.info(explanation["day_summary"])
    with recommendation_column:
        st.subheader("Operational suggestions")
        render_recommendations(explanation)

    st.subheader("Top three predicted peak hours")
    if explanation["peak_hours"]:
        st.dataframe(
            pd.DataFrame([
                {
                    "Hour": peak["hour"],
                    "Predicted rentals": peak["predicted_cnt"],
                    "Explanation": peak["explanation"],
                }
                for peak in explanation["peak_hours"]
            ]),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No predicted peak hours are available.")

    st.subheader("Uncertainty and caveats")
    for warning in explanation["reliability_warnings"]:
        st.warning(warning)

    st.subheader("Final test-period model comparison")
    comparison = assets.model_comparison.rename(
        columns={
            "model_name": "Model",
            "evaluated_hours": "Evaluated hours",
            "MAE": "MAE",
            "RMSE": "RMSE",
            "runtime_seconds": "Runtime (seconds)",
            "selection": "Selection",
        }
    )
    historical_rf_rows = comparison["Model"] == RANDOM_FOREST
    comparison.loc[historical_rf_rows, "Model"] = HISTORICAL_RF_DISPLAY_NAME
    comparison.loc[
        historical_rf_rows,
        "Selection",
    ] = "Original model used for December forecasts"
    historical_rows = comparison.loc[historical_rf_rows]
    comparison = comparison.loc[~historical_rf_rows]
    candidate_metrics = assets.selected_rf_comparison.iloc[0]
    candidate_row = pd.DataFrame([{
        "Model": SELECTED_RF_DISPLAY_NAME,
        "Evaluated hours": int(candidate_metrics["evaluated_hours"]),
        "MAE": candidate_metrics["MAE"],
        "RMSE": candidate_metrics["RMSE"],
        "Runtime (seconds)": candidate_metrics["runtime_seconds"],
        "Selection": "New separate candidate December evaluation",
    }])
    comparison = pd.concat(
        [historical_rows, candidate_row, comparison],
        ignore_index=True,
    )
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.caption(
        "The original December forecasts and metrics remain unchanged. The "
        f"{SELECTED_RF_DISPLAY_NAME} row is a separate new Dec 4–31 evaluation; "
        "it uses lag_24 but not lag_168. Later forecast days may use demand "
        "from earlier completed days as history, never target-day actuals. "
        "The same-hour-last-week baseline still uses lag_168 by definition."
    )


if __name__ == "__main__":
    main()
