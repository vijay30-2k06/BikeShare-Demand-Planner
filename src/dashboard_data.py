from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.explain import (
    BASELINE,
    RANDOM_FOREST,
    RANDOM_FOREST_CANDIDATE,
    SARIMAX,
    explain_forecast_day,
)
from src.forecast import get_forecast_day, predict_baseline_day, predict_day
from src.modeling import (
    HISTORICAL_RF_FEATURES,
    SELECTED_RF_FEATURES,
    build_selected_random_forest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "hour.csv"
FORECASTS_PATH = PROJECT_ROOT / "results" / "rolling_forecasts.csv"
COMPARISON_PATH = PROJECT_ROOT / "results" / "model_comparison.csv"
SELECTED_RF_FORECASTS_PATH = (
    PROJECT_ROOT / "results" / "rolling_forecasts_selected_rf.csv"
)
SELECTED_RF_COMPARISON_PATH = (
    PROJECT_ROOT / "results" / "model_comparison_selected_rf.csv"
)
TUNING_PATH = PROJECT_ROOT / "results" / "model_tuning_results.csv"
MODEL_NAMES = (RANDOM_FOREST_CANDIDATE, BASELINE, SARIMAX)


@dataclass
class DashboardAssets:
    data: pd.DataFrame
    rolling_forecasts: pd.DataFrame
    model_comparison: pd.DataFrame
    selected_rf_comparison: pd.DataFrame
    tuning_results: pd.DataFrame


def load_prepared_hourly_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH, parse_dates=["dteday"])
    data["datetime"] = data["dteday"] + pd.to_timedelta(data["hr"], unit="h")
    data = data.sort_values("datetime").reset_index(drop=True)
    data["hour_sin"] = np.sin(2 * np.pi * data["hr"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hr"] / 24)
    data["month_sin"] = np.sin(2 * np.pi * data["mnth"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["mnth"] / 12)

    rental_lookup = data.set_index("datetime")["cnt"]
    data["lag_24"] = rental_lookup.reindex(
        data["datetime"] - pd.Timedelta(hours=24)
    ).to_numpy()
    data["lag_168"] = rental_lookup.reindex(
        data["datetime"] - pd.Timedelta(hours=168)
    ).to_numpy()
    return data


def load_dashboard_assets() -> DashboardAssets:
    data = load_prepared_hourly_data()
    rolling_forecasts = pd.read_csv(
        FORECASTS_PATH,
        usecols=["datetime", "forecast_date", "model_name", "predicted_cnt"],
        parse_dates=["datetime", "forecast_date"],
    )
    selected_rf_forecasts = pd.read_csv(
        SELECTED_RF_FORECASTS_PATH,
        usecols=["datetime", "forecast_date", "model_name", "predicted_cnt"],
        parse_dates=["datetime", "forecast_date"],
    )
    rolling_forecasts = pd.concat(
        [rolling_forecasts, selected_rf_forecasts],
        ignore_index=True,
    )
    model_comparison = pd.read_csv(COMPARISON_PATH)
    selected_rf_comparison = pd.read_csv(SELECTED_RF_COMPARISON_PATH)
    tuning_results = pd.read_csv(TUNING_PATH)

    expected_models = {*MODEL_NAMES, RANDOM_FOREST}
    available_models = set(rolling_forecasts["model_name"].dropna().unique())
    if available_models != expected_models:
        raise ValueError(
            "Rolling forecast results must contain all three supported models."
        )
    if rolling_forecasts.duplicated(
        ["forecast_date", "model_name", "datetime"]
    ).any():
        raise ValueError("Rolling forecast results contain duplicate timestamps.")

    return DashboardAssets(
        data=data,
        rolling_forecasts=rolling_forecasts,
        model_comparison=model_comparison,
        selected_rf_comparison=selected_rf_comparison,
        tuning_results=tuning_results,
    )


def _training_data_before_forecast_period(assets: DashboardAssets) -> pd.DataFrame:
    forecast_start = assets.rolling_forecasts["forecast_date"].min().normalize()
    return assets.data[assets.data["dteday"] < forecast_start].copy()


def train_dashboard_selected_random_forest(
    assets: DashboardAssets,
):
    training_data = _training_data_before_forecast_period(assets)
    if training_data.empty:
        raise ValueError("No training history exists before the forecast period.")

    candidate_features = list(SELECTED_RF_FEATURES)
    model = build_selected_random_forest()
    model.fit(training_data[candidate_features], training_data["cnt"])
    return model, training_data[candidate_features].copy()


def get_training_feature_reference(assets: DashboardAssets) -> pd.DataFrame:
    training_data = _training_data_before_forecast_period(assets)
    return training_data[list(HISTORICAL_RF_FEATURES)].copy()


def available_forecast_dates(assets: DashboardAssets) -> list[pd.Timestamp]:
    return sorted(
        assets.rolling_forecasts["forecast_date"]
        .dropna()
        .dt.normalize()
        .unique()
    )


def build_daily_forecast(
    assets: DashboardAssets,
    forecast_date: pd.Timestamp,
    model_name: str,
    random_forest=None,
    training_features: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported model name: {model_name}")

    forecast_date = pd.Timestamp(forecast_date).normalize()
    dates = available_forecast_dates(assets)
    if forecast_date not in dates:
        raise ValueError("Select a date with saved rolling forecast results.")

    forecast_rows, history = get_forecast_day(assets.data, forecast_date)
    saved = assets.rolling_forecasts[
        (assets.rolling_forecasts["forecast_date"].dt.normalize() == forecast_date)
        & (assets.rolling_forecasts["model_name"] == model_name)
    ].sort_values("datetime")
    if len(saved) != 24:
        raise ValueError(
            f"Expected 24 saved {model_name} predictions for {forecast_date.date()}."
        )
    if not saved["datetime"].reset_index(drop=True).equals(
        forecast_rows["datetime"].reset_index(drop=True)
    ):
        raise ValueError("Saved predictions do not align with forecast timestamps.")

    saved_predictions = pd.to_numeric(
        saved["predicted_cnt"], errors="coerce"
    ).reset_index(drop=True)

    if model_name == RANDOM_FOREST_CANDIDATE:
        if random_forest is None or training_features is None:
            raise ValueError("Random Forest model and training features are required.")
        predicted_rows = predict_day(
            random_forest,
            forecast_rows.copy(),
            feature_columns=SELECTED_RF_FEATURES,
        )
        calculated_predictions = pd.to_numeric(
            predicted_rows["predicted_cnt"], errors="coerce"
        ).reset_index(drop=True)
        if not np.allclose(
            calculated_predictions.to_numpy(dtype=float),
            saved_predictions.to_numpy(dtype=float),
            equal_nan=True,
        ):
            raise ValueError(
                "The trained Random Forest does not match the saved evaluation forecasts."
            )
    elif model_name == BASELINE:
        predicted_rows = predict_baseline_day(forecast_rows.copy())
        calculated_predictions = pd.to_numeric(
            predicted_rows["predicted_cnt"], errors="coerce"
        ).reset_index(drop=True)
        if not np.allclose(
            calculated_predictions.to_numpy(dtype=float),
            saved_predictions.to_numpy(dtype=float),
            equal_nan=True,
        ):
            raise ValueError(
                "The baseline does not match the saved evaluation forecasts."
            )
    else:
        predicted_rows = forecast_rows.copy()
        predicted_rows["predicted_cnt"] = saved_predictions.to_numpy()

    explanation_kwargs = {"training_features": training_features}
    if model_name == RANDOM_FOREST_CANDIDATE:
        explanation_kwargs["model"] = random_forest
    explanation = explain_forecast_day(
        predicted_rows,
        history,
        model_name,
        **explanation_kwargs,
    )

    actuals = assets.data.loc[
        assets.data["dteday"] == forecast_date,
        ["datetime", "cnt"],
    ].rename(columns={"cnt": "actual_cnt"})
    chart_rows = predicted_rows[
        ["datetime", "predicted_cnt"]
    ].merge(actuals, on="datetime", how="left", validate="one_to_one")
    return chart_rows, explanation


def calculate_daily_metrics(
    forecast_rows: pd.DataFrame,
) -> tuple[float | None, float | None]:
    scored = forecast_rows.dropna(subset=["predicted_cnt", "actual_cnt"])
    if scored.empty:
        return None, None

    errors = (
        pd.to_numeric(scored["predicted_cnt"], errors="coerce")
        - pd.to_numeric(scored["actual_cnt"], errors="coerce")
    ).dropna()
    if errors.empty:
        return None, None

    mae = float(errors.abs().mean())
    rmse = float(np.sqrt(np.square(errors).mean()))
    return mae, rmse
