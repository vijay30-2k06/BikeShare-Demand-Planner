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
from src.hist_gradient_dashboard import (
    COMMON_EVALUATION_MODELS,
    HIST_GRADIENT_EVALUATION_PATH,
    HIST_GRADIENT_FORECASTS_PATH,
    validate_hist_gradient_forecasts,
    validate_hist_gradient_evaluation,
)
from src.hist_gradient_explain import explain_hist_gradient_day
from src.hist_gradient_model import (
    FEATURE_COLUMNS as HIST_GRADIENT_FEATURES,
    HIST_GRADIENT_MODEL_NAME,
    SELECTED_HIST_GRADIENT_CONFIG,
    build_hist_gradient_model,
)
from src.hist_gradient_tuning import (
    FINAL_HIST_GRADIENT_COMPARISON_PATH,
    FINAL_HIST_GRADIENT_EVALUATION_PATH,
    FINAL_HIST_GRADIENT_FORECASTS_PATH,
    FINAL_HIST_GRADIENT_MODEL_NAME,
    TUNED_HIST_GRADIENT_ARTIFACT_CONFIG,
    TUNED_HIST_GRADIENT_CONFIG,
    TUNED_HIST_GRADIENT_EVALUATION_PATH,
    TUNED_HIST_GRADIENT_FORECASTS_PATH,
    TUNED_HIST_GRADIENT_MODEL_NAME,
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
    hist_gradient_evaluation: pd.DataFrame | None = None
    original_hist_gradient_evaluation: pd.DataFrame | None = None
    final_hist_gradient_evaluation: pd.DataFrame | None = None
    final_hist_gradient_comparison: pd.DataFrame | None = None


def available_model_names(assets: DashboardAssets) -> tuple[str, ...]:
    model_names = list(MODEL_NAMES)
    forecast_models = set(
        assets.rolling_forecasts["model_name"].dropna().unique()
    )
    if (
        HIST_GRADIENT_MODEL_NAME in forecast_models
        and (
            assets.original_hist_gradient_evaluation is not None
            or assets.hist_gradient_evaluation is not None
        )
    ):
        model_names.append(HIST_GRADIENT_MODEL_NAME)
    if (
        TUNED_HIST_GRADIENT_MODEL_NAME in forecast_models
        and assets.hist_gradient_evaluation is not None
    ):
        model_names.append(TUNED_HIST_GRADIENT_MODEL_NAME)
    if (
        FINAL_HIST_GRADIENT_MODEL_NAME in forecast_models
        and assets.final_hist_gradient_evaluation is not None
    ):
        model_names.append(FINAL_HIST_GRADIENT_MODEL_NAME)
    return tuple(model_names)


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
    base_dates = set(rolling_forecasts["forecast_date"].dt.normalize().unique())

    original_hgb_paths = (
        HIST_GRADIENT_FORECASTS_PATH,
        HIST_GRADIENT_EVALUATION_PATH,
    )
    original_hgb_presence = tuple(path.exists() for path in original_hgb_paths)
    if any(original_hgb_presence) and not all(original_hgb_presence):
        raise ValueError(
            "Original HGB forecasts and evaluation must both be present."
        )
    original_hist_gradient_evaluation = None
    if all(original_hgb_presence):
        original_hgb_forecasts = pd.read_csv(
            HIST_GRADIENT_FORECASTS_PATH,
            usecols=["datetime", "forecast_date", "model_name", "predicted_cnt"],
            parse_dates=["datetime", "forecast_date"],
        )
        validate_hist_gradient_forecasts(
            original_hgb_forecasts,
            model_name=HIST_GRADIENT_MODEL_NAME,
        )
        original_hist_gradient_evaluation = pd.read_csv(
            HIST_GRADIENT_EVALUATION_PATH
        )
        validate_hist_gradient_evaluation(
            original_hist_gradient_evaluation,
            original_hgb_forecasts,
            model_config=SELECTED_HIST_GRADIENT_CONFIG,
            model_name=HIST_GRADIENT_MODEL_NAME,
        )

    hgb_forecasts_available = TUNED_HIST_GRADIENT_FORECASTS_PATH.exists()
    hgb_evaluation_available = TUNED_HIST_GRADIENT_EVALUATION_PATH.exists()
    if hgb_forecasts_available != hgb_evaluation_available:
        raise ValueError(
            "HGB forecasts and retrospective evaluation must both be present "
            "before the dashboard enables HistGradientBoosting."
        )
    hist_gradient_evaluation = None
    if hgb_forecasts_available:
        hgb_forecasts = pd.read_csv(
            TUNED_HIST_GRADIENT_FORECASTS_PATH,
            usecols=["datetime", "forecast_date", "model_name", "predicted_cnt"],
            parse_dates=["datetime", "forecast_date"],
        )
        validate_hist_gradient_forecasts(
            hgb_forecasts,
            model_name=TUNED_HIST_GRADIENT_MODEL_NAME,
        )
        hgb_dates = set(hgb_forecasts["forecast_date"].dt.normalize().unique())
        if hgb_dates != base_dates:
            raise ValueError(
                "HGB forecasts must cover exactly the existing dashboard dates."
            )
        hist_gradient_evaluation = pd.read_csv(
            TUNED_HIST_GRADIENT_EVALUATION_PATH
        )
        validate_hist_gradient_evaluation(
            hist_gradient_evaluation,
            hgb_forecasts,
            model_config=TUNED_HIST_GRADIENT_ARTIFACT_CONFIG,
            model_name=TUNED_HIST_GRADIENT_MODEL_NAME,
        )
        rolling_forecasts = pd.concat(
            [rolling_forecasts, hgb_forecasts],
            ignore_index=True,
        )

    final_hgb_paths = (
        FINAL_HIST_GRADIENT_FORECASTS_PATH,
        FINAL_HIST_GRADIENT_EVALUATION_PATH,
        FINAL_HIST_GRADIENT_COMPARISON_PATH,
    )
    final_hgb_presence = tuple(path.exists() for path in final_hgb_paths)
    if any(final_hgb_presence) and not all(final_hgb_presence):
        raise ValueError(
            "Final HGB forecasts, evaluation, and comparison must all be present."
        )
    final_hist_gradient_evaluation = None
    final_hist_gradient_comparison = None
    if all(final_hgb_presence):
        final_hgb_forecasts = pd.read_csv(
            FINAL_HIST_GRADIENT_FORECASTS_PATH,
            usecols=["datetime", "forecast_date", "model_name", "predicted_cnt"],
            parse_dates=["datetime", "forecast_date"],
        )
        validate_hist_gradient_forecasts(
            final_hgb_forecasts,
            model_name=FINAL_HIST_GRADIENT_MODEL_NAME,
        )
        final_dates = set(
            final_hgb_forecasts["forecast_date"].dt.normalize().unique()
        )
        if final_dates != base_dates:
            raise ValueError(
                "Final HGB forecasts must cover exactly the existing dashboard dates."
            )
        final_hist_gradient_evaluation = pd.read_csv(
            FINAL_HIST_GRADIENT_EVALUATION_PATH
        )
        validate_hist_gradient_evaluation(
            final_hist_gradient_evaluation,
            final_hgb_forecasts,
            model_config=TUNED_HIST_GRADIENT_CONFIG,
            model_name=FINAL_HIST_GRADIENT_MODEL_NAME,
        )
        final_hist_gradient_comparison = pd.read_csv(
            FINAL_HIST_GRADIENT_COMPARISON_PATH
        )
        required_comparison_columns = {
            "model_name",
            "model_configuration",
            "evaluated_hours",
            "MAE",
            "RMSE",
            "runtime_seconds",
            "selection",
        }
        missing_comparison_columns = (
            required_comparison_columns.difference(
                final_hist_gradient_comparison.columns
            )
        )
        if missing_comparison_columns:
            raise ValueError(
                "Final HGB comparison is missing columns: "
                f"{sorted(missing_comparison_columns)}."
            )
        expected_comparison_models = {
            *COMMON_EVALUATION_MODELS,
            FINAL_HIST_GRADIENT_MODEL_NAME,
        }
        if (
            set(final_hist_gradient_comparison["model_name"])
            != expected_comparison_models
            or final_hist_gradient_comparison["model_name"].duplicated().any()
            or not final_hist_gradient_comparison["evaluated_hours"].eq(668).all()
        ):
            raise ValueError(
                "Final HGB comparison must contain every model on 668 common timestamps."
            )
        final_comparison_row = final_hist_gradient_comparison.loc[
            final_hist_gradient_comparison["model_name"]
            == FINAL_HIST_GRADIENT_MODEL_NAME
        ].iloc[0]
        final_evaluation_row = final_hist_gradient_evaluation.iloc[0]
        if (
            final_comparison_row["model_configuration"]
            != str(TUNED_HIST_GRADIENT_CONFIG["name"])
            or int(final_comparison_row["evaluated_hours"])
            != int(final_evaluation_row["common_evaluation_hours"])
            or not np.isclose(
                float(final_comparison_row["MAE"]),
                float(final_evaluation_row["MAE"]),
            )
            or not np.isclose(
                float(final_comparison_row["RMSE"]),
                float(final_evaluation_row["RMSE"]),
            )
        ):
            raise ValueError(
                "Final HGB comparison does not match its saved evaluation/configuration."
            )
        rolling_forecasts = pd.concat(
            [rolling_forecasts, final_hgb_forecasts],
            ignore_index=True,
        )

    expected_models = {*MODEL_NAMES, RANDOM_FOREST}
    if hgb_forecasts_available:
        expected_models.add(TUNED_HIST_GRADIENT_MODEL_NAME)
    if all(final_hgb_presence):
        expected_models.add(FINAL_HIST_GRADIENT_MODEL_NAME)
    available_models = set(rolling_forecasts["model_name"].dropna().unique())
    if available_models != expected_models:
        raise ValueError(
            "Rolling forecast results contain an unexpected model set."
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
        hist_gradient_evaluation=hist_gradient_evaluation,
        original_hist_gradient_evaluation=original_hist_gradient_evaluation,
        final_hist_gradient_evaluation=final_hist_gradient_evaluation,
        final_hist_gradient_comparison=final_hist_gradient_comparison,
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


def train_dashboard_hist_gradient(
    assets: DashboardAssets,
    model_name: str = TUNED_HIST_GRADIENT_MODEL_NAME,
):
    training_data = _training_data_before_forecast_period(assets)
    if training_data.empty:
        raise ValueError("No training history exists before the forecast period.")

    if model_name == TUNED_HIST_GRADIENT_MODEL_NAME:
        model_config = TUNED_HIST_GRADIENT_ARTIFACT_CONFIG
    elif model_name == FINAL_HIST_GRADIENT_MODEL_NAME:
        model_config = TUNED_HIST_GRADIENT_CONFIG
    else:
        raise ValueError(f"Unsupported HistGradientBoosting model: {model_name}")

    training_features = training_data.loc[:, HIST_GRADIENT_FEATURES].copy()
    model = build_hist_gradient_model(model_config)
    model.fit(training_features, training_data["cnt"])
    return model, training_features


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
    hist_gradient=None,
) -> tuple[pd.DataFrame, dict]:
    if model_name not in available_model_names(assets):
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
    saved_timestamps = pd.to_datetime(
        saved["datetime"],
        errors="raise",
    ).to_numpy(dtype="datetime64[ns]")
    forecast_timestamps = pd.to_datetime(
        forecast_rows["datetime"],
        errors="raise",
    ).to_numpy(dtype="datetime64[ns]")
    if not np.array_equal(saved_timestamps, forecast_timestamps):
        raise ValueError("Saved predictions do not align with forecast timestamps.")

    saved_predictions = pd.to_numeric(
        saved["predicted_cnt"], errors="coerce"
    ).reset_index(drop=True)

    if model_name in {
        HIST_GRADIENT_MODEL_NAME,
        TUNED_HIST_GRADIENT_MODEL_NAME,
        FINAL_HIST_GRADIENT_MODEL_NAME,
    }:
        if hist_gradient is None or training_features is None:
            raise ValueError(
                "HistGradientBoosting model and training features are required."
            )
        hgb_forecast_rows = forecast_rows.drop(
            columns=["lag_168"],
            errors="ignore",
        )
        predicted_rows = predict_day(
            hist_gradient,
            hgb_forecast_rows,
            feature_columns=HIST_GRADIENT_FEATURES,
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
                "The trained HistGradientBoosting model does not match the "
                "saved evaluation forecasts."
            )
    elif model_name == RANDOM_FOREST_CANDIDATE:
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

    if model_name in {
        HIST_GRADIENT_MODEL_NAME,
        TUNED_HIST_GRADIENT_MODEL_NAME,
        FINAL_HIST_GRADIENT_MODEL_NAME,
    }:
        if hist_gradient is None or training_features is None:
            raise ValueError(
                "HGB model and training features are required for explanations."
            )
        explanation = explain_hist_gradient_day(
            predicted_rows,
            history,
            hist_gradient,
            training_features,
            model_name=model_name,
        )
    else:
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
