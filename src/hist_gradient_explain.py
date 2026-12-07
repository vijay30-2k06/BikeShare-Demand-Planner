from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.hist_gradient_model import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    HIST_GRADIENT_MODEL_NAME,
)


FEATURE_DESCRIPTIONS = {
    "yr": "year indicator",
    "holiday": "holiday calendar flag",
    "workingday": "working-day calendar flag",
    "hour_sin": "cyclical hour feature",
    "hour_cos": "cyclical hour feature",
    "month_sin": "cyclical month feature",
    "month_cos": "cyclical month feature",
    "lag_24": "yesterday's same-hour demand",
    "season": "season category",
    "weekday": "weekday category",
}


def _rounded_prediction(model: Any, row: pd.Series) -> int:
    model_input = row.loc[list(FEATURE_COLUMNS)].to_frame().T
    prediction = float(model.predict(model_input)[0])
    return int(np.maximum(0, prediction).round())


def _reference_value(
    feature: str,
    training_features: pd.DataFrame,
) -> float | int | None:
    values = training_features[feature].dropna()
    if values.empty:
        return None
    if feature in CATEGORICAL_FEATURES:
        modes = values.mode()
        return None if modes.empty else modes.iloc[0]
    return float(values.median())


def _feature_effects(
    model: Any,
    row: pd.Series,
    training_features: pd.DataFrame,
    original_prediction: int,
) -> list[dict[str, Any]]:
    effects = []
    for feature in FEATURE_COLUMNS:
        if pd.isna(row[feature]):
            continue
        reference = _reference_value(feature, training_features)
        if reference is None or pd.isna(reference) or row[feature] == reference:
            continue

        counterfactual = row.copy()
        counterfactual[feature] = reference
        changed_prediction = _rounded_prediction(model, counterfactual)
        effects.append({
            "feature": feature,
            "description": FEATURE_DESCRIPTIONS.get(feature, feature),
            "observed_value": row[feature],
            "reference_value": reference,
            "prediction_change": original_prediction - changed_prediction,
            "counterfactual_prediction": changed_prediction,
            "verified": True,
            "causal": False,
        })
    return sorted(
        effects,
        key=lambda effect: abs(effect["prediction_change"]),
        reverse=True,
    )


def explain_hist_gradient_day(
    forecast_rows: pd.DataFrame,
    history: pd.DataFrame,
    model: Any,
    training_features: pd.DataFrame,
    *,
    top_n: int = 3,
    model_name: str = HIST_GRADIENT_MODEL_NAME,
) -> dict[str, Any]:
    required = {"datetime", "predicted_cnt", *FEATURE_COLUMNS}
    if not required.issubset(forecast_rows.columns):
        raise ValueError(
            f"HGB forecast rows are missing columns: "
            f"{sorted(required.difference(forecast_rows.columns))}."
        )
    if not set(FEATURE_COLUMNS).issubset(training_features.columns):
        raise ValueError("HGB training features do not match model inputs.")
    if not {"datetime", "dteday", "hr", "cnt"}.issubset(history.columns):
        raise ValueError("History must contain datetime, dteday, hr, and cnt.")
    if top_n < 1:
        raise ValueError("top_n must be at least one.")

    forecasts = forecast_rows.copy()
    forecasts["datetime"] = pd.to_datetime(forecasts["datetime"])
    past = history.copy()
    past["datetime"] = pd.to_datetime(past["datetime"])
    forecast_date = forecasts["datetime"].min().normalize()
    if len(forecasts) != 24 or forecasts["datetime"].duplicated().any():
        raise ValueError("An HGB daily explanation requires 24 unique timestamps.")
    if forecasts["datetime"].dt.normalize().nunique() != 1:
        raise ValueError("HGB forecast rows must belong to one calendar day.")
    if (past["datetime"] >= forecast_date).any():
        raise ValueError("HGB explanation history must precede the forecast day.")
    if "lag_168" in FEATURE_COLUMNS:
        raise ValueError("HGB explanations must not use lag_168.")

    forecasts["predicted_cnt"] = pd.to_numeric(
        forecasts["predicted_cnt"],
        errors="coerce",
    )
    predicted_values = np.maximum(
        0,
        model.predict(forecasts.loc[:, FEATURE_COLUMNS]),
    ).round()
    if not np.allclose(
        predicted_values,
        forecasts["predicted_cnt"].to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise ValueError("HGB model predictions do not match displayed forecasts.")

    available = forecasts.dropna(subset=["predicted_cnt"])
    complete_total = (
        float(available["predicted_cnt"].sum())
        if len(available) == 24
        else None
    )
    if complete_total is None:
        summary = (
            f"{model_name} has predictions for "
            f"{len(available)} of 24 hours."
        )
    else:
        summary = (
            f"{model_name} forecasts "
            f"{complete_total:,.0f} rentals for {forecast_date.day_name()}."
        )

    peak_hours = []
    for _, row in available.nlargest(top_n, "predicted_cnt").iterrows():
        predicted = int(round(float(row["predicted_cnt"])))
        effects = _feature_effects(
            model,
            row,
            training_features,
            predicted,
        )
        hour = row["datetime"].strftime("%I %p").lstrip("0")
        if effects:
            top_effects = effects[:2]
            detail = " ".join(
                f"Replacing {effect['description']} with its training reference "
                f"changes the prediction by {effect['prediction_change']:+d} rentals."
                for effect in top_effects
            )
            text = (
                f"At {hour}, {model_name} predicts about "
                f"{predicted} rentals. {detail} These are one-feature-at-a-time "
                "model comparisons, not causal effects."
            )
        else:
            text = (
                f"At {hour}, {model_name} predicts about "
                f"{predicted} rentals; no differing training-reference "
                "feature values were available for comparison."
            )
        peak_hours.append({
            "datetime": row["datetime"],
            "hour": hour,
            "predicted_cnt": predicted,
            "explanation": text,
            "model_effects": effects,
        })

    warnings = [
        "Future weather is not an input to this HGB model.",
        "One-feature-at-a-time HGB comparisons are model sensitivities, not causes.",
    ]
    if complete_total is None:
        warnings.append(
            "A complete daily total is unavailable because fewer than 24 "
            "predictions are present."
        )

    return {
        "model_name": model_name,
        "forecast_date": forecast_date,
        "predicted_daily_total": complete_total,
        "typical_day_total": None,
        "difference_from_typical": None,
        "comparable_day_count": 0,
        "day_summary": summary,
        "peak_hours": peak_hours,
        "reliability_warnings": warnings,
        "confidence_interval": None,
    }
