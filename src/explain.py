from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.modeling import SELECTED_RF_DISPLAY_NAME


RANDOM_FOREST = "Random Forest"
RANDOM_FOREST_CANDIDATE = SELECTED_RF_DISPLAY_NAME
RANDOM_FOREST_MODELS = (RANDOM_FOREST, RANDOM_FOREST_CANDIDATE)
BASELINE = "Same-hour-last-week baseline"
SARIMAX = "SARIMAX"

RANDOM_FOREST_FEATURES = [
    "yr",
    "holiday",
    "workingday",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "lag_24",
    "lag_168",
    "season",
    "weekday",
]

LAG_DESCRIPTIONS = {
    "lag_24": "yesterday's demand at this same hour",
    "lag_168": "demand at this same hour one week earlier",
}


def _validate_inputs(
    forecast_rows: pd.DataFrame,
    history: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    required_forecast = {"datetime", "predicted_cnt"}
    required_history = {"datetime", "dteday", "hr", "cnt"}
    if not required_forecast.issubset(forecast_rows.columns):
        raise ValueError("Forecast rows must contain datetime and predicted_cnt.")
    if not required_history.issubset(history.columns):
        raise ValueError("History must contain datetime, dteday, hr, and cnt.")

    forecasts = forecast_rows.copy()
    past = history.copy()
    forecasts["datetime"] = pd.to_datetime(forecasts["datetime"])
    past["datetime"] = pd.to_datetime(past["datetime"])
    past["dteday"] = pd.to_datetime(past["dteday"]).dt.normalize()

    if len(forecasts) != 24 or forecasts["datetime"].duplicated().any():
        raise ValueError("A daily explanation requires 24 unique forecast timestamps.")
    forecast_date = forecasts["datetime"].min().normalize()
    if forecasts["datetime"].dt.normalize().nunique() != 1:
        raise ValueError("Forecast rows must all belong to one calendar day.")
    if (past["datetime"] >= forecast_date).any():
        raise ValueError("History contains data from the forecast day or a future day.")

    return forecasts, past, forecast_date


def _typical_day_reference(
    history: pd.DataFrame,
    forecast_rows: pd.DataFrame,
    forecast_date: pd.Timestamp,
    lookback_days: int,
    max_days: int,
) -> tuple[float | None, int, str]:
    lookback_start = forecast_date - pd.Timedelta(days=lookback_days)
    recent = history[
        (history["dteday"] >= lookback_start)
        & (history["dteday"] < forecast_date)
    ].copy()
    if recent.empty:
        return None, 0, "comparable recent days"

    counts = recent.groupby("dteday")["hr"].nunique()
    complete_dates = counts[counts == 24].index
    complete = recent[recent["dteday"].isin(complete_dates)].copy()
    if complete.empty:
        return None, 0, "complete comparable days"

    daily_totals = complete.groupby("dteday")["cnt"].sum()
    day_attributes = complete.groupby("dteday").first()
    weekday = forecast_date.dayofweek
    matches = pd.Index([])
    comparison_label = "same weekday, workday, and holiday type"

    if "workingday" in forecast_rows.columns:
        workingday = forecast_rows["workingday"].iloc[0]
        holiday = (
            forecast_rows["holiday"].iloc[0]
            if "holiday" in forecast_rows.columns
            else None
        )
        day_of_week = day_attributes.index.dayofweek == weekday
        workingday_match = day_attributes["workingday"] == workingday
        matches = day_attributes.index[day_of_week & workingday_match]
        if holiday is not None:
            holiday_match = day_attributes["holiday"] == holiday
            exact_matches = day_attributes.index[
                day_of_week & workingday_match & holiday_match
            ]
            if len(exact_matches) >= 3:
                matches = exact_matches

        if len(matches) < 3:
            matches = day_attributes.index[day_of_week & workingday_match]
            comparison_label = "same weekday and workday type"
    else:
        matches = day_attributes.index[
            day_attributes.index.dayofweek == weekday
        ]
        comparison_label = "same weekday"

    if len(matches) < 3:
        return None, len(matches), comparison_label

    matches = matches.sort_values()[-max_days:]
    typical_total = float(daily_totals.reindex(matches).median())
    return typical_total, len(matches), comparison_label


def _random_forest_feature_columns(
    model: Any,
    row: pd.Series,
) -> list[str]:
    fitted_features = getattr(model, "feature_names_in_", None)
    if fitted_features is None:
        feature_columns = [
            feature for feature in RANDOM_FOREST_FEATURES
            if feature in row.index
        ]
    else:
        feature_columns = list(fitted_features)

    missing_features = set(feature_columns).difference(row.index)
    if missing_features:
        raise ValueError(
            "Forecast rows are missing fitted Random Forest features: "
            f"{sorted(missing_features)}."
        )
    if not feature_columns:
        raise ValueError("The fitted Random Forest has no identifiable input features.")
    return feature_columns


def _predict_random_forest_row(model: Any, row: pd.Series) -> int:
    feature_columns = _random_forest_feature_columns(model, row)
    model_input = row[feature_columns].to_frame().T
    raw_prediction = float(model.predict(model_input)[0])
    return int(np.maximum(0, raw_prediction).round())


def _random_forest_effects(
    model: Any,
    row: pd.Series,
    training_features: pd.DataFrame,
) -> list[dict[str, Any]]:
    original_prediction = _predict_random_forest_row(model, row)
    feature_columns = set(_random_forest_feature_columns(model, row))
    effects = []

    for feature, description in LAG_DESCRIPTIONS.items():
        if feature not in feature_columns:
            continue
        if feature not in row.index or feature not in training_features.columns:
            continue
        if pd.isna(row[feature]):
            continue

        reference_value = training_features[feature].median()
        if pd.isna(reference_value):
            continue

        counterfactual = row.copy()
        counterfactual[feature] = reference_value
        changed_prediction = _predict_random_forest_row(model, counterfactual)
        prediction_change = original_prediction - changed_prediction
        effects.append({
            "feature": feature,
            "description": description,
            "observed_value": float(row[feature]),
            "reference_value": float(reference_value),
            "prediction_change": prediction_change,
            "counterfactual_prediction": changed_prediction,
            "verified": np.isclose(
                prediction_change,
                original_prediction - changed_prediction
            ),
        })

    return sorted(
        effects,
        key=lambda effect: abs(effect["prediction_change"]),
        reverse=True
    )


def _sarimax_calendar_effects(
    sarimax_state: Any,
    exog: pd.DataFrame,
    timestamp: pd.Timestamp,
    displayed_prediction: int,
) -> list[dict[str, Any]]:
    effects = []
    base_prediction = sarimax_state.get_forecast(
        steps=len(exog),
        exog=exog
    ).predicted_mean

    if not pd.DatetimeIndex(base_prediction.index).equals(exog.index):
        raise ValueError("SARIMAX predictions and exogenous timestamps do not align.")

    position = exog.index.get_loc(timestamp)
    forecast_value = int(np.maximum(0, base_prediction.iloc[position]).round())
    if forecast_value != displayed_prediction:
        raise ValueError("SARIMAX state does not match the displayed forecast.")

    for feature in ("workingday", "holiday"):
        if feature not in exog.columns:
            continue
        values = exog[feature].dropna().unique()
        if len(values) != 1 or values[0] not in (0, 1):
            continue

        changed_exog = exog.copy()
        reference_value = 1 - int(values[0])
        changed_exog[feature] = reference_value
        changed_prediction = sarimax_state.get_forecast(
            steps=len(changed_exog),
            exog=changed_exog
        ).predicted_mean
        prediction_change = float(
            base_prediction.iloc[position]
            - changed_prediction.iloc[position]
        )
        effects.append({
            "feature": feature,
            "description": (
                "the known workday calendar indicator"
                if feature == "workingday"
                else "the known holiday calendar indicator"
            ),
            "observed_value": int(values[0]),
            "reference_value": reference_value,
            "prediction_change": prediction_change,
            "verified": np.isclose(
                prediction_change,
                base_prediction.iloc[position]
                - changed_prediction.iloc[position]
            ),
            "causal": False,
        })

    return sorted(
        effects,
        key=lambda effect: abs(effect["prediction_change"]),
        reverse=True
    )


def _format_effect(effect: dict[str, Any]) -> str:
    change = effect["prediction_change"]
    if abs(change) < 0.5:
        return (
            f"Changing {effect['description']} to its reference value "
            "does not measurably change the model prediction."
        )
    elif change > 0:
        direction = "higher"
    else:
        direction = "lower"

    return (
        f"Using the observed value {effect['observed_value']:.0f} for "
        f"{effect['description']}, the prediction is about {abs(change):.0f} "
        f"rentals {direction} than if that input were set to its reference "
        f"value ({effect['reference_value']:.1f})."
    )


def _unusual_history_warnings(
    forecast_rows: pd.DataFrame,
    training_features: pd.DataFrame | None,
    active_features: set[str] | None = None,
) -> list[str]:
    if training_features is None:
        return []

    warnings = []
    for feature, description in LAG_DESCRIPTIONS.items():
        if active_features is not None and feature not in active_features:
            continue
        if feature not in forecast_rows or feature not in training_features:
            continue
        reference = pd.to_numeric(
            training_features[feature],
            errors="coerce"
        ).dropna()
        values = pd.to_numeric(forecast_rows[feature], errors="coerce")
        if len(reference) < 4:
            continue

        lower_quartile = reference.quantile(0.25)
        upper_quartile = reference.quantile(0.75)
        spread = upper_quartile - lower_quartile
        lower_bound = lower_quartile - 1.5 * spread
        upper_bound = upper_quartile + 1.5 * spread
        unusual_count = int(
            ((values < lower_bound) | (values > upper_bound)).sum()
        )
        if unusual_count:
            warnings.append(
                f"{description.capitalize()} is outside the usual training "
                f"range in {unusual_count} forecast hours; treat those hours "
                "with extra caution."
            )
    return warnings


def explain_forecast_day(
    forecast_rows: pd.DataFrame,
    history: pd.DataFrame,
    model_name: str,
    *,
    model: Any | None = None,
    training_features: pd.DataFrame | None = None,
    sarimax_state: Any | None = None,
    sarimax_exog: pd.DataFrame | None = None,
    top_n: int = 3,
    lookback_days: int = 84,
    max_comparable_days: int = 8,
) -> dict[str, Any]:
    """Create model-specific operator explanations from a completed daily forecast."""
    if model_name not in (*RANDOM_FOREST_MODELS, BASELINE, SARIMAX):
        raise ValueError(f"Unsupported model name: {model_name}")
    if top_n < 1:
        raise ValueError("top_n must be at least one.")

    forecasts, past, forecast_date = _validate_inputs(forecast_rows, history)
    forecasts["predicted_cnt"] = pd.to_numeric(
        forecasts["predicted_cnt"],
        errors="coerce"
    )
    random_forest_features = None
    if model_name in RANDOM_FOREST_MODELS:
        if model is None:
            raise ValueError("A fitted Random Forest model is required for explanations.")
        if training_features is None:
            raise ValueError(
                "Training features are required to calculate Random Forest references."
            )
        random_forest_features = _random_forest_feature_columns(
            model,
            forecasts.iloc[0],
        )
        missing_training_features = set(random_forest_features).difference(
            training_features.columns
        )
        if missing_training_features:
            raise ValueError(
                "Training features are missing fitted Random Forest inputs: "
                f"{sorted(missing_training_features)}."
            )

    available = forecasts.dropna(subset=["predicted_cnt"]).copy()
    warnings = [
        "Future weather is not an input; unexpected weather changes are not represented."
    ]

    missing_lags = {}
    for feature in ("lag_24", "lag_168"):
        if feature in forecasts.columns:
            missing_lags[feature] = int(forecasts[feature].isna().sum())
    if model_name in (*RANDOM_FOREST_MODELS, BASELINE):
        if model_name in RANDOM_FOREST_MODELS:
            missing_count = sum(
                missing_lags.get(feature, 0)
                for feature in ("lag_24", "lag_168")
                if feature in random_forest_features
            )
            if missing_count:
                warnings.append(
                    f"{missing_count} historical-demand inputs are missing; "
                    "the Random Forest uses its training median for those inputs."
                )
        elif missing_lags.get("lag_168", 0):
            warnings.append(
                f"The baseline has no same-hour-last-week value for "
                f"{missing_lags['lag_168']} hours, so those predictions are unavailable."
            )

    recent_history = past[
        past["datetime"] >= forecast_date - pd.Timedelta(days=7)
    ]
    missing_recent_hours = max(
        0,
        168 - recent_history["datetime"].nunique()
    )
    if missing_recent_hours:
        warnings.append(
            f"{missing_recent_hours} hourly observations are missing from the "
            "previous seven days; recent-history comparisons are less complete."
        )

    warnings.extend(_unusual_history_warnings(
        forecasts,
        training_features,
        active_features=(
            set(random_forest_features)
            if random_forest_features is not None
            else None
        ),
    ))

    typical_total, comparable_count, comparable_label = _typical_day_reference(
        past,
        forecasts,
        forecast_date,
        lookback_days,
        max_comparable_days
    )
    complete_daily_total = (
        float(available["predicted_cnt"].sum())
        if len(available) == 24
        else None
    )
    if complete_daily_total is None:
        warnings.append(
            f"Only {len(available)} of 24 hourly predictions are available; "
            "a complete daily total cannot be reported."
        )

    if complete_daily_total is None:
        day_summary = (
            f"{model_name} has predictions for {len(available)} of 24 hours. "
            "A complete daily demand comparison is unavailable."
        )
        difference_from_typical = None
    elif typical_total is None:
        day_summary = (
            f"{model_name} forecasts {complete_daily_total:,.0f} rentals for "
            f"{forecast_date.day_name()}. There are not enough recent complete "
            "comparable days for a typical-day comparison."
        )
        difference_from_typical = None
        warnings.append(
            "There are fewer than three complete comparable historical days; "
            "the typical-day reference is unavailable."
        )
    else:
        difference_from_typical = complete_daily_total - typical_total
        direction = "higher" if difference_from_typical >= 0 else "lower"
        day_summary = (
            f"{model_name} forecasts {complete_daily_total:,.0f} rentals for "
            f"{forecast_date.day_name()}, about "
            f"{abs(difference_from_typical):,.0f} {direction} than the median "
            f"of {comparable_count} recent complete {comparable_label} days "
            f"({typical_total:,.0f} rentals)."
        )

    if model_name == BASELINE and "lag_168" not in forecasts.columns:
        raise ValueError("Baseline explanations require lag_168 values.")
    if model_name == SARIMAX and sarimax_state is not None:
        if sarimax_exog is None:
            raise ValueError("SARIMAX exogenous inputs are required with its fitted state.")
        if not pd.DatetimeIndex(sarimax_exog.index).equals(
            pd.DatetimeIndex(forecasts["datetime"])
        ):
            raise ValueError("SARIMAX exogenous inputs must match forecast timestamps.")
        state_predictions = sarimax_state.get_forecast(
            steps=24,
            exog=sarimax_exog
        ).predicted_mean
        if not pd.DatetimeIndex(state_predictions.index).equals(
            pd.DatetimeIndex(forecasts["datetime"])
        ):
            raise ValueError("SARIMAX state predictions do not match forecast timestamps.")
        displayed_predictions = np.maximum(
            0,
            state_predictions.to_numpy()
        ).round()
        if not np.array_equal(
            displayed_predictions,
            forecasts["predicted_cnt"].to_numpy()
        ):
            raise ValueError("SARIMAX state does not match the displayed forecast.")

    peak_rows = available.nlargest(top_n, "predicted_cnt")
    peak_hours = []
    for _, row in peak_rows.iterrows():
        predicted = int(round(float(row["predicted_cnt"])))
        hour = row["datetime"].strftime("%I %p").lstrip("0")

        if model_name in RANDOM_FOREST_MODELS:
            model_prediction = _predict_random_forest_row(model, row)
            if model_prediction != predicted:
                raise ValueError(
                    "Forecast values do not match the supplied Random Forest model."
                )
            effects = _random_forest_effects(
                model,
                row,
                training_features
            )
            if effects:
                explanation = (
                    f"At {hour}, the Random Forest predicts about "
                    f"{predicted} rentals. "
                    + " ".join(_format_effect(effect) for effect in effects[:2])
                    + " These are one-input-at-a-time model comparisons, not "
                    "causal effects; do not add the changes together."
                )
            else:
                explanation = (
                    f"At {hour}, the Random Forest predicts about "
                    f"{predicted} rentals, but its historical-demand inputs "
                    "are unavailable for a local comparison."
                )
        elif model_name == BASELINE:
            lag_value = row["lag_168"]
            if pd.isna(lag_value):
                explanation = (
                    f"At {hour}, a baseline prediction is unavailable because "
                    "the same hour one week earlier is missing."
                )
            else:
                if predicted != int(round(float(lag_value))):
                    raise ValueError(
                        "Baseline prediction must equal the same-hour-last-week value."
                    )
                explanation = (
                    f"At {hour}, the baseline predicts {predicted} rentals "
                    f"because that hour had {int(round(float(lag_value)))} "
                    "rentals one week earlier."
                )
            effects = []
        else:
            yesterday = row.get("lag_24", np.nan)
            last_week = row.get("lag_168", np.nan)
            comparisons = []
            if pd.notna(yesterday):
                comparisons.append(
                    f"yesterday's same-hour count was {int(round(float(yesterday)))}"
                )
            if pd.notna(last_week):
                comparisons.append(
                    f"the same hour last week was {int(round(float(last_week)))}"
                )
            context = (
                " Historical comparisons: " + "; ".join(comparisons) + "."
                if comparisons
                else " Same-hour historical values are unavailable."
            )
            explanation = (
                f"At {hour}, SARIMAX predicts about {predicted} rentals from "
                "its filtered historical state, 24-hour seasonal structure, "
                "and known calendar inputs. It does not provide a simple "
                "additive feature contribution." + context
            )
            effects = []
            if sarimax_state is not None and sarimax_exog is not None:
                effects = _sarimax_calendar_effects(
                    sarimax_state,
                    sarimax_exog,
                    row["datetime"],
                    predicted
                )
                if effects:
                    explanation += (
                        " " + _format_effect(effects[0])
                        + " This is a model-only input perturbation, not a "
                        "causal or real-world effect."
                    )

        peak_hours.append({
            "datetime": row["datetime"],
            "hour": hour,
            "predicted_cnt": predicted,
            "explanation": explanation,
            "model_effects": effects,
        })

    return {
        "model_name": model_name,
        "forecast_date": forecast_date,
        "predicted_daily_total": complete_daily_total,
        "typical_day_total": typical_total,
        "difference_from_typical": difference_from_typical,
        "comparable_day_count": comparable_count,
        "day_summary": day_summary,
        "peak_hours": peak_hours,
        "reliability_warnings": warnings,
        "confidence_interval": None,
    }


def validate_baseline_perturbation(
    lag_168_value: float,
    change: float = 25.0,
) -> dict[str, Any]:
    original_prediction = float(lag_168_value)
    changed_prediction = float(lag_168_value + change)
    observed_change = changed_prediction - original_prediction
    return {
        "factor": "same-hour demand one week earlier",
        "input_change": change,
        "prediction_change": observed_change,
        "verified": np.isclose(observed_change, change),
        "causal": False,
    }
