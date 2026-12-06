import pandas as pd
import numpy as np
from collections.abc import Sequence


def get_forecast_day(data, forecast_date):

    forecast_date = pd.Timestamp(forecast_date).normalize()

    # Get existing records for this date
    day_rows = data[data["dteday"] == forecast_date]

    if day_rows.empty:
        raise ValueError("No dataset records found for this date")

    # Get calendar information
    day_info = day_rows.iloc[0]

    # Generate all 24 hours
    forecast_rows = pd.DataFrame({
        "datetime": pd.date_range(
            start=forecast_date,
            periods=24,
            freq="h"
        )
    })

    # Create date and hour features
    forecast_rows["dteday"] = forecast_date
    forecast_rows["hr"] = forecast_rows["datetime"].dt.hour
    forecast_rows["mnth"] = forecast_date.month

    # Copy calendar information
    for col in ["season", "yr", "holiday", "weekday", "workingday"]:
        forecast_rows[col] = day_info[col]

    # Create cyclical features
    forecast_rows["hour_sin"] = np.sin(
        2 * np.pi * forecast_rows["hr"] / 24
    )
    forecast_rows["hour_cos"] = np.cos(
        2 * np.pi * forecast_rows["hr"] / 24
    )

    forecast_rows["month_sin"] = np.sin(
        2 * np.pi * forecast_rows["mnth"] / 12
    )
    forecast_rows["month_cos"] = np.cos(
        2 * np.pi * forecast_rows["mnth"] / 12
    )

    # Get only historical data
    history = data[
        data["datetime"] < forecast_date
    ].copy()

    # Create historical demand lookup
    history_lookup = history.set_index("datetime")["cnt"]

    # Calculate historical demand features
    forecast_rows["lag_24"] = history_lookup.reindex(
        forecast_rows["datetime"] - pd.Timedelta(hours=24)
    ).to_numpy()

    forecast_rows["lag_168"] = history_lookup.reindex(
        forecast_rows["datetime"] - pd.Timedelta(hours=168)
    ).to_numpy()

    print("Forecast date:", forecast_date.date())
    print("Historical records:", len(history))
    print("Forecast hours:", len(forecast_rows))

    return forecast_rows, history
def predict_day(model, forecast_rows, feature_columns: Sequence[str] | None = None):

    if feature_columns is None:
        numeric_features = [
            "yr",
            "holiday",
            "workingday",
            "hour_sin",
            "hour_cos",
            "month_sin",
            "month_cos",
            "lag_24",
            "lag_168"
        ]
        categorical_features = ["season", "weekday"]
        feature_columns = numeric_features + categorical_features

    # Prepare input data
    X_forecast = forecast_rows[list(feature_columns)]

    # Generate predictions
    predictions = model.predict(X_forecast)

    # Add predictions to the forecast data
    forecast_rows["predicted_cnt"] = np.maximum(
        0, predictions
    ).round().astype(int)

    return forecast_rows


def predict_baseline_day(forecast_rows):
    """Predict each hour using the actual demand from the same hour one week earlier."""
    forecast_rows = forecast_rows.copy()
    forecast_rows["predicted_cnt"] = (
        forecast_rows["lag_168"]
        .round()
        .astype("Int64")
    )
    return forecast_rows