import unittest

import pandas as pd

from src.feature_experiment import (
    ADDITIONAL_CATEGORICAL_FEATURES,
    ADDITIONAL_NUMERIC_FEATURES,
    FeatureConfiguration,
    add_origin_available_features,
)


class OriginAvailableFeatureTests(unittest.TestCase):
    def test_rolling_means_use_only_records_before_forecast_day(self):
        forecast_date = pd.Timestamp("2012-11-06")
        timestamps = pd.date_range(
            forecast_date - pd.Timedelta(hours=168),
            periods=168,
            freq="h",
        )
        history = pd.DataFrame({
            "datetime": timestamps,
            "dteday": timestamps.normalize(),
            "cnt": list(range(1, 169)),
        })
        history = pd.concat([
            history,
            pd.DataFrame({
                "datetime": pd.date_range(forecast_date, periods=24, freq="h"),
                "dteday": forecast_date,
                "cnt": [9999] * 24,
            }),
        ], ignore_index=True)
        rows = pd.DataFrame({
            "datetime": pd.date_range(forecast_date, periods=2, freq="h"),
            "dteday": forecast_date,
            "hr": [0, 1],
            "weekday": [1, 1],
            "cnt": [9999, 9999],
        })
        config = FeatureConfiguration(
            name="rolling",
            description="test",
            additional_numeric_features=ADDITIONAL_NUMERIC_FEATURES,
        )

        result = add_origin_available_features(rows, history, config)

        self.assertEqual(result["history_mean_24h"].tolist(), [156.5, 156.5])
        self.assertEqual(result["history_mean_168h"].tolist(), [84.5, 84.5])

    def test_hour_weekday_interaction_is_created_from_known_calendar_fields(self):
        forecast_date = pd.Timestamp("2012-11-06")
        rows = pd.DataFrame({
            "datetime": [forecast_date, forecast_date + pd.Timedelta(hours=8)],
            "dteday": [forecast_date, forecast_date],
            "hr": [0, 8],
            "weekday": [1, 1],
        })
        config = FeatureConfiguration(
            name="interaction",
            description="test",
            additional_categorical_features=ADDITIONAL_CATEGORICAL_FEATURES,
        )

        result = add_origin_available_features(rows, pd.DataFrame(), config)

        self.assertEqual(
            result["hour_weekday"].tolist(),
            ["weekday_1_hour_00", "weekday_1_hour_08"],
        )


if __name__ == "__main__":
    unittest.main()
