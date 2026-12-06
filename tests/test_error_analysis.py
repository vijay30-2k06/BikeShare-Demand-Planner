import unittest

import pandas as pd

from src.error_analysis import (
    MODEL_NAMES,
    build_paired_hourly,
    common_observations,
    daily_error_table,
)


class ErrorAnalysisTests(unittest.TestCase):
    def setUp(self):
        dates = {
            pd.Timestamp("2012-12-04"): (2, 0),
            pd.Timestamp("2012-12-08"): (6, 0),
        }
        self.calendar = pd.DataFrame(
            [
                {"dteday": date, "weekday": weekday, "holiday": holiday,
                 "day_type": "Weekend" if weekday in (0, 6) else "Weekday"}
                for date, (weekday, holiday) in dates.items()
            ]
        ).set_index("dteday")
        self.forecasts = pd.DataFrame([
            {
                "datetime": timestamp,
                "forecast_date": timestamp.normalize(),
                "model_name": model,
                "predicted_cnt": prediction,
                "actual_cnt": actual,
            }
            for timestamp, actual, predictions in (
                (pd.Timestamp("2012-12-04 00:00"), 10, (12, 11, 9)),
                (pd.Timestamp("2012-12-04 01:00"), 20, (21, 22, None)),
                (pd.Timestamp("2012-12-08 00:00"), 0, (1, 0, 1)),
                (pd.Timestamp("2012-12-08 01:00"), 20, (18, 19, 18)),
            )
            for model, prediction in zip(MODEL_NAMES, predictions)
        ])
        self.forecasts.loc[
            self.forecasts["datetime"] == pd.Timestamp("2012-12-04 01:00"),
            "actual_cnt",
        ] = float("nan")

    def test_only_common_observed_timestamps_are_scored(self):
        paired = build_paired_hourly(self.forecasts, self.calendar)
        common = common_observations(paired)

        self.assertEqual(len(paired), 4)
        self.assertEqual(len(common), 3)
        self.assertTrue(common["actual_cnt"].notna().all())
        self.assertTrue(common[list(MODEL_NAMES)].notna().all().all())

    def test_daily_totals_and_percentage_errors_use_paired_hours(self):
        paired = build_paired_hourly(self.forecasts, self.calendar)
        daily = daily_error_table(paired)
        rf = daily[daily["model_name"] == "Random Forest"].set_index(
            "forecast_date"
        )

        first_date = pd.Timestamp("2012-12-04")
        self.assertEqual(rf.loc[first_date, "observed_hours"], 1)
        self.assertEqual(rf.loc[first_date, "actual_total_common_hours"], 10)
        self.assertEqual(rf.loc[first_date, "predicted_total_common_hours"], 12)
        self.assertEqual(rf.loc[first_date, "absolute_error"], 2)
        self.assertEqual(rf.loc[first_date, "absolute_percentage_error"], 20)

    def test_inconsistent_actual_values_are_rejected(self):
        forecasts = self.forecasts.copy()
        timestamp = pd.Timestamp("2012-12-04 00:00")
        forecasts.loc[
            (forecasts["datetime"] == timestamp)
            & (forecasts["model_name"] == "SARIMAX"),
            "actual_cnt",
        ] = 99

        with self.assertRaisesRegex(ValueError, "inconsistent actual values"):
            build_paired_hourly(forecasts, self.calendar)


if __name__ == "__main__":
    unittest.main()
