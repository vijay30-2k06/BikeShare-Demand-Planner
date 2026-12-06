import unittest

import pandas as pd

from src.hist_gradient_validation import (
    FORBIDDEN_INPUT_COLUMNS,
    VALIDATION_FOLDS,
    ValidationFold,
    build_common_validation_sample,
    load_validation_data,
    split_chronological_data,
)
from src.hist_gradient_model import FEATURE_COLUMNS


class HistGradientValidationTests(unittest.TestCase):
    def test_loaded_data_excludes_test_period_and_forbidden_inputs(self):
        data = load_validation_data()

        self.assertLessEqual(data["dteday"].max(), pd.Timestamp("2012-12-03"))
        self.assertTrue(FORBIDDEN_INPUT_COLUMNS.isdisjoint(data.columns))
        self.assertTrue(set(FEATURE_COLUMNS).issubset(data.columns))

    def test_training_rows_precede_validation_fold(self):
        fold = ValidationFold(
            name="synthetic",
            start=pd.Timestamp("2012-09-05"),
            end=pd.Timestamp("2012-09-07"),
            status="test",
        )
        dates = pd.date_range("2012-09-01", "2012-09-07", freq="D")
        data = pd.DataFrame({
            "dteday": dates,
            "datetime": dates,
            "cnt": range(len(dates)),
        })
        for feature in FEATURE_COLUMNS:
            data[feature] = 1

        training, validation_dates = split_chronological_data(data, fold)

        self.assertEqual(training["dteday"].max(), pd.Timestamp("2012-09-04"))
        self.assertTrue((training["dteday"] < fold.start).all())
        self.assertEqual(validation_dates[0], fold.start)
        self.assertEqual(validation_dates[-1], fold.end)

    def test_rows_after_last_allowed_date_are_rejected(self):
        fold = VALIDATION_FOLDS[0]
        data = load_validation_data()
        future_row = data.iloc[[-1]].copy()
        future_row["dteday"] = pd.Timestamp("2012-12-04")
        future_row["datetime"] = pd.Timestamp("2012-12-04")

        with self.assertRaisesRegex(ValueError, "after Dec 3"):
            split_chronological_data(
                pd.concat([data, future_row], ignore_index=True),
                fold,
            )

    def test_metrics_input_is_paired_on_common_observed_timestamps(self):
        timestamps = pd.date_range("2012-09-11 07:00", periods=4, freq="h")
        actuals = pd.DataFrame({
            "datetime": timestamps,
            "actual_cnt": [10, 20, float("nan"), 40],
        })
        predictions = {
            "rf": pd.DataFrame({
                "datetime": timestamps,
                "predicted_cnt": [12, 18, 30, 42],
            }),
            "hgb": pd.DataFrame({
                "datetime": timestamps,
                "predicted_cnt": [11, float("nan"), 31, 39],
            }),
        }

        common = build_common_validation_sample(actuals, predictions)

        self.assertEqual(common["datetime"].tolist(), [timestamps[0], timestamps[3]])
        self.assertEqual(common["actual_cnt"].tolist(), [10.0, 40.0])
        self.assertEqual(common["prediction_0"].tolist(), [12.0, 42.0])
        self.assertEqual(common["prediction_1"].tolist(), [11.0, 39.0])


if __name__ == "__main__":
    unittest.main()
