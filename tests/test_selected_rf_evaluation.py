import unittest

import pandas as pd

from src.selected_rf_evaluation import (
    REFERENCE_MODELS,
    build_common_scoring_sample,
    training_data_before_forecast_start,
)


class SelectedRandomForestEvaluationTests(unittest.TestCase):
    def test_training_rows_stop_before_the_december_forecast_period(self):
        data = pd.DataFrame({
            "dteday": pd.to_datetime([
                "2012-12-03",
                "2012-12-04",
                "2012-12-05",
            ]),
            "cnt": [100, 200, 300],
        })

        training = training_data_before_forecast_start(data)

        self.assertEqual(len(training), 1)
        self.assertEqual(training["dteday"].max(), pd.Timestamp("2012-12-03"))

    def test_candidate_metrics_can_use_the_same_common_sample_as_original_models(self):
        timestamps = pd.date_range("2012-12-04", periods=5, freq="h")
        actuals = pd.DataFrame({
            "datetime": timestamps,
            "actual_cnt": [10, 20, 30, 40, 50],
        })
        candidate = pd.DataFrame({
            "datetime": timestamps,
            "predicted_cnt": [11, 21, 31, 41, 51],
        })
        reference_rows = []
        for model_name in REFERENCE_MODELS:
            values = [10, 20, 30, 40, 50]
            if model_name == REFERENCE_MODELS[1]:
                values[1] = None
            if model_name == REFERENCE_MODELS[2]:
                values[2] = None
            reference_rows.extend(
                {
                    "datetime": timestamp,
                    "model_name": model_name,
                    "predicted_cnt": value,
                }
                for timestamp, value in zip(timestamps, values)
            )
        references = pd.DataFrame(reference_rows)

        common = build_common_scoring_sample(
            actuals,
            candidate,
            references,
        )

        self.assertEqual(len(common), 3)
        self.assertEqual(
            common["datetime"].tolist(),
            [timestamps[0], timestamps[3], timestamps[4]],
        )
        self.assertEqual(common["candidate_predicted_cnt"].tolist(), [11, 41, 51])


if __name__ == "__main__":
    unittest.main()
