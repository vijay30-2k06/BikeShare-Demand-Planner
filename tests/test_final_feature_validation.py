import unittest

import pandas as pd

from src.final_feature_validation import (
    CANDIDATE_CONFIGURATION,
    CURRENT_CONFIGURATION,
    CANDIDATE_MODEL_NAME,
    CURRENT_MODEL_NAME,
    VALIDATION_END,
    VALIDATION_START,
    build_common_sample,
    split_chronological_data,
)
from src.modeling import build_random_forest
from src.modeling import (
    HISTORICAL_RF_FEATURES,
    SELECTED_RF_CONFIG,
    SELECTED_RF_FEATURES,
    build_selected_random_forest,
)


class FinalFeatureValidationTests(unittest.TestCase):
    def test_candidate_excludes_only_lag_168_and_default_keeps_it(self):
        self.assertIn("lag_168", CURRENT_CONFIGURATION.feature_columns)
        self.assertNotIn("lag_168", CANDIDATE_CONFIGURATION.feature_columns)
        self.assertIn("lag_24", CANDIDATE_CONFIGURATION.feature_columns)

        default_model = build_random_forest(
            {"n_estimators": 2, "max_depth": 2}
        )
        candidate_model = build_random_forest(
            {"n_estimators": 2, "max_depth": 2},
            excluded_features=CANDIDATE_CONFIGURATION.excluded_features,
        )
        default_numeric = default_model.named_steps["preprocessor"].transformers[0][2]
        candidate_numeric = candidate_model.named_steps[
            "preprocessor"
        ].transformers[0][2]

        self.assertIn("lag_168", default_numeric)
        self.assertNotIn("lag_168", candidate_numeric)
        self.assertIn("lag_24", candidate_numeric)
        self.assertIn("lag_168", HISTORICAL_RF_FEATURES)
        self.assertNotIn("lag_168", SELECTED_RF_FEATURES)

        selected_model = build_selected_random_forest()
        selected_parameters = selected_model.named_steps["model"].get_params()
        self.assertEqual(SELECTED_RF_CONFIG, {"n_estimators": 100, "max_depth": 15})
        self.assertEqual(selected_parameters["n_estimators"], 100)
        self.assertEqual(selected_parameters["max_depth"], 15)

    def test_split_ends_training_on_october_8_and_rejects_later_data(self):
        dates = pd.date_range(
            VALIDATION_START - pd.Timedelta(days=1),
            VALIDATION_END,
            freq="D",
        )
        data = pd.DataFrame({"dteday": dates})

        training, validation_dates = split_chronological_data(data)

        self.assertEqual(
            training["dteday"].max(),
            pd.Timestamp("2012-10-08"),
        )
        self.assertEqual(validation_dates[0], VALIDATION_START)
        self.assertEqual(validation_dates[-1], VALIDATION_END)
        with self.assertRaisesRegex(ValueError, "Rows after Nov 5"):
            split_chronological_data(pd.concat([
                data,
                pd.DataFrame({"dteday": [VALIDATION_END + pd.Timedelta(days=1)]}),
            ], ignore_index=True))

    def test_metrics_use_only_common_observed_timestamps(self):
        timestamps = pd.date_range(
            "2012-10-09 07:00",
            periods=12,
            freq="h",
        )
        actuals = pd.DataFrame({
            "datetime": timestamps[:3],
            "actual_cnt": [10, 20, float("nan")],
        })
        predictions = {
            CURRENT_MODEL_NAME: pd.DataFrame({
                "datetime": timestamps[:3],
                "predicted_cnt": [12, 22, 30],
            }),
            CANDIDATE_MODEL_NAME: pd.DataFrame({
                "datetime": timestamps[:3],
                "predicted_cnt": [10, float("nan"), 30],
            }),
        }

        common = build_common_sample(actuals, predictions)

        self.assertEqual(len(common), 1)
        self.assertEqual(common.loc[0, "actual_cnt"], 10)
        self.assertEqual(common.loc[0, "prediction_0"], 12)
        self.assertEqual(common.loc[0, "prediction_1"], 10)


if __name__ == "__main__":
    unittest.main()
