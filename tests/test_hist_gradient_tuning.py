import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.hist_gradient_model import (
    FEATURE_COLUMNS,
    SELECTED_HIST_GRADIENT_CONFIG,
)
from src.hist_gradient_tuning import (
    TUNED_HIST_GRADIENT_ARTIFACT_CONFIG,
    TUNED_HIST_GRADIENT_CONFIG,
    TUNING_CONFIGURATIONS,
    TUNING_FOLDS,
    run_hist_gradient_tuning,
    save_hist_gradient_tuning_results,
)
from src.hist_gradient_validation import ValidationFold


def build_synthetic_hourly_data() -> pd.DataFrame:
    timestamps = pd.date_range("2012-01-01", periods=6 * 24, freq="h")
    frame = pd.DataFrame({"datetime": timestamps})
    frame["dteday"] = frame["datetime"].dt.normalize()
    frame["hr"] = frame["datetime"].dt.hour
    frame["mnth"] = frame["datetime"].dt.month
    frame["season"] = 1
    frame["yr"] = 0
    frame["holiday"] = 0
    frame["weekday"] = frame["datetime"].dt.dayofweek
    frame["workingday"] = frame["weekday"].lt(5).astype(int)
    frame["cnt"] = 80 + frame["hr"] * 3 + frame["datetime"].dt.day
    frame["hour_sin"] = np.sin(2 * np.pi * frame["hr"] / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["hr"] / 24)
    frame["month_sin"] = np.sin(2 * np.pi * frame["mnth"] / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame["mnth"] / 12)
    demand = frame.set_index("datetime")["cnt"]
    frame["lag_24"] = demand.reindex(
        frame["datetime"] - pd.Timedelta(hours=24)
    ).to_numpy()
    return frame


class HistGradientTuningTests(unittest.TestCase):
    def test_predeclared_folds_and_grid_are_separate_from_december_test(self):
        self.assertEqual(len(TUNING_FOLDS), 2)
        self.assertTrue(all(
            fold.end < pd.Timestamp("2012-09-11")
            for fold in TUNING_FOLDS
        ))
        self.assertEqual(len(TUNING_CONFIGURATIONS), 9)
        self.assertIn(
            {
                "name": SELECTED_HIST_GRADIENT_CONFIG["name"],
                "learning_rate": SELECTED_HIST_GRADIENT_CONFIG["learning_rate"],
                "max_iter": SELECTED_HIST_GRADIENT_CONFIG["max_iter"],
                "max_leaf_nodes": SELECTED_HIST_GRADIENT_CONFIG["max_leaf_nodes"],
            },
            TUNING_CONFIGURATIONS,
        )
        self.assertIn(TUNED_HIST_GRADIENT_CONFIG, TUNING_CONFIGURATIONS)
        self.assertEqual(TUNED_HIST_GRADIENT_CONFIG["learning_rate"], 0.15)
        self.assertEqual(TUNED_HIST_GRADIENT_CONFIG["max_iter"], 200)
        self.assertEqual(TUNED_HIST_GRADIENT_CONFIG["max_leaf_nodes"], 15)
        self.assertEqual(TUNED_HIST_GRADIENT_ARTIFACT_CONFIG["learning_rate"], 0.10)
        self.assertEqual(TUNED_HIST_GRADIENT_ARTIFACT_CONFIG["max_iter"], 200)
        self.assertEqual(TUNED_HIST_GRADIENT_ARTIFACT_CONFIG["max_leaf_nodes"], 15)
        self.assertNotIn("lag_168", FEATURE_COLUMNS)

    def test_tuning_uses_chronological_training_and_common_actual_samples(self):
        data = build_synthetic_hourly_data()
        data = data.drop(index=24 * 4 + 8).reset_index(drop=True)
        fold = ValidationFold(
            name="synthetic_2012-01-05_to_2012-01-06",
            start=pd.Timestamp("2012-01-05"),
            end=pd.Timestamp("2012-01-06"),
            status="synthetic test fold",
        )
        configurations = (
            {
                "name": "small config A",
                "learning_rate": 0.05,
                "max_iter": 2,
                "max_leaf_nodes": 3,
            },
            {
                "name": "small config B",
                "learning_rate": 0.10,
                "max_iter": 2,
                "max_leaf_nodes": 3,
            },
        )

        results = run_hist_gradient_tuning(
            data,
            folds=(fold,),
            configurations=configurations,
        )

        self.assertEqual(len(results), 2)
        self.assertTrue((results["forecast_hours"] == 48).all())
        self.assertTrue((results["predicted_hours"] == 48).all())
        self.assertTrue((results["available_actual_hours"] == 47).all())
        self.assertTrue((results["common_evaluation_timestamps"] == 47).all())
        self.assertTrue((results["prediction_coverage_pct"] == 100).all())
        self.assertTrue((results["runtime_seconds"] > 0).all())

    def test_tuning_results_save_to_new_path_without_overwriting(self):
        results = pd.DataFrame([{
            "model_name": "small config",
            "learning_rate": 0.05,
            "max_iter": 2,
            "max_leaf_nodes": 3,
            "MAE": 1.0,
            "RMSE": 1.0,
            "runtime_seconds": 0.1,
            "common_evaluation_timestamps": 10,
        }])
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "tuning.csv"
            save_hist_gradient_tuning_results(results, output_path)
            original_content = output_path.read_bytes()
            with self.assertRaises(FileExistsError):
                save_hist_gradient_tuning_results(results, output_path)
            self.assertEqual(output_path.read_bytes(), original_content)


if __name__ == "__main__":
    unittest.main()
