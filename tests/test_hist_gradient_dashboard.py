import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.dashboard_data import (
    DashboardAssets,
    MODEL_NAMES,
    available_model_names,
    build_daily_forecast,
    load_prepared_hourly_data,
)
from src.hist_gradient_dashboard import (
    COMMON_EVALUATION_MODELS,
    FINAL_TEST_START,
    FINAL_TEST_END,
    evaluate_hist_gradient_forecasts,
    generate_hist_gradient_forecasts,
    save_hist_gradient_forecasts,
    validate_hist_gradient_evaluation,
)
from src.hist_gradient_model import (
    FEATURE_COLUMNS,
    HIST_GRADIENT_MODEL_NAME,
)


class HistGradientDashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_prepared_hourly_data()
        cls.forecast_date = pd.Timestamp("2012-11-06")
        cls.small_config = {
            "name": "test configuration",
            "learning_rate": 0.1,
            "max_iter": 5,
            "max_leaf_nodes": 7,
        }

    def generate(self, data):
        with patch(
            "src.hist_gradient_dashboard.SELECTED_HIST_GRADIENT_CONFIG",
            self.small_config,
        ):
            return generate_hist_gradient_forecasts(data, [self.forecast_date])

    def test_forecast_is_24_hours_and_uses_only_selected_features(self):
        forecasts, _, training_features = self.generate(self.data)

        self.assertEqual(len(forecasts), 24)
        self.assertEqual(
            forecasts["datetime"].tolist(),
            pd.date_range(self.forecast_date, periods=24, freq="h").tolist(),
        )
        self.assertEqual(tuple(training_features.columns), FEATURE_COLUMNS)
        self.assertIn("lag_24", training_features.columns)
        self.assertNotIn("lag_168", training_features.columns)
        self.assertNotIn("weathersit", training_features.columns)
        self.assertNotIn("cnt", forecasts.columns)
        self.assertEqual(set(forecasts["model_name"]), {HIST_GRADIENT_MODEL_NAME})

    def test_target_day_and_future_actuals_cannot_change_predictions(self):
        original, _, _ = self.generate(self.data)
        changed_data = self.data.copy()
        changed_data.loc[
            changed_data["dteday"] >= self.forecast_date,
            "cnt",
        ] = 100_000
        changed, _, _ = self.generate(changed_data)

        self.assertEqual(
            original["predicted_cnt"].tolist(),
            changed["predicted_cnt"].tolist(),
        )

    def test_final_test_period_is_blocked_before_generation_and_saving(self):
        with self.assertRaisesRegex(ValueError, "protected final test period"):
            generate_hist_gradient_forecasts(
                self.data,
                [FINAL_TEST_START],
            )

        forecasts, _, _ = self.generate(self.data)
        protected = forecasts.copy()
        protected["forecast_date"] = FINAL_TEST_START
        protected["datetime"] = pd.date_range(
            FINAL_TEST_START,
            periods=24,
            freq="h",
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "protected.csv"
            with self.assertRaisesRegex(ValueError, "protected final test period"):
                save_hist_gradient_forecasts(protected, output_path)
            self.assertFalse(output_path.exists())

    def test_saved_forecasts_are_separate_and_never_overwritten(self):
        forecasts, _, _ = self.generate(self.data)
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "rolling_forecasts_hgb.csv"
            saved_path = save_hist_gradient_forecasts(forecasts, output_path)
            original_contents = saved_path.read_bytes()

            with self.assertRaises(FileExistsError):
                save_hist_gradient_forecasts(forecasts, output_path)

            self.assertEqual(saved_path.read_bytes(), original_contents)

    def test_explanation_uses_hgb_model_and_checks_predictions(self):
        forecasts, model, training_features = self.generate(self.data)
        assets = DashboardAssets(
            data=self.data,
            rolling_forecasts=forecasts,
            model_comparison=pd.DataFrame(),
            selected_rf_comparison=pd.DataFrame(),
            tuning_results=pd.DataFrame(),
            hist_gradient_evaluation=pd.DataFrame([{
                "model_name": HIST_GRADIENT_MODEL_NAME,
                "evaluation_type": "Retrospective final-test evaluation",
            }]),
        )
        chart_rows, explanation = build_daily_forecast(
            assets,
            self.forecast_date,
            HIST_GRADIENT_MODEL_NAME,
            hist_gradient=model,
            training_features=training_features,
        )

        self.assertEqual(explanation["model_name"], HIST_GRADIENT_MODEL_NAME)
        self.assertEqual(
            explanation["predicted_daily_total"],
            chart_rows["predicted_cnt"].sum(),
        )
        self.assertEqual(len(explanation["peak_hours"]), 3)
        self.assertTrue(any(
            "not causes" in warning
            for warning in explanation["reliability_warnings"]
        ))
        self.assertIn("actual_cnt", chart_rows.columns)

    def test_model_is_available_only_when_its_forecasts_exist(self):
        base_forecasts = pd.DataFrame({"model_name": list(MODEL_NAMES)})
        assets = DashboardAssets(
            data=pd.DataFrame(),
            rolling_forecasts=base_forecasts,
            model_comparison=pd.DataFrame(),
            selected_rf_comparison=pd.DataFrame(),
            tuning_results=pd.DataFrame(),
        )
        self.assertEqual(available_model_names(assets), MODEL_NAMES)

        assets.rolling_forecasts = pd.concat(
            [
                base_forecasts,
                pd.DataFrame({"model_name": [HIST_GRADIENT_MODEL_NAME]}),
            ],
            ignore_index=True,
        )
        self.assertEqual(available_model_names(assets), MODEL_NAMES)
        assets.hist_gradient_evaluation = pd.DataFrame([{
            "model_name": HIST_GRADIENT_MODEL_NAME,
        }])
        self.assertEqual(
            available_model_names(assets),
            (*MODEL_NAMES, HIST_GRADIENT_MODEL_NAME),
        )

    def test_december_evaluation_uses_one_common_sample_and_keeps_gaps(self):
        timestamps = pd.date_range(
            FINAL_TEST_START,
            FINAL_TEST_END + pd.Timedelta(hours=23),
            freq="h",
        )
        forecast_dates = timestamps.normalize()
        hgb_forecasts = pd.DataFrame({
            "datetime": timestamps,
            "forecast_date": forecast_dates,
            "model_name": HIST_GRADIENT_MODEL_NAME,
            "predicted_cnt": 200,
        })
        existing_rows = []
        for model_name in COMMON_EVALUATION_MODELS:
            predictions = pd.Series(200.0, index=range(len(timestamps)))
            if model_name == COMMON_EVALUATION_MODELS[2]:
                predictions.iloc[[2, 3]] = float("nan")
            existing_rows.append(pd.DataFrame({
                "datetime": timestamps,
                "forecast_date": forecast_dates,
                "model_name": model_name,
                "predicted_cnt": predictions.to_numpy(),
            }))
        existing_forecasts = pd.concat(existing_rows, ignore_index=True)
        actual_mask = pd.Series(True, index=range(len(timestamps)))
        actual_mask.iloc[[0, 1]] = False
        data = pd.DataFrame({
            "datetime": timestamps[actual_mask.to_numpy()],
            "dteday": forecast_dates[actual_mask.to_numpy()],
            "cnt": 100,
        })

        evaluation = evaluate_hist_gradient_forecasts(
            hgb_forecasts,
            data,
            existing_forecasts,
            runtime_seconds=1.5,
        )
        validate_hist_gradient_evaluation(
            pd.DataFrame([evaluation]),
            hgb_forecasts,
        )

        self.assertEqual(evaluation["predicted_hours"], 672)
        self.assertEqual(evaluation["available_actual_hours"], 670)
        self.assertEqual(evaluation["common_evaluation_hours"], 668)
        self.assertEqual(evaluation["MAE"], 100)
        self.assertEqual(evaluation["RMSE"], 100)
        self.assertEqual(evaluation["prediction_coverage_pct"], 100)


if __name__ == "__main__":
    unittest.main()
