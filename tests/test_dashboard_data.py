import unittest

import pandas as pd

from src.dashboard_data import (
    MODEL_NAMES,
    available_model_names,
    available_forecast_dates,
    build_daily_forecast,
    calculate_daily_metrics,
    load_dashboard_assets,
    train_dashboard_hist_gradient,
    train_dashboard_selected_random_forest,
)
from src.explain import RANDOM_FOREST_CANDIDATE
from src.hist_gradient_tuning import (
    FINAL_HIST_GRADIENT_MODEL_NAME,
    TUNED_HIST_GRADIENT_MODEL_NAME,
    TUNED_HIST_GRADIENT_CONFIG,
)
from src.modeling import SELECTED_RF_FEATURES


class DashboardDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_dashboard_assets()
        cls.random_forest, cls.training_features = train_dashboard_selected_random_forest(
            cls.assets
        )
        cls.hist_gradient, cls.hist_gradient_features = train_dashboard_hist_gradient(
            cls.assets
        )
        cls.final_hist_gradient, cls.final_hist_gradient_features = (
            train_dashboard_hist_gradient(
                cls.assets,
                model_name=FINAL_HIST_GRADIENT_MODEL_NAME,
            )
        )
        cls.forecast_dates = available_forecast_dates(cls.assets)

    def test_all_models_render_for_multiple_picker_dates(self):
        self.assertGreaterEqual(len(self.forecast_dates), 2)
        for forecast_date in (self.forecast_dates[0], self.forecast_dates[1]):
            for model_name in MODEL_NAMES:
                with self.subTest(date=forecast_date, model=model_name):
                    rows, explanation = build_daily_forecast(
                        self.assets,
                        forecast_date,
                        model_name,
                        random_forest=self.random_forest,
                        training_features=self.training_features,
                    )
                    self.assertEqual(len(rows), 24)
                    self.assertEqual(explanation["model_name"], model_name)
                    self.assertEqual(
                        explanation["forecast_date"],
                        pd.Timestamp(forecast_date),
                    )
                    self.assertEqual(len(explanation["peak_hours"]), 3)
                    self.assertIn("actual_cnt", rows.columns)

    def test_selected_day_metrics_use_paired_hours(self):
        rows, _ = build_daily_forecast(
            self.assets,
            self.forecast_dates[0],
            MODEL_NAMES[0],
            random_forest=self.random_forest,
            training_features=self.training_features,
        )
        mae, rmse = calculate_daily_metrics(rows)
        scored_hours = rows.dropna(subset=["predicted_cnt", "actual_cnt"])
        self.assertGreater(len(scored_hours), 0)
        self.assertIsNotNone(mae)
        self.assertIsNotNone(rmse)

    def test_date_outside_saved_forecasts_is_rejected(self):
        with self.assertRaises(ValueError):
            build_daily_forecast(
                self.assets,
                pd.Timestamp("2012-12-03"),
                MODEL_NAMES[0],
                random_forest=self.random_forest,
                training_features=self.training_features,
            )

    def test_forecast_lookup_excludes_actuals_and_comparison_is_preserved(self):
        self.assertNotIn("actual_cnt", self.assets.rolling_forecasts.columns)
        self.assertEqual(
            self.training_features.columns.tolist(),
            list(SELECTED_RF_FEATURES),
        )
        comparison = self.assets.model_comparison.set_index("model_name")
        self.assertEqual(comparison.loc["Random Forest", "MAE"], 48.04)
        self.assertEqual(
            comparison.loc["Same-hour-last-week baseline", "RMSE"],
            110.35,
        )
        self.assertEqual(comparison.loc["SARIMAX", "runtime_seconds"], 434.11)
        candidate = self.assets.selected_rf_comparison.iloc[0]
        self.assertEqual(candidate["model_name"], RANDOM_FOREST_CANDIDATE)
        self.assertEqual(candidate["evaluated_hours"], 668)

    def test_hgb_is_enabled_with_its_own_saved_predictions_and_evaluation(self):
        self.assertIn(
            TUNED_HIST_GRADIENT_MODEL_NAME,
            available_model_names(self.assets),
        )
        rows, explanation = build_daily_forecast(
            self.assets,
            self.forecast_dates[0],
            TUNED_HIST_GRADIENT_MODEL_NAME,
            hist_gradient=self.hist_gradient,
            training_features=self.hist_gradient_features,
        )

        self.assertEqual(len(rows), 24)
        self.assertEqual(
            explanation["model_name"],
            TUNED_HIST_GRADIENT_MODEL_NAME,
        )
        self.assertEqual(len(explanation["peak_hours"]), 3)
        self.assertEqual(
            int(self.assets.hist_gradient_evaluation.iloc[0]["common_evaluation_hours"]),
            668,
        )
        self.assertEqual(
            self.assets.hist_gradient_evaluation.iloc[0]["evaluation_type"],
            "Retrospective final-test evaluation",
        )

    def test_final_hgb_uses_its_separate_configuration_and_artifacts(self):
        self.assertIn(
            FINAL_HIST_GRADIENT_MODEL_NAME,
            available_model_names(self.assets),
        )
        final_row = self.final_hist_gradient.named_steps["model"]
        tuned_row = self.hist_gradient.named_steps["model"]
        self.assertEqual(final_row.learning_rate, 0.15)
        self.assertEqual(final_row.max_iter, 200)
        self.assertEqual(final_row.max_leaf_nodes, 15)
        self.assertEqual(tuned_row.learning_rate, 0.10)

        forecast_date = self.forecast_dates[0]
        final_rows, explanation = build_daily_forecast(
            self.assets,
            forecast_date,
            FINAL_HIST_GRADIENT_MODEL_NAME,
            hist_gradient=self.final_hist_gradient,
            training_features=self.final_hist_gradient_features,
        )
        tuned_rows, _ = build_daily_forecast(
            self.assets,
            forecast_date,
            TUNED_HIST_GRADIENT_MODEL_NAME,
            hist_gradient=self.hist_gradient,
            training_features=self.hist_gradient_features,
        )

        self.assertEqual(len(final_rows), 24)
        self.assertEqual(explanation["model_name"], FINAL_HIST_GRADIENT_MODEL_NAME)
        self.assertEqual(len(explanation["peak_hours"]), 3)
        self.assertFalse(
            final_rows["predicted_cnt"].equals(tuned_rows["predicted_cnt"])
        )
        self.assertEqual(
            int(self.assets.final_hist_gradient_evaluation.iloc[0][
                "common_evaluation_hours"
            ]),
            668,
        )
        self.assertEqual(
            self.assets.final_hist_gradient_evaluation.iloc[0][
                "model_configuration"
            ],
            TUNED_HIST_GRADIENT_CONFIG["name"],
        )
        self.assertTrue(
            self.assets.final_hist_gradient_comparison["evaluated_hours"]
            .eq(668)
            .all()
        )


if __name__ == "__main__":
    unittest.main()
