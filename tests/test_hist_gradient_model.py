import unittest

import numpy as np
import pandas as pd

from src.hist_gradient_model import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    HIST_GRADIENT_CONFIGURATIONS,
    NUMERIC_FEATURES,
    build_hist_gradient_model,
)


class HistGradientModelTests(unittest.TestCase):
    def test_pipeline_uses_selected_rf_features_without_lag_168(self):
        model = build_hist_gradient_model(HIST_GRADIENT_CONFIGURATIONS[0])
        numeric_columns = model.named_steps["preprocessor"].transformers[0][2]
        categorical_columns = model.named_steps["preprocessor"].transformers[1][2]

        self.assertIn("lag_24", FEATURE_COLUMNS)
        self.assertNotIn("lag_168", FEATURE_COLUMNS)
        self.assertEqual(set(numeric_columns), set(NUMERIC_FEATURES))
        self.assertEqual(set(categorical_columns), set(CATEGORICAL_FEATURES))
        self.assertEqual(
            set(numeric_columns).union(categorical_columns),
            set(FEATURE_COLUMNS),
        )
        self.assertNotIn("casual", FEATURE_COLUMNS)
        self.assertNotIn("registered", FEATURE_COLUMNS)
        self.assertFalse(model.named_steps["model"].get_params()["early_stopping"])

    def test_configurations_vary_all_requested_hyperparameters(self):
        self.assertGreaterEqual(len(HIST_GRADIENT_CONFIGURATIONS), 3)
        for parameter in ("learning_rate", "max_iter", "max_leaf_nodes"):
            self.assertGreaterEqual(
                len({
                    configuration[parameter]
                    for configuration in HIST_GRADIENT_CONFIGURATIONS
                }),
                3,
            )

    def test_pipeline_fits_and_predicts_with_dense_categorical_encoding(self):
        features = pd.DataFrame({
            "yr": [0, 0, 1, 1],
            "holiday": [0, 0, 1, 0],
            "workingday": [1, 0, 0, 1],
            "hour_sin": [0.0, 0.5, 0.0, -0.5],
            "hour_cos": [1.0, 0.5, -1.0, 0.5],
            "month_sin": [0.0, 0.5, 0.0, -0.5],
            "month_cos": [1.0, 0.5, -1.0, 0.5],
            "lag_24": [10.0, 20.0, 30.0, 40.0],
            "season": [1, 2, 3, 4],
            "weekday": [0, 1, 2, 3],
        })[list(FEATURE_COLUMNS)]
        targets = np.array([12, 19, 34, 39])
        model = build_hist_gradient_model({
            "learning_rate": 0.1,
            "max_iter": 5,
            "max_leaf_nodes": 7,
        })

        model.fit(features, targets)
        predictions = model.predict(features)

        self.assertEqual(predictions.shape, (4,))
        self.assertTrue(np.isfinite(predictions).all())

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            build_hist_gradient_model({
                "learning_rate": 0,
                "max_iter": 10,
                "max_leaf_nodes": 7,
            })


if __name__ == "__main__":
    unittest.main()
