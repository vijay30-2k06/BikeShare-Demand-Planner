import unittest

import numpy as np
import pandas as pd

from src.explain import (
    BASELINE,
    RANDOM_FOREST,
    RANDOM_FOREST_CANDIDATE,
    RANDOM_FOREST_FEATURES,
    SARIMAX,
    explain_forecast_day,
    validate_baseline_perturbation,
)
from src.forecast import predict_baseline_day


class LinearDemandModel:
    feature_names_in_ = np.array(["lag_24", "lag_168"])

    def predict(self, features):
        return (
            0.6 * features["lag_24"].to_numpy()
            + 0.4 * features["lag_168"].to_numpy()
        )


class Lag24OnlyModel:
    feature_names_in_ = np.array([
        feature for feature in RANDOM_FOREST_FEATURES
        if feature != "lag_168"
    ])

    def __init__(self):
        self.seen_features = set()

    def predict(self, features):
        self.seen_features.update(features.columns)
        return features["lag_24"].to_numpy()


class SimpleSarimaxState:
    def get_forecast(self, steps, exog):
        predictions = (
            100
            + 50 * exog["workingday"].to_numpy()
            + 10 * exog["hour_sin"].to_numpy()
        )
        return type(
            "Forecast",
            (),
            {"predicted_mean": pd.Series(predictions, index=exog.index)}
        )()


def make_history(forecast_date):
    dates = pd.date_range(end=forecast_date - pd.Timedelta(days=1), periods=84)
    rows = []
    for day in dates:
        for hour in range(24):
            rows.append({
                "datetime": day + pd.Timedelta(hours=hour),
                "dteday": day,
                "hr": hour,
                "cnt": 80 + 10 * hour,
                "weekday": day.dayofweek,
                "workingday": int(day.dayofweek < 5),
                "holiday": 0,
            })
    return pd.DataFrame(rows)


def make_forecasts(forecast_date):
    timestamps = pd.date_range(forecast_date, periods=24, freq="h")
    rows = pd.DataFrame({
        "datetime": timestamps,
        "yr": 1,
        "holiday": 0,
        "workingday": int(forecast_date.dayofweek < 5),
        "hour_sin": np.sin(2 * np.pi * timestamps.hour / 24),
        "hour_cos": np.cos(2 * np.pi * timestamps.hour / 24),
        "month_sin": np.sin(2 * np.pi * timestamps.month / 12),
        "month_cos": np.cos(2 * np.pi * timestamps.month / 12),
        "season": 4,
        "weekday": forecast_date.dayofweek,
        "lag_24": 100 + 20 * timestamps.hour,
        "lag_168": 120 + 25 * timestamps.hour,
    })
    return rows


class ExplainabilityTests(unittest.TestCase):
    def setUp(self):
        self.forecast_date = pd.Timestamp("2012-12-04")
        self.history = make_history(self.forecast_date)
        self.features = make_forecasts(self.forecast_date)
        self.training_features = pd.DataFrame({
            "lag_24": np.arange(100, 300),
            "lag_168": np.arange(120, 320),
        })
        self.model = LinearDemandModel()

    def test_explanation_changes_with_selected_model(self):
        random_forest_rows = self.features.copy()
        random_forest_rows["predicted_cnt"] = np.rint(
            self.model.predict(random_forest_rows)
        ).astype(int)
        forest_explanation = explain_forecast_day(
            random_forest_rows,
            self.history,
            RANDOM_FOREST,
            model=self.model,
            training_features=self.training_features,
        )

        baseline_rows = self.features.copy()
        baseline_rows["predicted_cnt"] = baseline_rows["lag_168"].astype(int)
        baseline_explanation = explain_forecast_day(
            baseline_rows,
            self.history,
            BASELINE,
        )

        self.assertNotEqual(
            forest_explanation["day_summary"],
            baseline_explanation["day_summary"]
        )
        self.assertNotEqual(
            forest_explanation["peak_hours"][0]["explanation"],
            baseline_explanation["peak_hours"][0]["explanation"]
        )

    def test_random_forest_perturbations_are_model_derived(self):
        rows = self.features.copy()
        rows["predicted_cnt"] = np.rint(
            self.model.predict(rows)
        ).astype(int)
        explanation = explain_forecast_day(
            rows,
            self.history,
            RANDOM_FOREST,
            model=self.model,
            training_features=self.training_features,
        )

        effects = explanation["peak_hours"][0]["model_effects"]
        self.assertTrue(effects)
        self.assertTrue(all(effect["verified"] for effect in effects))
        self.assertTrue(any(effect["prediction_change"] != 0 for effect in effects))
        self.assertIn("not causal effects", explanation["peak_hours"][0]["explanation"])

    def test_candidate_explanations_use_only_fitted_model_features(self):
        model = Lag24OnlyModel()
        rows = self.features.copy()
        rows["predicted_cnt"] = rows["lag_24"].astype(int)
        training_features = self.features[
            list(model.feature_names_in_)
        ].copy()

        explanation = explain_forecast_day(
            rows,
            self.history,
            RANDOM_FOREST_CANDIDATE,
            model=model,
            training_features=training_features,
        )

        self.assertNotIn("lag_168", model.seen_features)
        self.assertEqual(model.seen_features, set(model.feature_names_in_))
        for peak in explanation["peak_hours"]:
            self.assertTrue(all(
                effect["feature"] == "lag_24"
                for effect in peak["model_effects"]
            ))
        self.assertFalse(any(
            "one week earlier" in warning
            for warning in explanation["reliability_warnings"]
        ))

    def test_baseline_uses_and_responds_to_week_earlier_value(self):
        result = validate_baseline_perturbation(200, change=25)
        self.assertTrue(result["verified"])
        self.assertEqual(result["prediction_change"], 25)
        self.assertFalse(result["causal"])
        original = predict_baseline_day(
            pd.DataFrame({"lag_168": [200]})
        )["predicted_cnt"].iloc[0]
        changed = predict_baseline_day(
            pd.DataFrame({"lag_168": [225]})
        )["predicted_cnt"].iloc[0]
        self.assertEqual(changed - original, 25)

    def test_sarimax_explanation_uses_model_counterfactual(self):
        rows = self.features.copy()
        exog = rows[[
            "workingday",
            "holiday",
            "hour_sin",
            "hour_cos",
            "month_sin",
            "month_cos",
        ]].copy()
        state = SimpleSarimaxState()
        predictions = state.get_forecast(24, exog).predicted_mean
        rows["predicted_cnt"] = predictions.round().astype(int)

        explanation = explain_forecast_day(
            rows,
            self.history,
            SARIMAX,
            sarimax_state=state,
            sarimax_exog=exog.set_axis(rows["datetime"]),
        )
        effects = explanation["peak_hours"][0]["model_effects"]
        self.assertTrue(effects)
        self.assertTrue(all(effect["verified"] for effect in effects))
        self.assertFalse(effects[0]["causal"])

    def test_target_day_history_is_rejected(self):
        rows = self.features.copy()
        rows["predicted_cnt"] = rows["lag_168"].astype(int)
        leaked_history = pd.concat(
            [self.history, self.history.iloc[[0]].assign(
                datetime=self.forecast_date,
                dteday=self.forecast_date
            )],
            ignore_index=True
        )
        with self.assertRaises(ValueError):
            explain_forecast_day(
                rows,
                leaked_history,
                BASELINE
            )


if __name__ == "__main__":
    unittest.main()
