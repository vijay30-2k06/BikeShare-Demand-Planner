import datetime
import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
MODEL_OPTIONS = (
    "Random Forest Regressor",
    "Seasonal Naive Forecast",
    "SARIMAX",
)


class DashboardAppTests(unittest.TestCase):
    def test_dashboard_hides_background_sections_and_keeps_core_guidance(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertFalse(app.exception)

        subheaders = [item.value for item in app.subheader]
        self.assertNotIn("Evaluation Information", subheaders)
        self.assertIn("Compare Forecasting Models", subheaders)
        self.assertIn("Recommended Model", subheaders)

        expander_labels = [item.label for item in app.get("expander")]
        self.assertNotIn("About This Project", expander_labels)
        self.assertNotIn("Project Limitations", expander_labels)
        self.assertIn("Forecast caveats for this selected day", expander_labels)

    def test_dashboard_has_exactly_three_models_and_common_comparison(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.selectbox), 1)
        self.assertEqual(tuple(app.selectbox[0].options), MODEL_OPTIONS)
        self.assertEqual(app.selectbox[0].value, "Random Forest Regressor")

        model_tables = [
            frame.value
            for frame in app.dataframe
            if "Model Name" in frame.value.columns
        ]
        self.assertEqual(len(model_tables), 1)
        comparison = model_tables[0]
        self.assertEqual(len(comparison), 3)
        self.assertEqual(
            set(comparison["Model Name"]),
            set(MODEL_OPTIONS),
        )
        self.assertTrue(comparison["Evaluation Samples"].eq(668).all())
        self.assertNotIn(
            "HistGradientBoosting",
            " ".join(comparison["Model Name"]),
        )
        self.assertIn("Recommended Model", [
            item.value for item in app.subheader
        ])
        self.assertIn("Random Forest Regressor", app.success[0].value)

    def test_hourly_table_and_chart_update_for_each_model(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertFalse(app.exception)
        hourly_tables = [
            frame.value
            for frame in app.dataframe
            if {"Hour", "Predicted Rentals", "Actual Rentals", "Difference", "Status"}
            .issubset(frame.value.columns)
        ]
        self.assertEqual(len(hourly_tables), 1)
        self.assertEqual(len(hourly_tables[0]), 24)
        self.assertEqual(hourly_tables[0].iloc[0]["Hour"], "12 AM")

        chart_elements = app.get("plotly_chart")
        self.assertEqual(len(chart_elements), 3)
        previous_forecast = None
        previous_actual = None
        for model_label in MODEL_OPTIONS:
            app.selectbox[0].select(model_label).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.subheader[0].value.startswith(model_label))
            chart_data = json.loads(
                app.get("plotly_chart")[0].proto.spec
            )["data"]
            predicted_values = chart_data[0]["y"]
            actual_values = chart_data[1]["y"]
            self.assertEqual(chart_data[1]["name"], "Actual rentals")
            if previous_forecast is not None:
                self.assertNotEqual(predicted_values, previous_forecast)
                self.assertEqual(actual_values, previous_actual)
            previous_forecast = predicted_values
            previous_actual = actual_values

    def test_missing_baseline_prediction_and_actual_are_not_zero_filled(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.selectbox[0].select("Seasonal Naive Forecast")
        app.date_input[0].set_value(datetime.date(2012, 12, 6)).run()
        self.assertFalse(app.exception)
        hourly = next(
            frame.value
            for frame in app.dataframe
            if {"Hour", "Status"}.issubset(frame.value.columns)
        )
        self.assertIn("Prediction unavailable", set(hourly["Status"]))
        unavailable = hourly.loc[
            hourly["Status"] == "Prediction unavailable"
        ].iloc[0]
        self.assertEqual(unavailable["Predicted Rentals"], "Not available")
        self.assertNotEqual(unavailable["Actual Rentals"], "Not available")

        app.selectbox[0].select("Random Forest Regressor")
        app.date_input[0].set_value(datetime.date(2012, 12, 24)).run()
        self.assertFalse(app.exception)
        hourly = next(
            frame.value
            for frame in app.dataframe
            if {"Hour", "Status"}.issubset(frame.value.columns)
        )
        self.assertIn("Actual unavailable", set(hourly["Status"]))
        missing_actual = hourly.loc[
            hourly["Status"] == "Actual unavailable"
        ].iloc[0]
        self.assertEqual(missing_actual["Actual Rentals"], "Not available")
        self.assertNotEqual(
            missing_actual["Predicted Rentals"],
            "Not available",
        )

    def test_date_selection_updates_the_selected_day(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertFalse(app.exception)
        app.date_input[0].set_value(datetime.date(2012, 12, 5)).run()
        self.assertFalse(app.exception)
        self.assertIn("December 05, 2012", app.subheader[0].value)
        self.assertNotIn("lag_24", app.selectbox[0].options[0])


if __name__ == "__main__":
    unittest.main()
