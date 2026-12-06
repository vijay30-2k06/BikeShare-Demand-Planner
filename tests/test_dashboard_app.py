import datetime
import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.modeling import (
    HISTORICAL_RF_DISPLAY_NAME,
    SELECTED_RF_DISPLAY_NAME,
)
from src.explain import RANDOM_FOREST_CANDIDATE


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class DashboardAppTests(unittest.TestCase):
    def test_model_selector_and_date_picker_update_dashboard(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.selectbox), 1)
        self.assertEqual(len(app.date_input), 1)
        comparison_frames = [
            frame.value
            for frame in app.dataframe
            if "Model" in frame.value.columns
        ]
        self.assertEqual(len(comparison_frames), 1)
        historical_row = comparison_frames[0].loc[
            comparison_frames[0]["Model"] == HISTORICAL_RF_DISPLAY_NAME
        ].iloc[0]
        self.assertEqual(
            historical_row["Selection"],
            "Original model used for December forecasts",
        )
        self.assertTrue(any(
            SELECTED_RF_DISPLAY_NAME in caption.value
            and "separate new Dec 4–31 evaluation" in caption.value
            for caption in app.get("caption")
        ))
        candidate_row = comparison_frames[0].loc[
            comparison_frames[0]["Model"] == SELECTED_RF_DISPLAY_NAME
        ].iloc[0]
        self.assertEqual(
            candidate_row["Selection"],
            "New separate candidate December evaluation",
        )

        model_selector = app.selectbox[0]
        previous_forecast = None
        previous_actual = None
        chart_labels = {
            RANDOM_FOREST_CANDIDATE: "Random Forest candidate (lag_24 only)",
            "Same-hour-last-week baseline": "Same-hour-last-week baseline",
            "SARIMAX": "SARIMAX",
        }
        for model_name in (
            RANDOM_FOREST_CANDIDATE,
            "Same-hour-last-week baseline",
            "SARIMAX",
        ):
            model_selector.select(model_name).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.subheader[0].value.startswith(model_name))
            self.assertEqual(len(app.get("plotly_chart")), 1)
            chart_spec = json.loads(app.get("plotly_chart")[0].proto.spec)
            forecast_series, actual_series = chart_spec["data"]
            self.assertIn(chart_labels[model_name], forecast_series["name"])
            self.assertIn(
                chart_labels[model_name],
                chart_spec["layout"]["title"]["text"],
            )
            if previous_forecast is not None:
                self.assertNotEqual(forecast_series["y"], previous_forecast)
                self.assertEqual(actual_series["y"], previous_actual)
            previous_forecast = forecast_series["y"]
            previous_actual = actual_series["y"]
            if model_name == RANDOM_FOREST_CANDIDATE:
                self.assertIn(
                    "lag_24, no lag_168",
                    app.subheader[0].value,
                )

        app.date_input[0].set_value(datetime.date(2012, 12, 5)).run()
        self.assertFalse(app.exception)
        self.assertIn("December 05, 2012", app.subheader[0].value)


if __name__ == "__main__":
    unittest.main()
