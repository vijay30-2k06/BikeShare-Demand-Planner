import unittest

import pandas as pd

from src.holiday_validation import add_holiday_context_features


class HolidayContextFeatureTests(unittest.TestCase):
    def test_calendar_flags_identify_days_adjacent_to_known_holidays(self):
        calendar = pd.Series(
            [0, 0, 1, 0, 0],
            index=pd.date_range("2011-12-23", periods=5, freq="D"),
        )
        rows = pd.DataFrame({
            "dteday": pd.date_range("2011-12-24", periods=3, freq="D"),
            "cnt": [1000, 750, 1300],
        })

        result = add_holiday_context_features(rows, calendar)

        self.assertEqual(
            result["day_before_holiday"].tolist(),
            [1, 0, 0],
        )
        self.assertEqual(
            result["day_after_holiday"].tolist(),
            [0, 0, 1],
        )
        self.assertEqual(result["cnt"].tolist(), rows["cnt"].tolist())

    def test_missing_known_calendar_date_is_reported(self):
        calendar = pd.Series(
            [0, 1],
            index=pd.to_datetime(["2011-12-24", "2011-12-25"]),
        )
        rows = pd.DataFrame({"dteday": [pd.Timestamp("2011-12-25")]})

        with self.assertRaisesRegex(ValueError, "Holiday calendar is missing"):
            add_holiday_context_features(rows, calendar)


if __name__ == "__main__":
    unittest.main()
