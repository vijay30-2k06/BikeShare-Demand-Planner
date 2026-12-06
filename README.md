# Bike-Share Demand Planner

An hourly bike-rental forecasting project built from the Capital Bikeshare
dataset. It compares three forecasting approaches, explains historical
forecasts, and provides a Streamlit dashboard for exploring the saved
December 2012 evaluation.

## Project objective

Forecast the number of bike rentals for each hour of a day using only
information available before that day. The dashboard is a historical
evaluation viewer, not a live forecast service. Its selectable dates are
limited to December 4–31, 2012, for which the project has saved rolling
forecasts.

## Dataset and preprocessing

The source files are `data/hour.csv` (hourly records) and `data/day.csv`
(daily records), with the dataset documentation in `data/Readme.txt`. The
hourly data covers 2011–2012. The target is `cnt`, the number of rentals in
an hour.

Preprocessing builds timestamps from the date and hour, sorts observations
chronologically, derives cyclic hour/month encodings, and creates historical
demand lags. Calendar fields include season, weekday, holiday, and working
day. Missing hourly observations are retained as missing rather than filled
with target-day actuals.

Recorded weather observations are not used by the current models. The
dataset does not provide archived weather forecasts tied to each historical
forecast origin, so using the target day's observed weather as an input would
not represent a deployable forecast and could leak future information.

## Forecasting approaches

All forecasts follow a rolling 24-hour protocol: the model predicts an entire
day using information from before that day. In later forecast days, completed
prior days may contribute to historical demand features; the target day's
actual demand is never used as an input.

1. **Random Forest** — hourly demand regression using calendar features and
   historical demand lags.
2. **Same-hour-last-week baseline** — uses demand at the matching hour one
   week earlier (`lag_168`).
3. **SARIMAX** — seasonal time-series model. The historical comparison used
   order `(1, 1, 1)` and seasonal order `(1, 1, 1, 24)`.

### Random Forest model versions

These are different model versions and their results must not be conflated:

| Version | Features | Purpose |
|---|---|---|
| Historical December model | `lag_24` and `lag_168`, plus calendar features; 100 trees, max depth 15 | Generates the saved December predictions and historical comparison metrics |
| Selected candidate | `lag_24` retained; `lag_168` removed; 100 trees, max depth 15 | Used by the dashboard Random Forest option; its December evaluation is saved separately |

`build_random_forest()` retains the historical feature default for
reproducibility. `build_selected_random_forest()` explicitly builds the
selected candidate. The dashboard uses the candidate for its Random Forest
forecast and keeps the original historical results as a separately labeled
comparison row. The same-hour-last-week baseline still uses `lag_168` by
definition; SARIMAX is unchanged and uses a 24-hour seasonal period.

## Model comparison and validation

The saved final comparison covers 668 common observed hourly timestamps from
December 4–31, 2012:

| Historical model | MAE | RMSE | Runtime (seconds) |
|---|---:|---:|---:|
| Random Forest (`lag_24` + `lag_168`) | 48.04 | 81.31 | 2.31 |
| Same-hour-last-week baseline | 63.06 | 110.35 | 0.32 |
| SARIMAX | 68.81 | 104.70 | 434.11 |

The first Random Forest row is the original saved model. The candidate row is
a new, separate evaluation; it does not overwrite or inherit the historical
model's metrics. All four models were scored on the same 668 observed hourly
timestamps:

| Model version | MAE | RMSE | Runtime (seconds) |
|---|---:|---:|---:|
| Random Forest candidate (`lag_24`, no `lag_168`) | 44.45 | 71.32 | 1.90 |

Candidate training ended Dec 3, 2012. Its rolling forecasts use only
information available before each target day; actuals from completed earlier
test days can serve as lag history for later days. The target day's actuals
are used only for scoring/display. These candidate December scores are new
test-period evidence and must remain distinct from the original historical
results.

The candidate was compared with the historical Random Forest on two
chronological validation windows:

| Validation window | Model | MAE | RMSE | Morning peak MAE | Evening peak MAE |
|---|---|---:|---:|---:|---:|
| Oct 9–Nov 5, 2012 | Historical | 58.34 | 98.53 | 74.27 | 118.28 |
| Oct 9–Nov 5, 2012 | Without `lag_168` | 55.76 | 90.84 | 63.81 | 111.85 |
| Nov 6–Dec 3, 2012 | Historical | 56.00 | 87.40 | 92.40 | 89.45 |
| Nov 6–Dec 3, 2012 | Without `lag_168` | 49.93 | 84.78 | 80.61 | 82.09 |

Both experiments used 100 trees and depth 15, with paired observed
timestamps. The candidate improved each listed error metric in both windows,
which motivated the separate December evaluation above.

The December comparison is a retrospective evaluation. If its scores were
used to select the historical model, they should not be presented as an
independent, untouched estimate of generalization performance.

## Explainability and limitations

`src/explain.py` creates model-specific daily and peak-hour explanations:

- Random Forest explanations use the fitted model's input features and
  prediction perturbations. Feature effects are not causal claims.
- Baseline explanations describe the same-hour-last-week reference.
- SARIMAX explanations describe its time-series forecast behavior.

The dashboard distinguishes predicted from actual values, reports selected
day errors, explains the top three predicted hours, and displays caveats about
missing history or unusual lags. Actual demand is displayed for retrospective
comparison only. The data has no station-level inventory or demand, so the
operational suggestions are system-wide and cannot specify stations.

The December holiday period contains unusually low actual demand on some
dates, including Christmas week. Large errors around those dates are a known
limitation; the model explanations do not establish the cause. The dashboard
shows saved evaluation forecasts and does not provide live weather, station
availability, or future dates.

The candidate Random Forest also overpredicts Christmas-period demand,
although it differs from the original version. For example, on Dec 26 the
candidate predicted 2,694 rentals over 24 hours while actual demand was 441.
Do not treat the feature change as a holiday-error fix.

## Install and run

From PowerShell in the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. The virtual environment does not need
to be activated when using its Python executable directly.

Run tests and compilation checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q app.py src tests
```

**Do not run `src/load_data.py` for a dashboard demo.** It is a historical
training/evaluation script that writes result CSVs, including the saved
rolling forecasts and comparison. Rebuilding those files is outside the
dashboard workflow and can overwrite the preserved historical results.

To intentionally regenerate only the candidate Random Forest evaluation,
run:

```powershell
.\.venv\Scripts\python.exe -m src.selected_rf_evaluation
```

This writes `results/rolling_forecasts_selected_rf.csv` and
`results/model_comparison_selected_rf.csv`; it does not change the original
December result files.

## Project structure

```text
.
├── app.py
├── README.md
├── requirements.txt
├── data/
│   ├── Readme.txt
│   ├── day.csv
│   └── hour.csv
├── docs/
│   ├── DEMO_CHECKLIST.md
│   └── TECHNICAL_REPORT.md
├── results/
│   ├── error_analysis*.csv
│   ├── error_analysis_charts.html
│   ├── feature_experiment_results.csv
│   ├── final_feature_validation.csv
│   ├── holiday_validation_results.csv
│   ├── model_comparison.csv
│   ├── model_comparison_selected_rf.csv
│   ├── model_tuning_results.csv
│   ├── rolling_forecasts.csv
│   ├── rolling_forecasts_selected_rf.csv
│   └── sarimax_validation_results.csv
├── src/
│   ├── dashboard_data.py
│   ├── error_analysis.py
│   ├── explain.py
│   ├── feature_experiment.py
│   ├── final_feature_validation.py
│   ├── forecast.py
│   ├── holiday_validation.py
│   ├── load_data.py
│   ├── modeling.py
│   ├── sarimax_validation.py
│   └── selected_rf_evaluation.py
└── tests/
    ├── test_dashboard_app.py
    ├── test_dashboard_data.py
    ├── test_error_analysis.py
    ├── test_explain.py
    ├── test_feature_experiment.py
    ├── test_final_feature_validation.py
    ├── test_holiday_validation.py
    └── test_selected_rf_evaluation.py
```
