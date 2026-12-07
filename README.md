# Bike-Share Demand Planner with Explainable Forecasts

An hourly bike-rental demand forecasting project using the Capital Bikeshare
dataset. It compares three forecasting approaches and provides a Streamlit
dashboard for inspecting saved, retrospective December 2012 forecasts and
their explanations.

## Contents

- [A. Project Title](#bike-share-demand-planner-with-explainable-forecasts)
- [B. Project Overview](#b-project-overview)
- [C. Objectives](#c-objectives)
- [D. Dataset](#d-dataset)
- [E. Data Preprocessing](#e-data-preprocessing)
- [F. Feature Engineering](#f-feature-engineering)
- [G. Three Main Forecasting Models](#g-three-main-forecasting-models)
- [H. Model Evaluation](#h-model-evaluation)
- [I. Additional Experiments](#i-additional-experiments)
- [J. Explainability](#j-explainability)
- [K. Dashboard](#k-dashboard)
- [L. Technology Stack](#l-technology-stack)
- [M. Project Structure](#m-project-structure)
- [N. Installation and Execution](#n-installation-and-execution)
- [O. Limitations](#o-limitations)
- [P. Future Improvements](#p-future-improvements)

## B. Project Overview

Bike-share demand forecasting estimates how many bicycles will be rented in
each hour. Hourly estimates can help an operator anticipate busy periods and
plan system-wide capacity and redistribution work.

This project predicts a full 24-hour day from information available before
that day. It compares a weekly seasonal baseline, a feature-based Random
Forest, and SARIMAX. The dashboard displays historical predictions alongside
observed rentals and explains daily totals and the highest predicted hours.
The explanations describe model behavior; they do not prove why real demand
changed.

The app is a retrospective viewer for saved evaluation dates, not a live
forecast service.

## C. Objectives

- Forecast hourly bicycle rental demand.
- Compare three distinct forecasting approaches.
- Identify the three highest predicted demand hours.
- Evaluate prediction error, runtime, and coverage.
- Explain forecasts in accessible language and show system-wide operational
  recommendations.

## D. Dataset

The project uses the [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), which
contains Capital Bikeshare data from Washington, D.C.

| File | Local contents |
|---|---|
| `data/hour.csv` | 17,379 hourly records; 17 columns |
| `data/day.csv` | 731 daily records; 16 columns |
| `data/Readme.txt` | Bundled dataset description and citation |

Both data files cover January 1, 2011 through December 31, 2012. The hourly
file has no null cells or duplicate rows, but it does not contain every
possible hourly timestamp: 165 timestamps are absent, and 76 dates have fewer
than 24 hourly records. Missing timestamps are not equivalent to observed
zero-rental hours.

The UCI landing page currently reports 17,389 dataset instances, while the
`hour.csv` included here contains 17,379 rows. Counts in this README are
computed from the checked-in files.

### Important columns

| Column | Meaning |
|---|---|
| `cnt` | Total rentals; the hourly or daily forecasting target |
| `dteday` | Calendar date |
| `hr` | Hour of day, 0–23; present in `hour.csv` only |
| `season` | Categorical season code |
| `yr` | Year indicator: 0 for 2011, 1 for 2012 |
| `mnth` | Month, 1–12 |
| `weekday` | Encoded day of the week |
| `holiday` | Holiday indicator |
| `workingday` | Indicator for a workday that is neither weekend nor holiday |
| `weathersit` | Encoded weather category, from clear/cloudy to heavier precipitation conditions |
| `temp`, `atemp` | Normalized temperature and feels-like temperature |
| `hum`, `windspeed` | Normalized humidity and wind speed |
| `casual`, `registered` | Rental counts by user type; their sum equals `cnt` |
| `instant` | Record identifier |

The UCI page describes season codes as 1 = winter, 2 = spring, 3 = summer,
and 4 = fall; the bundled `data/Readme.txt` contains a conflicting season
legend. The forecasting models treat `season` as a category, not as an
ordered numeric scale.

The UCI dataset page specifies a **CC BY 4.0** license, which permits sharing
and adaptation with attribution. The CSV files are already included in this
repository. If redistributing them, retain attribution to the dataset and
cite its source:

> Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning
> Repository. https://doi.org/10.24432/C5W894
>
> Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble
> detectors and background knowledge. *Progress in Artificial Intelligence*.
> https://doi.org/10.1007/s13748-013-0040-3

## E. Data Preprocessing

The forecasting and dashboard preparation code:

1. Parses `dteday`, combines it with `hr` to form an hourly timestamp, and
   sorts rows chronologically.
2. Uses `cnt` as the target. It excludes `instant` as an identifier and
   excludes `casual` and `registered` from model inputs because
   `casual + registered = cnt`, which would leak the target.
3. Leaves absent hourly records absent. It does not create synthetic zero
   rentals or fill missing actual demand.
4. Builds lag values by exact timestamp lookup. If the required past
   timestamp is absent, that lag is unavailable. The Random Forest pipeline
   median-imputes missing numeric input features; the weekly baseline leaves
   a missing lag prediction unavailable. SARIMAX is given a regular hourly
   series with missing target observations left as missing.
5. Uses a chronological split. The saved final evaluation covers the last
   28 dates, December 4–31, 2012; model fitting and feature selection use
   data from before December 4.

Target-day actual rentals are used for retrospective scoring and display,
not as inputs to that day's forecast. In the rolling evaluation, observations
from a completed day can be used as history for a later forecast day.

Although the dataset contains recorded weather, these models do not use
target-day weather as a forecast input. The project has no archived weather
forecasts for each historical forecast origin; using the observed weather
from the target day would provide information that would not have been
available when making that forecast.

## F. Feature Engineering

The hourly data is timestamped, and hour/month are also represented
cyclically using sine and cosine so values near the end and start of a cycle
remain close. Exact historical demand lookups create `lag_24` (same hour on
the previous day) and `lag_168` (same hour one week earlier).

| Approach/configuration | Features or inputs |
|---|---|
| Seasonal Naive Forecast | `lag_168` only |
| Historical Random Forest | `yr`, `holiday`, `workingday`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `lag_24`, `lag_168`, plus categorical `season` and `weekday` |
| Selected Random Forest | Same calendar and cyclic features, `lag_24`, categorical `season` and `weekday`; excludes `lag_168` |
| SARIMAX | Historical hourly rental series plus calendar exogenous variables: `holiday`, `workingday`, cyclic hour, and cyclic month |
| Exploratory HistGradientBoosting | Selected Random Forest feature set, including `lag_24` and excluding `lag_168` |

The Random Forest uses a median imputer for numeric inputs and one-hot
encoding for categorical inputs. The HistGradientBoosting pipeline uses
median imputation for numeric inputs and most-frequent imputation plus
one-hot encoding for categorical inputs. Recorded weather features are not
used by any of these configurations.

## G. Three Main Forecasting Models

The official dashboard selector and its official comparison contain exactly
these three models.

### 1. Seasonal Naive Forecast

This baseline predicts each hour using rentals at the same hour one week
earlier (`lag_168`). It is a simple reference for how well a repeating weekly
pattern works. It does not fit a machine-learning model. If the corresponding
historical timestamp is missing, that baseline prediction remains
unavailable.

### 2. Random Forest Regressor

A Random Forest averages predictions from many decision trees. Different
trees learn different splits of the input features, allowing the model to
represent nonlinear relationships between calendar information, time of
day, and recent demand.

The selected dashboard candidate uses **100 trees**, `max_depth=15`,
`random_state=42`, and all available CPU cores. It uses `lag_24` but
**excludes `lag_168`**. Its categorical inputs are `season` and `weekday`.
The original historical Random Forest used both `lag_24` and `lag_168`; its
results are documented separately below.

### 3. SARIMAX

SARIMAX is a classical statistical time-series model. It models the
historical rental series with autoregressive, differencing, and moving-average
terms, plus an hourly seasonal component and known calendar inputs.

The saved December configuration is `order=(1, 1, 1)` and
`seasonal_order=(1, 1, 1, 24)`, with `enforce_stationarity=False`,
`enforce_invertibility=False`, and a maximum of 50 optimizer iterations.
Calendar exogenous inputs are holiday, working-day, cyclic-hour, and
cyclic-month features. The model is fitted through December 3, 2012, then
forecasts one 24-hour day at a time. After each day's forecast, that
completed day's actual observations are appended to the time-series state
without refitting, so only past demand is available to the following day.

## H. Model Evaluation

- **MAE (Mean Absolute Error):** the average absolute difference between a
  prediction and actual rentals. Lower is better.
- **RMSE (Root Mean Squared Error):** the square root of the average squared
  error; it penalizes large misses more strongly. Lower is better.
- **Runtime:** elapsed time recorded for the saved evaluation. It depends on
  hardware and the steps included in each model's timing; the baseline does
  not have a model-fitting step.
- **Evaluation coverage:** how many of the 672 possible hours have an
  observed actual value and predictions available for every model.

All three official models are compared on the same **668 timestamps** from
December 4–31, 2012 (668 / 672 possible hours, or 99.4%). Scoring each model
on the same timestamps makes the comparison fair despite missing historical
observations.

| Official model | MAE | RMSE | Runtime | Evaluation samples |
|---|---:|---:|---:|---:|
| Random Forest Regressor (selected `lag_24` candidate) | 44.45 | 71.32 | 1.90 s | 668 |
| Seasonal Naive Forecast | 63.06 | 110.35 | 0.32 s | 668 |
| SARIMAX | 68.81 | 104.70 | 434.11 s | 668 |

The selected Random Forest has the lowest MAE and RMSE of these three saved
December evaluations. SARIMAX is substantially slower in this recorded run.
Runtime values are not hardware-independent benchmarks.

These are **retrospective December test-period results**, not live forecasting
results. The saved predictions were produced one day at a time, with prior
completed actual days available as history. The December period has also been
examined in subsequent analyses, so it must not be presented as an untouched
test set for new model selection.

## I. Additional Experiments

These experiments are separate from the official three-model dashboard
comparison. Validation-period results below are pre-December results and must
not be confused with the December evaluation table above.

### Random Forest feature and configuration experiments

The historical Random Forest used `lag_24` and `lag_168`; the selected
candidate retains `lag_24` and removes `lag_168`. The model tuning script
compared 50 trees/depth 10, 100 trees/depth 15, and 200 trees/depth 20 on a
chronological validation period ending December 3. The 100-tree,
depth-15 configuration had the lowest saved MAE and RMSE in that comparison.

The lag ablation was evaluated on two earlier rolling validation windows:

| Validation period | Historical RF MAE / RMSE | RF without `lag_168` MAE / RMSE |
|---|---:|---:|
| Oct 9–Nov 5, 2012 | 58.34 / 98.53 | 55.76 / 90.84 |
| Nov 6–Dec 3, 2012 | 56.00 / 87.40 | 49.93 / 84.78 |

Additional experiments tested rolling means over 24, 48, and 72 completed
hours and a recent-demand trend. A 48-hour mean improved overall MAE and RMSE
in both saved validation windows, but some normal-weekday and peak-hour
segments regressed. The feature was not promoted; the lag-24-only Random
Forest remains the selected candidate.

A separate holiday-context validation worsened MAE and RMSE on its saved
validation sample, so holiday-derived features were not added to the selected
Random Forest.

### Exploratory HistGradientBoosting results

HistGradientBoosting experiments vary learning rate, iteration count, and
maximum leaf nodes, using chronological validation periods. HGB is **not** a
fourth official dashboard model. Separate saved December evaluations include:

| Exploratory configuration | December MAE | December RMSE | Runtime |
|---|---:|---:|---:|
| `learning_rate=0.10`, `max_iter=200`, `max_leaf_nodes=31` | 43.08 | 72.12 | 1.38 s |
| `learning_rate=0.10`, `max_iter=200`, `max_leaf_nodes=15` | 40.99 | 68.02 | 1.41 s |
| `learning_rate=0.15`, `max_iter=200`, `max_leaf_nodes=15` | 42.90 | 70.54 | 1.15 s |

These are separate retrospective final-period evaluations and are not part of
the official three-model selector or comparison. They must not be substituted
for earlier validation results.

### SARIMAX validation experiments

Saved validation results for November 6–December 3, 2012 (670 observed hours)
compare the existing configuration with weekday indicators and a
configuration without seasonal differencing:

| Validation configuration | MAE | RMSE | Runtime |
|---|---:|---:|---:|
| Current SARIMAX `(1,1,1) × (1,1,1,24)` | 77.80 | 115.13 | 269.89 s |
| Current SARIMAX plus weekday indicators | 78.01 | 115.43 | 347.70 s |
| SARIMAX without seasonal differencing | 83.51 | 123.08 | 167.31 s |

These are validation results, not December test results. A separate
four-configuration SARIMAX experiment script is present, but its dedicated
result and report files are not present; no outcomes are claimed for that
experiment.

### Saved experiment files

The corresponding reports and CSVs are in `results/`, including
`model_tuning_results.csv`, `feature_experiment_results.csv`,
`final_feature_validation.csv`, `controlled_rf_validation_report.md`,
`holiday_validation_results.csv`, the `hist_gradient_*` files, and
`sarimax_validation_results.csv`.

## J. Explainability

The app implements the following explanations:

- **Daily comparison:** compares the predicted daily total with a median of
  recent, complete days of a comparable weekday/workday type. It uses up to
  eight recent matching days from an 84-day lookback; holiday type is used
  when enough matches are available.
- **Top three peaks:** lists the hours with the highest predicted demand and
  explains each according to the selected model.
- **Random Forest:** for active recent-demand lag features, changes one
  input at a time to its training-data median and reports how the model's
  prediction changes. The selected Random Forest only uses `lag_24`.
- **Seasonal Naive Forecast:** traces each prediction to the same-hour
  observation one week earlier.
- **SARIMAX:** describes its seasonal time-series forecast, calendar inputs,
  and relevant past same-hour observations. It does not display additive
  feature contributions.
- **Operational recommendations:** identify system-wide capacity needs
  around predicted peaks and advise monitoring demand as the day progresses.

Feature perturbations describe model sensitivity, not causal effects. They
are not proof that a calendar feature or historical count caused demand.
The dashboard also reports data and unusual-history caveats where available.
It does not provide confidence intervals or station-level explanations.

## K. Dashboard

Run the app locally, then:

1. Choose a forecast date in the saved December 4–31, 2012 evaluation period.
2. Select Random Forest Regressor, Seasonal Naive Forecast, or SARIMAX.
3. Review predicted and actual daily rentals and the selected-day MAE and
   RMSE.
4. Explore the 24-hour predicted-versus-actual chart and hourly details
   table. Missing values are shown as unavailable, not zero.
5. Read the daily comparable-day explanation, model-specific explanation,
   top three predicted peaks, and operational recommendations.
6. Compare the three official models on their common evaluation timestamps.

The dashboard presents saved retrospective forecasts and actuals for
evaluation; it does not make live forecasts or predict dates beyond the saved
period.

## L. Technology Stack

| Technology | Use |
|---|---|
| Python | Application, forecasting, analysis, and tests |
| Pandas, NumPy | Data preparation, feature construction, and metrics |
| scikit-learn | Random Forest, HistGradientBoosting, preprocessing pipelines, and evaluation metrics |
| statsmodels | SARIMAX time-series model |
| Streamlit | Interactive dashboard |
| Plotly | Dashboard charts and error-analysis chart output |
| Python `unittest` and Streamlit `AppTest` | Automated tests |

`joblib` is required transitively by scikit-learn but is not directly
imported by the project source. Matplotlib is not a project dependency.

## M. Project Structure

The tree below lists the project files, excluding the Git directory, virtual
environment, and generated Python/test caches.

```text
.
├── .gitignore
├── README.md
├── app.py
├── requirements.txt
├── data/
│   ├── Readme.txt
│   ├── day.csv
│   └── hour.csv
├── docs/
│   ├── DEMO_CHECKLIST.md
│   └── TECHNICAL_REPORT.md
├── results/
│   ├── controlled_rf_validation_report.md
│   ├── controlled_rf_validation_results.csv
│   ├── controlled_rf_validation_segments.csv
│   ├── december20_30_analysis_report.md
│   ├── december20_30_calendar_evidence.csv
│   ├── december20_30_daily_errors.csv
│   ├── december20_30_hourly_errors.csv
│   ├── december20_30_model_comparison.csv
│   ├── december20_30_peak_errors.csv
│   ├── error_analysis.csv
│   ├── error_analysis_charts.html
│   ├── error_analysis_hourly.csv
│   ├── error_analysis_peak_periods.csv
│   ├── error_analysis_segments.csv
│   ├── feature_experiment_results.csv
│   ├── final_feature_validation.csv
│   ├── hist_gradient_december_evaluation.csv
│   ├── hist_gradient_december_evaluation_hgb_lr015_iter200_leaves15.csv
│   ├── hist_gradient_december_evaluation_tuned.csv
│   ├── hist_gradient_experiment_results.csv
│   ├── hist_gradient_tuning_results.csv
│   ├── hist_gradient_tuning_round2_results.csv
│   ├── holiday_validation_results.csv
│   ├── model_comparison.csv
│   ├── model_comparison_hgb_lr015_iter200_leaves15.csv
│   ├── model_comparison_selected_rf.csv
│   ├── model_tuning_results.csv
│   ├── rolling_forecasts.csv
│   ├── rolling_forecasts_hgb.csv
│   ├── rolling_forecasts_hgb_lr015_iter200_leaves15.csv
│   ├── rolling_forecasts_hgb_tuned.csv
│   ├── rolling_forecasts_selected_rf.csv
│   └── sarimax_validation_results.csv
├── src/
│   ├── controlled_rf_validation.py
│   ├── dashboard_data.py
│   ├── december20_30_analysis.py
│   ├── error_analysis.py
│   ├── explain.py
│   ├── feature_experiment.py
│   ├── final_feature_validation.py
│   ├── forecast.py
│   ├── hist_gradient_dashboard.py
│   ├── hist_gradient_explain.py
│   ├── hist_gradient_model.py
│   ├── hist_gradient_tuning.py
│   ├── hist_gradient_validation.py
│   ├── holiday_validation.py
│   ├── load_data.py
│   ├── modeling.py
│   ├── sarimax_accuracy_experiment.py
│   ├── sarimax_validation.py
│   └── selected_rf_evaluation.py
└── tests/
    ├── test_dashboard_app.py
    ├── test_dashboard_data.py
    ├── test_error_analysis.py
    ├── test_explain.py
    ├── test_feature_experiment.py
    ├── test_final_feature_validation.py
    ├── test_hist_gradient_dashboard.py
    ├── test_hist_gradient_model.py
    ├── test_hist_gradient_tuning.py
    ├── test_hist_gradient_validation.py
    ├── test_holiday_validation.py
    └── test_selected_rf_evaluation.py
```

- `data/` contains the UCI hourly and daily CSVs and their bundled description.
- `src/` contains preprocessing, forecasting, explainability, dashboard-data
  helpers, and separate validation/experiment scripts.
- `results/` contains saved forecast, evaluation, and experiment outputs.
- `tests/` contains the `unittest` suite, including dashboard tests.
- `docs/` contains a demo checklist and a technical report.

## N. Installation and Execution

The dataset files are included; no download step is required. Once the project
files have been uploaded to
`vijay30-2k06/BikeShare-Demand-Planner`, clone the repository with:

In Windows PowerShell:

```powershell
git clone https://github.com/vijay30-2k06/BikeShare-Demand-Planner.git
Set-Location .\BikeShare-Demand-Planner

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Stop the app with **Ctrl+C**. To run
the tests from the activated environment:

```powershell
python -m unittest discover -s tests -v
```

The tested environment for this project used Python 3.11.8. The requirements
file does not pin dependency versions or declare a supported Python range.

**Do not run `src/load_data.py` just to launch the dashboard.** It is a
training/evaluation script that writes saved result CSVs and can overwrite
historical outputs. The dashboard reads existing forecast/evaluation files.
When the Random Forest is selected, it also fits that model in memory on the
pre-evaluation training data to verify saved predictions and produce
explanations; the fitted model is cached by Streamlit. Normal dashboard use
does not regenerate the December forecasts or evaluation files.

## O. Limitations

- The dashboard covers only the retrospective December 4–31, 2012 period.
- The hourly dataset has missing timestamps; some lag values or actual
  observations are therefore unavailable.
- The dataset and app provide no station-level rental counts or inventory,
  so recommendations are system-wide.
- Historical observed weather is present in the dataset, but future weather
  is not used without a forecast source available at the forecast origin.
- Sudden demand changes, holidays, and other unusual conditions can produce
  large errors. Model explanations do not establish the causes of those
  errors.
- The saved SARIMAX evaluation has much higher runtime than the Random
  Forest and seasonal baseline in the recorded environment.
- No live data feed, deployment setup, confidence intervals, or uncertainty
  calibration is implemented.

## P. Future Improvements

The following are ideas for future work, not implemented features:

- Integrate weather forecasts that are archived or available at forecast
  time, then validate them without using observed future weather.
- Forecast demand at station level if station-level trip and inventory data
  becomes available.
- Add calibrated uncertainty estimates and prediction intervals.
- Improve robustness to sudden demand shifts and unusual calendar periods,
  evaluated on chronological validation data.
- Integrate a live data pipeline and deploy the app only after operational
  and forecast-time input requirements are defined.
