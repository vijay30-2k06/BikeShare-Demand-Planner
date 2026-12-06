# Bike-Share Demand Planner — Technical Report

## Objective and method

This project forecasts hourly Capital Bikeshare rental counts (`cnt`) with a
rolling 24-hour protocol. Three approaches are compared: a Random Forest, a
same-hour-last-week baseline (`lag_168`), and seasonal SARIMAX. Calendar and
historical-demand features are derived from information available before each
forecast day. Recorded target-day weather is excluded because archived
weather forecasts are unavailable. The Streamlit app is a retrospective
viewer for saved December 2012 forecasts, not a live forecasting service.

## Historical December comparison

Metrics below belong to the **original Random Forest**, which used both
`lag_24` and `lag_168` (100 trees, max depth 15). All models were scored on
the same 668 observed timestamps from December 4–31, 2012.

| Model | MAE | RMSE | Runtime |
|---|---:|---:|---:|
| Random Forest, historical features | 48.04 | 81.31 | 2.31 s |
| Same-hour-last-week baseline | 63.06 | 110.35 | 0.32 s |
| SARIMAX `(1,1,1) × (1,1,1,24)` | 68.81 | 104.70 | 434.11 s |

The historical saved metrics and forecasts were preserved. A separate
evaluation was then authorized for the selected candidate, trained through
Dec 3 and scored on the same 668 timestamps:

| Model version | MAE | RMSE | Runtime |
|---|---:|---:|---:|
| Random Forest candidate (`lag_24`, no `lag_168`) | 44.45 | 71.32 | 1.90 s |

The candidate's results are separate; 48.04/81.31 still belong only to the
original Random Forest. In the rolling protocol, actual demand from completed
earlier test dates may supply history for later dates, but the target day's
actual demand is not a forecast input. The baseline remains same-hour-last-
week and therefore uses `lag_168` by definition; SARIMAX is unchanged.

## Feature-selection evidence

Two chronological rolling validations compared the historical Random Forest
with a candidate that removes `lag_168` while retaining `lag_24`. Both used
100 trees, max depth 15, and common observed timestamps.

| Validation dates | Version | MAE | RMSE | Morning MAE | Evening MAE |
|---|---|---:|---:|---:|---:|
| Oct 9–Nov 5 | Historical | 58.34 | 98.53 | 74.27 | 118.28 |
| Oct 9–Nov 5 | No `lag_168` | 55.76 | 90.84 | 63.81 | 111.85 |
| Nov 6–Dec 3 | Historical | 56.00 | 87.40 | 92.40 | 89.45 |
| Nov 6–Dec 3 | No `lag_168` | 49.93 | 84.78 | 80.61 | 82.09 |

Removing the previous-week lag improved all reported overall and peak-hour
errors on both windows. It also improved overall December errors in the new
separate evaluation, but it did not eliminate the Christmas-period error.

## Interpretation and limitations

The results support the baseline as a fast reference and show that the
historical Random Forest outperformed the baseline and SARIMAX on this
December sample. SARIMAX's substantially longer runtime is a practical
trade-off. December has unusual holiday-period errors; the available data
supports identifying the mismatch, but not attributing it to a specific
cause. For example, the candidate predicted 3,247 rentals on Dec 24 against
920 actual rentals (23 observed hours), and 2,694 on Dec 26 against 441
(24 hours). The dataset has no station-level detail, and no archived weather
forecasts, so neither station redistribution nor weather-based claims can be
validated here.

The December comparison is retrospective. If it informed model selection, it
is not an independent untouched estimate. Keep the original result files and
the candidate evaluation separate; do not attribute either version's metrics
to the other.
