# December 20–30, 2012 Forecast Error Analysis

This report uses only saved forecasts and observed data for the requested December 20–30, 2012 window. Metrics use common timestamps with both a prediction and an actual observation.

## Period Comparison

| Model | Observed hours | Coverage | MAE | RMSE | Bias | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 262 | 100.0% | 66.56 | 109.46 | 60.18 | 2.31 s |
| SARIMAX | 262 | 100.0% | 76.37 | 113.28 | 64.93 | 434.11 s |
| Same-hour-last-week baseline | 262 | 100.0% | 98.58 | 156.66 | 94.10 | 0.32 s |

Common observed timestamps: **262**.

## Largest Daily Errors

| Model | Largest-error date | Actual | Predicted | Absolute error | Percentage error | MAE | RMSE | Direction |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Random Forest | 2012-12-26 | 441 | 3,724 | 3,283 | 744.4% | 136.79 | 185.93 | Overpredicted |
| Same-hour-last-week baseline | 2012-12-26 | 441 | 5,267 | 4,826 | 1094.3% | 201.08 | 264.65 | Overpredicted |
| SARIMAX | 2012-12-29 | 1,341 | 4,443 | 3,118 | 232.5% | 129.92 | 162.06 | Overpredicted |

### Daily Error Detail

| Date | Actual | Model | Predicted | Absolute error | Percentage error | MAE | RMSE | Bias | Direction |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| 2012-12-20 | 4,128 | Random Forest | 5,093 | 1,043 | 25.3% | 43.46 | 75.18 | 40.21 | Overpredicted |
| 2012-12-20 | 4,128 | SARIMAX | 5,285 | 1,575 | 38.2% | 65.62 | 87.13 | 48.21 | Overpredicted |
| 2012-12-20 | 4,128 | Same-hour-last-week baseline | 5,532 | 1,442 | 34.9% | 60.08 | 89.68 | 58.50 | Overpredicted |
| 2012-12-21 | 3,623 | Random Forest | 4,726 | 1,127 | 31.1% | 46.96 | 70.33 | 45.96 | Overpredicted |
| 2012-12-21 | 3,623 | SARIMAX | 3,549 | 758 | 20.9% | 31.58 | 47.58 | -3.08 | Underpredicted |
| 2012-12-21 | 3,623 | Same-hour-last-week baseline | 5,611 | 1,988 | 54.9% | 82.83 | 108.74 | 82.83 | Overpredicted |
| 2012-12-22 | 1,749 | Random Forest | 3,782 | 2,033 | 116.2% | 84.71 | 109.31 | 84.71 | Overpredicted |
| 2012-12-22 | 1,749 | SARIMAX | 4,337 | 2,760 | 157.8% | 115.00 | 161.03 | 107.83 | Overpredicted |
| 2012-12-22 | 1,749 | Same-hour-last-week baseline | 5,047 | 3,306 | 189.0% | 137.75 | 170.12 | 137.42 | Overpredicted |
| 2012-12-23 | 1,787 | Random Forest | 2,596 | 841 | 47.1% | 35.04 | 46.82 | 33.71 | Overpredicted |
| 2012-12-23 | 1,787 | SARIMAX | 3,604 | 1,949 | 109.1% | 81.21 | 115.21 | 75.71 | Overpredicted |
| 2012-12-23 | 1,787 | Same-hour-last-week baseline | 3,786 | 2,005 | 112.2% | 83.54 | 108.60 | 83.29 | Overpredicted |
| 2012-12-24 | 920 | Random Forest | 3,957 | 3,037 | 330.1% | 132.04 | 191.08 | 132.04 | Overpredicted |
| 2012-12-24 | 920 | SARIMAX | 2,972 | 2,176 | 236.5% | 94.61 | 133.41 | 89.22 | Overpredicted |
| 2012-12-24 | 920 | Same-hour-last-week baseline | 4,580 | 3,660 | 397.8% | 159.13 | 224.69 | 159.13 | Overpredicted |
| 2012-12-25 | 1,013 | Random Forest | 3,044 | 2,031 | 200.5% | 88.30 | 131.60 | 88.30 | Overpredicted |
| 2012-12-25 | 1,013 | SARIMAX | 3,055 | 2,132 | 210.5% | 92.70 | 126.72 | 88.78 | Overpredicted |
| 2012-12-25 | 1,013 | Same-hour-last-week baseline | 5,552 | 4,539 | 448.1% | 197.35 | 261.48 | 197.35 | Overpredicted |
| 2012-12-26 | 441 | Random Forest | 3,724 | 3,283 | 744.4% | 136.79 | 185.93 | 136.79 | Overpredicted |
| 2012-12-26 | 441 | SARIMAX | 3,084 | 2,731 | 619.3% | 113.79 | 147.14 | 110.12 | Overpredicted |
| 2012-12-26 | 441 | Same-hour-last-week baseline | 5,267 | 4,826 | 1094.3% | 201.08 | 264.65 | 201.08 | Overpredicted |
| 2012-12-27 | 2,114 | Random Forest | 3,273 | 1,349 | 63.8% | 56.21 | 84.36 | 48.29 | Overpredicted |
| 2012-12-27 | 2,114 | SARIMAX | 2,566 | 622 | 29.4% | 25.92 | 33.96 | 18.83 | Overpredicted |
| 2012-12-27 | 2,114 | Same-hour-last-week baseline | 4,128 | 2,242 | 106.1% | 93.42 | 133.01 | 83.92 | Overpredicted |
| 2012-12-28 | 3,095 | Random Forest | 2,927 | 706 | 22.8% | 29.42 | 40.76 | -7.00 | Underpredicted |
| 2012-12-28 | 3,095 | SARIMAX | 3,309 | 824 | 26.6% | 34.33 | 48.44 | 8.92 | Overpredicted |
| 2012-12-28 | 3,095 | Same-hour-last-week baseline | 3,623 | 766 | 24.7% | 31.92 | 57.78 | 22.00 | Overpredicted |
| 2012-12-29 | 1,341 | Random Forest | 2,986 | 1,645 | 122.7% | 68.54 | 103.29 | 68.54 | Overpredicted |
| 2012-12-29 | 1,341 | SARIMAX | 4,443 | 3,118 | 232.5% | 129.92 | 162.06 | 129.25 | Overpredicted |
| 2012-12-29 | 1,341 | Same-hour-last-week baseline | 1,749 | 634 | 47.3% | 26.42 | 42.37 | 17.00 | Overpredicted |
| 2012-12-30 | 1,796 | Random Forest | 1,665 | 345 | 19.2% | 14.38 | 21.51 | -5.46 | Underpredicted |
| 2012-12-30 | 1,796 | SARIMAX | 2,815 | 1,365 | 76.0% | 56.88 | 84.74 | 42.46 | Overpredicted |
| 2012-12-30 | 1,796 | Same-hour-last-week baseline | 1,787 | 419 | 23.3% | 17.46 | 23.27 | -0.38 | Underpredicted |

## Hourly and Peak-Hour Findings

### Random Forest

| Largest-MAE hour | MAE | RMSE | Bias | Consistent direction (>=80% of dates) |
|---:|---:|---:|---:|---|
| 08:00 | 185.91 | 256.63 | 185.91 | Overpredicted (100.0% same-sign) |
| 18:00 | 150.55 | 196.19 | 148.18 | Overpredicted (81.8% same-sign) |
| 17:00 | 149.64 | 199.54 | 149.27 | Overpredicted (90.9% same-sign) |
| 09:00 | 109.09 | 136.12 | 108.36 | Overpredicted (90.9% same-sign) |
| 19:00 | 104.45 | 137.19 | 89.55 | Mixed (72.7% same-sign) |

### Same-hour-last-week baseline

| Largest-MAE hour | MAE | RMSE | Bias | Consistent direction (>=80% of dates) |
|---:|---:|---:|---:|---|
| 08:00 | 259.27 | 352.87 | 256.55 | Overpredicted (90.9% same-sign) |
| 17:00 | 225.55 | 294.27 | 223.18 | Overpredicted (81.8% same-sign) |
| 18:00 | 205.82 | 280.48 | 194.91 | Overpredicted (81.8% same-sign) |
| 16:00 | 163.55 | 194.68 | 163.55 | Overpredicted (90.9% same-sign) |
| 19:00 | 153.73 | 195.53 | 139.00 | Overpredicted (81.8% same-sign) |

### SARIMAX

| Largest-MAE hour | MAE | RMSE | Bias | Consistent direction (>=80% of dates) |
|---:|---:|---:|---:|---|
| 17:00 | 217.45 | 239.49 | 217.45 | Overpredicted (100.0% same-sign) |
| 08:00 | 207.91 | 241.49 | 190.64 | Overpredicted (81.8% same-sign) |
| 18:00 | 199.00 | 212.49 | 199.00 | Overpredicted (100.0% same-sign) |
| 19:00 | 137.00 | 147.70 | 137.00 | Overpredicted (100.0% same-sign) |
| 16:00 | 122.64 | 145.73 | 122.64 | Overpredicted (100.0% same-sign) |

### Peak Period Summary

| Period | Model | Observed hours | MAE | RMSE | Bias |
|---|---|---:|---:|---:|---:|
| Evening peak (16:00-19:00) | Random Forest | 44 | 124.14 | 167.22 | 118.82 |
| Evening peak (16:00-19:00) | SARIMAX | 44 | 169.02 | 190.76 | 169.02 |
| Evening peak (16:00-19:00) | Same-hour-last-week baseline | 44 | 187.16 | 245.66 | 180.16 |
| Morning peak (07:00-09:00) | Random Forest | 33 | 123.15 | 179.71 | 122.24 |
| Morning peak (07:00-09:00) | SARIMAX | 33 | 134.55 | 168.35 | 119.39 |
| Morning peak (07:00-09:00) | Same-hour-last-week baseline | 33 | 174.55 | 249.95 | 172.55 |
| Other hours | Random Forest | 185 | 42.78 | 67.51 | 35.16 |
| Other hours | SARIMAX | 185 | 43.96 | 66.82 | 30.46 |
| Other hours | Same-hour-last-week baseline | 185 | 63.96 | 96.23 | 59.64 |

## Calendar and Demand Evidence

| Date | Observed hours | Actual | Day type | Holiday | Weather (mean) | Mean temperature |
|---|---:|---:|---|---:|---:|---:|
| 2012-12-20 | 24 | 4,128 | Thursday (Weekday) | 0 | 2.08 | 0.330 |
| 2012-12-21 | 24 | 3,623 | Friday (Weekday) | 0 | 1.92 | 0.327 |
| 2012-12-22 | 24 | 1,749 | Saturday (Weekend) | 0 | 1.00 | 0.266 |
| 2012-12-23 | 24 | 1,787 | Sunday (Weekend) | 0 | 1.00 | 0.246 |
| 2012-12-24 | 23 | 920 | Monday (Weekday) | 0 | 2.04 | 0.231 |
| 2012-12-25 | 23 | 1,013 | Tuesday (Holiday) | 1 | 1.78 | 0.291 |
| 2012-12-26 | 24 | 441 | Wednesday (Weekday) | 0 | 2.62 | 0.243 |
| 2012-12-27 | 24 | 2,114 | Thursday (Weekday) | 0 | 1.67 | 0.254 |
| 2012-12-28 | 24 | 3,095 | Friday (Weekday) | 0 | 1.71 | 0.253 |
| 2012-12-29 | 24 | 1,341 | Saturday (Weekend) | 0 | 2.04 | 0.253 |
| 2012-12-30 | 24 | 1,796 | Sunday (Weekend) | 0 | 1.33 | 0.256 |

Evidence notes:

- December 24 has 23 observed hours; hour 04:00 is missing. December 25 has 23 observed hours; hour 03:00 is missing. Hourly scores exclude those missing observations.
- December 22–26 contains unusually low actual demand, including 441 rentals on December 26.
- Christmas Day is the only holiday in this window.
- The data contains no missing target-day weather fields, but it also does not provide archived weather forecasts available at forecast origin. These observations are descriptive and are not proof that weather caused the forecast misses.

## Evidence-Supported Interpretation

The main supported findings are a sharp drop in actual demand from December 20–26 and persistent positive model bias: the models generally predict more than the observed rentals. The baseline uses the previous week's same-hour demand, so it carries the late-November/early-December level into this period. Calendar fields identify the holiday and weekend dates but do not establish causality.

## Improvements Worth Earlier-Period Testing

1. Remove `lag_168` from the Random Forest while retaining `lag_24`. Earlier validation improved MAE and RMSE in both Oct 9–Nov 5 and Nov 6–Dec 3.
2. Test recent-demand aggregates or an explicit short-run trend feature against earlier rolling windows. Existing historical-mean and hour-weekday feature tests did not improve the Nov 6–Dec 3 window.
3. Do not add holiday context yet. Its saved 12-day validation worsened MAE and RMSE, and it worsened the Christmas subwindow.
4. Do not tune against December 20–30. It is a final test window.

## Validation Evidence Already Saved

| Holiday validation row | MAE | RMSE | Bias |
|---|---:|---:|---:|
| All validation days — Current Random Forest | 42.20 | 61.13 | 18.59 |
| All validation days — Random Forest with holiday context | 43.36 | 62.98 | 19.28 |
| All validation days — Same-hour-last-week baseline | 61.48 | 89.05 | 33.94 |
| Christmas window (Dec 24-28) — Current Random Forest | 52.60 | 70.65 | 41.97 |
| Christmas window (Dec 24-28) — Random Forest with holiday context | 54.87 | 73.96 | 43.50 |
| Christmas window (Dec 24-28) — Same-hour-last-week baseline | 80.28 | 109.17 | 72.06 |

| Earlier validation configuration | MAE | RMSE | Morning peak MAE | Evening peak MAE |
|---|---:|---:|---:|---:|
| Current Random Forest | 58.34 | 98.53 | 74.27 | 118.28 |
| Random Forest without lag_168 | 55.76 | 90.84 | 63.81 | 111.85 |

### Nov 6–Dec 3 Feature Experiments

| Configuration | MAE | RMSE | Morning peak MAE | Evening peak MAE |
|---|---:|---:|---:|---:|
| Current Random Forest | 56.00 | 87.40 | 92.40 | 89.45 |
| Without previous-day same-hour lag | 64.92 | 100.79 | 99.77 | 107.13 |
| Without previous-week same-hour lag | 49.93 | 84.78 | 80.61 | 82.09 |
| With rolling historical averages | 55.74 | 86.42 | 91.01 | 89.74 |
| With hour-weekday interaction | 56.32 | 87.65 | 90.62 | 90.25 |
| Rolling averages and hour-weekday interaction | 55.92 | 86.22 | 88.07 | 89.38 |

No production model or forecast file was changed.
