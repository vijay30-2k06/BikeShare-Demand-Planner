# Controlled Random Forest Validation Experiment

All configurations use chronological rolling validation before December 4, 2012. No December 4–31 forecast or final-test result was used for tuning or selection.

## Validation window: 2012-10-09 to 2012-11-05

| Configuration | Scored hours | Coverage | MAE | RMSE | Bias | Morning MAE | Evening MAE | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Selected RF + 24h mean | 636 | 100.0% | 53.11 | 86.86 | -18.69 | 65.82 | 111.52 | 2.93 s |
| Selected RF + 24h/48h means | 636 | 100.0% | 55.18 | 90.27 | -20.00 | 75.40 | 113.17 | 3.04 s |
| Selected RF + 48h mean | 636 | 100.0% | 55.41 | 90.70 | -19.92 | 73.72 | 112.79 | 2.94 s |
| Selected RF + 24h/48h/72h means | 636 | 100.0% | 55.64 | 91.24 | -17.22 | 72.95 | 113.17 | 3.20 s |
| Selected Random Forest reference | 636 | 100.0% | 55.76 | 90.84 | -15.28 | 63.81 | 111.85 | 2.73 s |
| Selected RF + 24h mean and trend | 636 | 100.0% | 56.40 | 93.01 | -19.57 | 77.68 | 115.91 | 3.18 s |
| Selected RF + 72h mean | 636 | 100.0% | 57.08 | 93.51 | -16.66 | 69.96 | 118.69 | 2.84 s |
| Historical Random Forest | 636 | 100.0% | 58.34 | 98.53 | -15.79 | 74.27 | 118.28 | 3.05 s |
## Validation window: 2012-11-06 to 2012-12-03

| Configuration | Scored hours | Coverage | MAE | RMSE | Bias | Morning MAE | Evening MAE | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Selected RF + 24h mean and trend | 670 | 100.0% | 47.58 | 76.30 | 4.60 | 84.15 | 77.13 | 3.34 s |
| Selected RF + 48h mean | 670 | 100.0% | 48.27 | 77.99 | 8.35 | 81.13 | 78.41 | 2.93 s |
| Selected RF + 72h mean | 670 | 100.0% | 49.02 | 77.70 | 7.38 | 84.23 | 79.71 | 2.94 s |
| Selected RF + 24h/48h means | 670 | 100.0% | 49.43 | 79.78 | 8.25 | 83.56 | 81.46 | 3.09 s |
| Selected RF + 24h/48h/72h means | 670 | 100.0% | 49.83 | 78.82 | 6.08 | 83.95 | 81.54 | 3.26 s |
| Selected Random Forest reference | 670 | 100.0% | 49.93 | 84.78 | 13.13 | 80.61 | 82.09 | 2.77 s |
| Selected RF + 24h mean | 670 | 100.0% | 51.55 | 83.73 | 11.67 | 85.79 | 87.25 | 2.95 s |
| Historical Random Forest | 670 | 100.0% | 56.00 | 87.40 | -0.37 | 92.40 | 89.45 | 3.05 s |

## Robustness Segments

| Window | Configuration | Segment | Observed hours | MAE | RMSE | Bias | Over | Under |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean | Evening peak | 108 | 111.52 | 154.23 | -37.72 | 42 | 66 |
| 2012-10-09 to 2012-11-05 | Selected Random Forest reference | Evening peak | 108 | 111.85 | 158.17 | -29.85 | 43 | 65 |
| 2012-10-09 to 2012-11-05 | Selected RF + 48h mean | Evening peak | 108 | 112.79 | 159.75 | -34.44 | 41 | 66 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h means | Evening peak | 108 | 113.17 | 158.81 | -36.72 | 43 | 64 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h/72h means | Evening peak | 108 | 113.17 | 159.19 | -25.19 | 44 | 64 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean and trend | Evening peak | 108 | 115.91 | 163.22 | -37.54 | 41 | 67 |
| 2012-10-09 to 2012-11-05 | Historical Random Forest | Evening peak | 108 | 118.28 | 173.66 | -21.57 | 43 | 65 |
| 2012-10-09 to 2012-11-05 | Selected RF + 72h mean | Evening peak | 108 | 118.69 | 166.23 | -22.06 | 41 | 67 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean | Low-demand days | 132 | 63.48 | 97.97 | 32.67 | 86 | 46 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h means | Low-demand days | 132 | 66.55 | 100.47 | 35.29 | 90 | 41 |
| 2012-10-09 to 2012-11-05 | Selected RF + 48h mean | Low-demand days | 132 | 67.08 | 100.84 | 37.77 | 92 | 40 |
| 2012-10-09 to 2012-11-05 | Selected Random Forest reference | Low-demand days | 132 | 67.42 | 107.47 | 40.95 | 88 | 41 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean and trend | Low-demand days | 132 | 68.85 | 103.78 | 36.88 | 88 | 43 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h/72h means | Low-demand days | 132 | 74.67 | 114.86 | 44.58 | 91 | 41 |
| 2012-10-09 to 2012-11-05 | Selected RF + 72h mean | Low-demand days | 132 | 75.61 | 118.57 | 51.65 | 92 | 40 |
| 2012-10-09 to 2012-11-05 | Historical Random Forest | Low-demand days | 132 | 85.11 | 145.28 | 34.06 | 83 | 47 |
| 2012-10-09 to 2012-11-05 | Selected Random Forest reference | Morning peak | 78 | 63.81 | 87.65 | -28.73 | 23 | 53 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean | Morning peak | 78 | 65.82 | 95.39 | -41.69 | 19 | 59 |
| 2012-10-09 to 2012-11-05 | Selected RF + 72h mean | Morning peak | 78 | 69.96 | 98.34 | -42.68 | 21 | 57 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h/72h means | Morning peak | 78 | 72.95 | 104.95 | -46.49 | 19 | 59 |
| 2012-10-09 to 2012-11-05 | Selected RF + 48h mean | Morning peak | 78 | 73.72 | 104.22 | -46.38 | 19 | 58 |
| 2012-10-09 to 2012-11-05 | Historical Random Forest | Morning peak | 78 | 74.27 | 117.07 | -41.53 | 23 | 55 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h means | Morning peak | 78 | 75.40 | 108.46 | -47.91 | 21 | 57 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean and trend | Morning peak | 78 | 77.68 | 114.47 | -47.65 | 22 | 55 |
| 2012-10-09 to 2012-11-05 | Selected RF + 48h mean | Weekday (Saturday) | 96 | 44.84 | 68.74 | -8.30 | 41 | 52 |
| 2012-10-09 to 2012-11-05 | Selected RF + 72h mean | Weekday (Saturday) | 96 | 45.40 | 71.94 | -10.96 | 43 | 52 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h means | Weekday (Saturday) | 96 | 50.05 | 78.98 | -21.07 | 38 | 55 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean and trend | Weekday (Saturday) | 96 | 50.05 | 81.10 | -15.95 | 42 | 51 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean | Weekday (Saturday) | 96 | 50.14 | 81.07 | -31.93 | 34 | 60 |
| 2012-10-09 to 2012-11-05 | Selected Random Forest reference | Weekday (Saturday) | 96 | 50.20 | 78.86 | -21.86 | 36 | 59 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h/72h means | Weekday (Saturday) | 96 | 50.32 | 81.17 | -18.20 | 42 | 52 |
| 2012-10-09 to 2012-11-05 | Historical Random Forest | Weekday (Saturday) | 96 | 59.45 | 85.10 | -14.22 | 41 | 54 |
| 2012-10-09 to 2012-11-05 | Historical Random Forest | Weekday (Sunday) | 96 | 59.04 | 87.59 | -20.71 | 40 | 55 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean | Weekday (Sunday) | 96 | 62.94 | 89.32 | -23.71 | 41 | 53 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h/72h means | Weekday (Sunday) | 96 | 64.69 | 91.94 | -15.58 | 41 | 52 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h means | Weekday (Sunday) | 96 | 64.88 | 92.54 | -18.71 | 45 | 49 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean and trend | Weekday (Sunday) | 96 | 65.69 | 92.95 | -16.96 | 42 | 51 |
| 2012-10-09 to 2012-11-05 | Selected RF + 72h mean | Weekday (Sunday) | 96 | 69.66 | 102.45 | -16.86 | 43 | 52 |
| 2012-10-09 to 2012-11-05 | Selected Random Forest reference | Weekday (Sunday) | 96 | 70.18 | 106.37 | -28.97 | 38 | 54 |
| 2012-10-09 to 2012-11-05 | Selected RF + 48h mean | Weekday (Sunday) | 96 | 71.03 | 101.88 | -22.53 | 43 | 51 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean | Weekday (Weekday) | 444 | 51.62 | 87.52 | -14.75 | 203 | 230 |
| 2012-10-09 to 2012-11-05 | Selected Random Forest reference | Weekday (Weekday) | 444 | 53.84 | 89.61 | -10.90 | 197 | 234 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h means | Weekday (Weekday) | 444 | 54.19 | 92.04 | -20.05 | 189 | 248 |
| 2012-10-09 to 2012-11-05 | Selected RF + 48h mean | Weekday (Weekday) | 444 | 54.31 | 92.29 | -21.87 | 177 | 256 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h/48h/72h means | Weekday (Weekday) | 444 | 54.84 | 93.13 | -17.37 | 188 | 248 |
| 2012-10-09 to 2012-11-05 | Selected RF + 24h mean and trend | Weekday (Weekday) | 444 | 55.77 | 95.40 | -20.92 | 195 | 242 |
| 2012-10-09 to 2012-11-05 | Selected RF + 72h mean | Weekday (Weekday) | 444 | 56.89 | 95.58 | -17.84 | 173 | 262 |
| 2012-10-09 to 2012-11-05 | Historical Random Forest | Weekday (Weekday) | 444 | 57.95 | 103.35 | -15.06 | 188 | 245 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean and trend | Evening peak | 112 | 77.13 | 100.67 | 6.79 | 62 | 50 |
| 2012-11-06 to 2012-12-03 | Selected RF + 48h mean | Evening peak | 112 | 78.41 | 105.94 | 12.66 | 60 | 52 |
| 2012-11-06 to 2012-12-03 | Selected RF + 72h mean | Evening peak | 112 | 79.71 | 104.10 | 9.08 | 60 | 51 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h means | Evening peak | 112 | 81.46 | 107.98 | 16.17 | 62 | 50 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h/72h means | Evening peak | 112 | 81.54 | 106.09 | 8.34 | 62 | 50 |
| 2012-11-06 to 2012-12-03 | Selected Random Forest reference | Evening peak | 112 | 82.09 | 106.82 | 12.59 | 61 | 51 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean | Evening peak | 112 | 87.25 | 110.42 | 15.95 | 63 | 49 |
| 2012-11-06 to 2012-12-03 | Historical Random Forest | Evening peak | 112 | 89.45 | 112.82 | -12.12 | 46 | 64 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean and trend | Low-demand days | 168 | 64.23 | 97.14 | 47.14 | 137 | 30 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h/72h means | Low-demand days | 168 | 67.71 | 101.80 | 52.07 | 138 | 30 |
| 2012-11-06 to 2012-12-03 | Selected RF + 48h mean | Low-demand days | 168 | 68.86 | 104.55 | 54.01 | 138 | 28 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h means | Low-demand days | 168 | 68.92 | 103.98 | 53.18 | 140 | 27 |
| 2012-11-06 to 2012-12-03 | Selected RF + 72h mean | Low-demand days | 168 | 70.64 | 106.75 | 56.60 | 138 | 27 |
| 2012-11-06 to 2012-12-03 | Historical Random Forest | Low-demand days | 168 | 78.14 | 115.12 | 56.23 | 128 | 37 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean | Low-demand days | 168 | 78.34 | 117.87 | 63.65 | 144 | 24 |
| 2012-11-06 to 2012-12-03 | Selected Random Forest reference | Low-demand days | 168 | 79.64 | 124.38 | 68.36 | 137 | 28 |
| 2012-11-06 to 2012-12-03 | Selected Random Forest reference | Morning peak | 84 | 80.61 | 121.80 | 25.44 | 52 | 31 |
| 2012-11-06 to 2012-12-03 | Selected RF + 48h mean | Morning peak | 84 | 81.13 | 123.62 | 16.27 | 52 | 32 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h means | Morning peak | 84 | 83.56 | 125.35 | 13.65 | 49 | 35 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h/72h means | Morning peak | 84 | 83.95 | 125.46 | 10.10 | 45 | 39 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean and trend | Morning peak | 84 | 84.15 | 124.62 | 9.92 | 50 | 34 |
| 2012-11-06 to 2012-12-03 | Selected RF + 72h mean | Morning peak | 84 | 84.23 | 124.07 | 9.13 | 46 | 37 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean | Morning peak | 84 | 85.79 | 121.10 | 21.12 | 50 | 34 |
| 2012-11-06 to 2012-12-03 | Historical Random Forest | Morning peak | 84 | 92.40 | 129.19 | 11.17 | 41 | 43 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h/72h means | Weekday (Saturday) | 96 | 40.26 | 62.05 | 6.51 | 59 | 37 |
| 2012-11-06 to 2012-12-03 | Selected RF + 48h mean | Weekday (Saturday) | 96 | 42.36 | 66.10 | 11.82 | 61 | 33 |
| 2012-11-06 to 2012-12-03 | Selected RF + 72h mean | Weekday (Saturday) | 96 | 42.84 | 64.59 | 20.55 | 65 | 30 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean and trend | Weekday (Saturday) | 96 | 43.71 | 65.20 | 8.77 | 63 | 31 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h means | Weekday (Saturday) | 96 | 44.25 | 70.13 | 11.19 | 64 | 32 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean | Weekday (Saturday) | 96 | 62.55 | 107.85 | 32.16 | 69 | 27 |
| 2012-11-06 to 2012-12-03 | Selected Random Forest reference | Weekday (Saturday) | 96 | 68.38 | 117.91 | 34.88 | 69 | 27 |
| 2012-11-06 to 2012-12-03 | Historical Random Forest | Weekday (Saturday) | 96 | 70.71 | 110.94 | 3.67 | 48 | 45 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean and trend | Weekday (Sunday) | 96 | 31.40 | 48.88 | -0.71 | 53 | 42 |
| 2012-11-06 to 2012-12-03 | Selected RF + 48h mean | Weekday (Sunday) | 96 | 33.86 | 49.66 | 6.80 | 56 | 39 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h means | Weekday (Sunday) | 96 | 35.38 | 54.69 | 4.73 | 54 | 40 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean | Weekday (Sunday) | 96 | 35.40 | 58.47 | 1.23 | 55 | 41 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h/72h means | Weekday (Sunday) | 96 | 37.33 | 57.22 | 5.44 | 53 | 43 |
| 2012-11-06 to 2012-12-03 | Selected RF + 72h mean | Weekday (Sunday) | 96 | 38.14 | 56.70 | 9.57 | 59 | 35 |
| 2012-11-06 to 2012-12-03 | Selected Random Forest reference | Weekday (Sunday) | 96 | 38.66 | 69.16 | -5.36 | 50 | 43 |
| 2012-11-06 to 2012-12-03 | Historical Random Forest | Weekday (Sunday) | 96 | 48.12 | 71.58 | 1.10 | 52 | 43 |
| 2012-11-06 to 2012-12-03 | Selected Random Forest reference | Weekday (Weekday) | 478 | 48.49 | 79.51 | 12.48 | 281 | 183 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean and trend | Weekday (Weekday) | 478 | 51.61 | 82.62 | 4.83 | 267 | 203 |
| 2012-11-06 to 2012-12-03 | Selected RF + 48h mean | Weekday (Weekday) | 478 | 52.35 | 84.57 | 7.97 | 260 | 208 |
| 2012-11-06 to 2012-12-03 | Selected RF + 72h mean | Weekday (Weekday) | 478 | 52.44 | 83.54 | 4.29 | 247 | 220 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h mean | Weekday (Weekday) | 478 | 52.59 | 82.49 | 9.65 | 280 | 188 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h means | Weekday (Weekday) | 478 | 53.29 | 85.63 | 8.37 | 269 | 201 |
| 2012-11-06 to 2012-12-03 | Selected RF + 24h/48h/72h means | Weekday (Weekday) | 478 | 54.26 | 85.31 | 6.12 | 265 | 208 |
| 2012-11-06 to 2012-12-03 | Historical Random Forest | Weekday (Weekday) | 478 | 54.63 | 84.89 | -1.47 | 218 | 247 |

## Findings

### Reference versus candidate summary

| Window | Reference MAE | Reference RMSE | 48h mean MAE | 48h mean RMSE | 24h mean and trend MAE | 24h mean and trend RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 2012-10-09 to 2012-11-05 | 55.76 | 90.84 | 55.41 | 90.70 | 56.40 | 93.01 |
| 2012-11-06 to 2012-12-03 | 49.93 | 84.78 | 48.27 | 77.99 | 47.58 | 76.30 |

**Result:** the 48-hour mean improved both the overall MAE and RMSE in the first window (55.76→55.41 MAE; 90.84→90.70 RMSE) and in the second window (49.93→48.27 MAE; 84.78→77.99 RMSE). It improved low-demand MAE and RMSE in both windows, but it worsened normal weekday MAE in the second window (48.49→52.35) and morning-peak MAE in the first window (63.81→73.72). It also showed mixed weekend results.

The 24-hour mean plus 48-hour trend was strong in the second window (47.58 MAE and 76.30 RMSE), but it materially worsened the first window (56.40 MAE and 93.01 RMSE versus 55.76 and 90.84). It should not be selected because consistency across both earlier periods is not demonstrated.

The 24-hour mean improved the first window (53.11 MAE and 86.86 RMSE) but was worse than the reference in second-window MAE (51.55 versus 49.93), although it improved second-window RMSE (83.73 versus 84.78).

**Recommendation:** do not implement immediately. The 48-hour mean is worth a follow-up experiment that adds weekday/weekend calibration or a change-sensitive trend, but only with new earlier validation windows. The current lag24-only reference remains the safer retained candidate unless the follow-up repeats the 48-hour mean's two-window improvement without the normal-day and peak-hour regressions.

The experiment is intentionally limited to earlier validation windows and does not use December 4–31 for candidate selection.

The controlled candidates retain the existing selected Random Forest base features (`lag_24`, calendar, hour, and seasonal features) and add only origin-available rolling demand means or a recent trend.

Holiday features were not included because prior saved validation evidence showed they worsened MAE and RMSE.

No model, saved December forecast, or dashboard artifact was changed.
