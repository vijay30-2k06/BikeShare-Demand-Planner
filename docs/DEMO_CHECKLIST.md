# Demo Checklist

## Before the demo

- [ ] Confirm `data/hour.csv` and the saved files in `results/` are present.
- [ ] Install requirements in a project virtual environment.
- [ ] Run `python -m unittest discover -s tests -v`.
- [ ] Run `python -m compileall -q app.py src tests`.
- [ ] Start with `python -m streamlit run app.py` and open the local URL.
- [ ] Do not run `src/load_data.py`; it can rewrite historical result CSVs.

## Walkthrough

- [ ] Show the date picker is limited to dates with saved forecasts:
      December 4–31, 2012.
- [ ] Confirm the model selector contains only Random Forest Regressor,
      Seasonal Naive Forecast, and SARIMAX.
- [ ] Point out the four daily summary cards, additional RMSE and coverage
      measures, and the complete 24-hour prediction table.
- [ ] Show the actual-versus-predicted chart and explain that actual demand
      is used only for retrospective comparison and scoring.
- [ ] Clarify that the same-hour-last-week baseline still uses `lag_168` by
      definition; SARIMAX is unchanged.
- [ ] Switch among all three models; confirm the chart, hourly table,
      explanations, and selected-day metrics update.
- [ ] Choose a different date and confirm the date, 24-hour values, peak
      hours, and actual comparison update.
- [ ] Review the comparable-day reference, top three peaks, caveats, and
      system-wide recommendations.
- [ ] If showing a holiday anomaly, describe it as an observed prediction
      error; do not claim a cause unsupported by the data.
- [ ] Show the three-model comparison table and MAE/RMSE charts, all based on
      the same 668 common timestamps.
- [ ] Explain how the recommended model is selected from saved evaluation
      results: MAE first, RMSE second, and runtime as a supporting tie-breaker.
- [ ] Explain that the candidate still overpredicts Christmas demand; for
      Dec 26 its total is 2,694 versus 441 actual rentals.

## Handoff reminders

- [ ] Do not overwrite or regenerate saved forecast files during the demo.
- [ ] The dashboard provides system-wide demand only; no station-level
      recommendations or live weather forecast are available.
- [ ] Keep `README.md` and this report/checklist available for questions about
      methodology, model versions, and known limitations.
