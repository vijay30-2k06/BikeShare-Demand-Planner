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
- [ ] Select the Random Forest candidate and point out its feature set:
      `lag_24`, no `lag_168`.
- [ ] Explain that the historical Random Forest row (`lag_24 + lag_168`)
      remains in the comparison table with its original saved metrics.
- [ ] Clarify that the same-hour-last-week baseline still uses `lag_168` by
      definition; SARIMAX is unchanged.
- [ ] Switch to the baseline and SARIMAX; confirm their forecast curve,
      peak-hour explanation, daily explanation, and selected-day errors update.
- [ ] Choose a different date and confirm the displayed date and 24-hour
      forecast update.
- [ ] Explain that actual values are shown for retrospective comparison and
      are not forecast inputs.
- [ ] Review the three peak hours, daily comparison, reliability caveats,
      and system-wide recommendations.
- [ ] If showing a holiday anomaly, describe it as an observed prediction
      error; do not claim a cause unsupported by the data.
- [ ] Show the final comparison table and clarify that historical Random
      Forest metrics (MAE 48.04, RMSE 81.31) and candidate metrics (MAE 44.45,
      RMSE 71.32) are separate December evaluations.
- [ ] Explain that the candidate still overpredicts Christmas demand; for
      Dec 26 its total is 2,694 versus 441 actual rentals.

## Handoff reminders

- [ ] Do not overwrite or mix the original historical December predictions
      with the separate candidate forecast file during the demo.
- [ ] The dashboard provides system-wide demand only; no station-level
      recommendations or live weather forecast are available.
- [ ] Keep `README.md` and this report/checklist available for questions about
      methodology, model versions, and known limitations.
