# Mess Demand Forecaster

Predicts how many plates a hostel mess needs for a meal, and shows it on a clean Streamlit dashboard.
Runs fully locally (Jupyter, VS Code or PyCharm). No IBM watsonx needed.

## Run it

```bash
pip install -r requirements.txt
python generate_data.py     # optional: creates a realistic SYNTHETIC data.csv (already included)
python train.py             # trains + compares models, saves model.joblib and outputs/
streamlit run app.py        # opens the dashboard in your browser
```

If you skip `train.py`, the dashboard offers a one-click "Prepare data and train model" button.

## Files

| File | What it does |
|---|---|
| `generate_data.py` | Makes ~6,050 synthetic meals (Jul 2018 to Nov 2026) with weekday, menu, exam, holiday, break, weather and noise |
| `common.py` | Loading, cleaning and feature engineering shared by training and the dashboard |
| `train.py` | Time-based split, baseline vs Linear Regression vs Random Forest vs XGBoost, tuning, metrics, saving |
| `app.py` | Dashboard: Predict, Insights, Model performance, Data |
| `model.joblib` | Created by `train.py` (about 25 MB, so it is not committed to git) |
| `outputs/` | Created by training: `metrics.csv`, `test_predictions.csv` and 3 PNG figures for your report |

## Using your real mess data

Replace `data.csv` with your own, same columns (one row per meal):

`date, meal, menu_type, exam, holiday, temp, rain, headcount` (optional: `term_break`)

- `meal`: Lunch or Dinner. `menu_type`: Regular, Special or Festival.
- `exam`, `holiday`, `rain`: 0/1 or yes/no.
- Previous-week demand and the 4-week average are calculated automatically from the dates.
- Then run `python train.py` again, or upload the CSV in the dashboard's Data tab.

The synthetic data is for building and testing. For your submission, state clearly which results come
from real collected data.

## Method (for your report)

- Split: the latest 20% of days are the test set, so the model is only tested on days after the ones it trained on.
- Tuning: random search with 5-fold time-series cross-validation. The best model is chosen on CV error, not on the test set.
- Metrics: MAE, RMSE, R², MAPE and % MAE improvement over the baseline (same weekday last week).
- Final model is refit on all data before it is saved for the dashboard.
- The 80% range shown on the dashboard comes from the 10th and 90th percentile of test errors.

## Results (synthetic data, held-out test period)

| Model | MAE (plates) | R² | MAPE |
|---|---|---|---|
| Baseline (same weekday last week) | 62.7 | 0.44 | 21.5% |
| Linear Regression | 30.8 | 0.93 | 8.5% |
| Random Forest (tuned), best by CV | 27.1 | 0.95 | 7.4% |
| XGBoost (tuned) | 26.5 | 0.95 | 7.3% |

The saved model is the one with the lowest cross-validation error (Random Forest), not the one with the
lowest test error.

## Limitations

- **Synthetic data.** The data comes from `generate_data.py`, so these results show that the pipeline
  can recover the patterns built into the generator. They are not evidence of accuracy on a real mess.
- **Break days flatter R².** Demand drops from about 500 plates in term to about 170 during breaks, and
  that big step is easy to learn. Split by period, the test errors are: in-term MAE 31.3 plates (6.1%),
  break MAE 17.1 plates (10.4%).
- **Peaks are under-predicted.** On the highest-demand days the model tends to predict lower than actual
  (see `outputs/actual_vs_predicted.png`).
- **Weather inputs.** `temp` and `rain` are same-day observed values. In real use they would come from a
  forecast, which is less accurate.
