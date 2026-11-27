from __future__ import annotations

import datetime as dt
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (DATA_PATH, FEATURES, FRIENDLY, MODEL_PATH, OUTPUT_DIR,
                    add_lag_features, encode, load_data)

try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False

BASELINE = "Baseline (same weekday last week)"
ACCENT, TEAL, MUTED = "#4F46E5", "#14B8A6", "#94A3B8"


def score(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    nz = y > 0
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
        "MAPE": float(np.mean(np.abs((y[nz] - p[nz]) / y[nz])) * 100),
    }


def run(verbose: bool = True, n_iter: int = 15, seed: int = 42) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    OUTPUT_DIR.mkdir(exist_ok=True)

    raw = load_data(DATA_PATH)
    df = add_lag_features(raw)
    df = (df.dropna(subset=["prev_week_demand", "avg_last_4_weeks"])
            .sort_values(["date", "meal"]).reset_index(drop=True))
    if len(df) < 200:
        raise ValueError("Need at least ~200 meals (about 100 days) to train.")

    by_month = raw.groupby(raw["date"].dt.month)["temp"].median().dropna()
    temp_by_month = {int(k): float(v) for k, v in by_month.items()}
    temp_default = float(raw["temp"].median()) if raw["temp"].notna().any() else 25.0

    X = encode(df, temp_by_month, temp_default)
    y = df["headcount"].astype(float)


    days = np.sort(df["date"].unique())
    cutoff = pd.Timestamp(days[int(len(days) * 0.8) - 1])
    tr = (df["date"] <= cutoff).to_numpy()
    te = ~tr
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    log(f"Rows: {len(df):,} | train {tr.sum():,} | test {te.sum():,} | cutoff {cutoff.date()}")


    tscv = TimeSeriesSplit(n_splits=5)
    rf = RandomForestRegressor(random_state=seed, n_jobs=-1)
    rf_space = {"n_estimators": [200, 300, 400], "max_depth": [6, 8, 10, 14, None],
                "min_samples_leaf": [1, 2, 4, 8], "max_features": [0.4, 0.6, 0.8, 1.0]}
    if HAVE_XGB:
        gb_name = "XGBoost"
        gb = XGBRegressor(objective="reg:squarederror", tree_method="hist",
                          random_state=seed, n_jobs=-1)
        gb_space = {"n_estimators": [200, 300, 500, 700], "max_depth": [3, 4, 5, 6],
                    "learning_rate": [0.02, 0.04, 0.07, 0.1], "subsample": [0.7, 0.85, 1.0],
                    "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5],
                    "reg_lambda": [1, 3, 10]}
    else:
        gb_name = "Gradient Boosting"
        gb = HistGradientBoostingRegressor(random_state=seed)
        gb_space = {"max_iter": [200, 300, 500], "learning_rate": [0.03, 0.05, 0.08, 0.12],
                    "max_depth": [3, 4, 6, None], "min_samples_leaf": [10, 20, 40],
                    "l2_regularization": [0.0, 1.0, 5.0]}

    fitted, cv_mae = {}, {}

    lr = make_pipeline(StandardScaler(), LinearRegression())
    cv_mae["Linear Regression"] = float(-cross_val_score(
        lr, Xtr, ytr, cv=tscv, scoring="neg_mean_absolute_error").mean())
    fitted["Linear Regression"] = lr.fit(Xtr, ytr)
    log("Linear Regression done")

    for name, est, space in [("Random Forest (tuned)", rf, rf_space),
                             (f"{gb_name} (tuned)", gb, gb_space)]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search = RandomizedSearchCV(est, space, n_iter=n_iter, cv=tscv,
                                        scoring="neg_mean_absolute_error",
                                        random_state=seed, n_jobs=1)
            search.fit(Xtr, ytr)
        fitted[name] = search.best_estimator_
        cv_mae[name] = float(-search.best_score_)
        log(f"{name} done (CV MAE {cv_mae[name]:.1f})")

    # ---- test metrics
    base_pred = Xte["prev_week_demand"].to_numpy()
    base = score(yte, base_pred)
    rows = [{"model": BASELINE, **base, "improvement_pct": 0.0, "cv_MAE": np.nan}]
    preds = {}
    for name, m in fitted.items():
        p = np.clip(m.predict(Xte), 0, None)
        preds[name] = p
        s = score(yte, p)
        rows.append({"model": name, **s,
                     "improvement_pct": (1 - s["MAE"] / base["MAE"]) * 100,
                     "cv_MAE": cv_mae[name]})
    metrics = pd.DataFrame(rows)

    # best model is chosen on CV error, never on the test set
    best_name = min(cv_mae, key=cv_mae.get)
    best = fitted[best_name]
    log("\n" + metrics.round(2).to_string(index=False))
    log(f"\nBest by CV: {best_name}")

    # ---- 80% range from test errors, importance, test frame
    err = yte.to_numpy() - preds[best_name]
    lo, hi = (float(v) for v in np.percentile(err, [10, 90]))
    imp = permutation_importance(best, Xte, yte, scoring="neg_mean_absolute_error",
                                 n_repeats=5, random_state=seed, n_jobs=1)
    importance = dict(sorted(
        {f: float(max(v, 0)) for f, v in zip(FEATURES, imp.importances_mean)}.items(),
        key=lambda kv: kv[1], reverse=True))
    test = pd.DataFrame({"date": df.loc[te, "date"].to_numpy(), "meal": df.loc[te, "meal"].to_numpy(),
                         "actual": yte.to_numpy(), "predicted": preds[best_name]})

    # ---- refit best on ALL data for the dashboard
    final = clone(best).fit(X, y)

    bundle = {
        "model": final, "model_name": best_name, "metrics": metrics.to_dict("records"),
        "interval": (lo, hi), "importance": importance, "test": test,
        "temp_by_month": temp_by_month, "temp_default": temp_default,
        "cutoff": str(cutoff.date()), "rows_train": int(tr.sum()), "rows_test": int(te.sum()),
        "data_start": str(raw["date"].min().date()), "data_end": str(raw["date"].max().date()),
        "trained_at": dt.datetime.now().strftime("%d %b %Y, %H:%M"),
    }
    joblib.dump(bundle, MODEL_PATH)
    metrics.round(3).to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    _figures(metrics, test, importance, best_name)
    log(f"\nSaved {MODEL_PATH.name} and outputs/")
    return bundle


def _figures(metrics, test, importance, best_name) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    order = metrics.sort_values("MAE", ascending=False)
    cols = [MUTED if m.startswith("Baseline") else ACCENT if m == best_name else "#A5B4FC"
            for m in order["model"]]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh([m.split(" (")[0] if not m.startswith("Baseline") else "Baseline" for m in order["model"]],
            order["MAE"], color=cols)
    for i, v in enumerate(order["MAE"]):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center")
    ax.set_xlabel("MAE (plates), lower is better")
    ax.set_title("Model comparison on held-out days")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "model_comparison.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    t = test[test["meal"] == "Lunch"].sort_values("date")
    ax.plot(t["date"], t["actual"], color=TEAL, lw=1.6, label="Actual")
    ax.plot(t["date"], t["predicted"], color=ACCENT, lw=1.3, label="Predicted")
    ax.set_title("Lunch: actual vs predicted (test period)"); ax.set_ylabel("Plates"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=160); plt.close(fig)

    top = list(importance.items())[:8][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh([FRIENDLY.get(k, k) for k, _ in top], [v for _, v in top], color=ACCENT)
    ax.set_xlabel("Extra error if scrambled (plates)"); ax.set_title("Top drivers of demand")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    if not DATA_PATH.exists():
        import generate_data
        generate_data.generate().to_csv(DATA_PATH, index=False)
    run()
