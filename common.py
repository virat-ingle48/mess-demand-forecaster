from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data.csv"
MODEL_PATH = BASE / "model.joblib"
OUTPUT_DIR = BASE / "outputs"

MEALS = ["Lunch", "Dinner"]
MENUS = ["Regular", "Special", "Festival"]
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


REQUIRED = ["date", "meal", "menu_type", "exam", "holiday", "temp", "rain", "headcount"]

FEATURES = (
    [
        "temp", "rain", "exam", "holiday", "term_break", "day_before_holiday",
        "prev_week_holiday", "break_change", "is_weekend", "is_dinner",
        "menu_special", "menu_festival", "month_sin", "month_cos",
    ]
    + [f"dow_{i}" for i in range(7)]
    + ["prev_week_demand", "avg_last_4_weeks"]
)

FRIENDLY = {
    "temp": "Temperature",
    "rain": "Rain",
    "exam": "Exam period",
    "holiday": "Holiday / event",
    "term_break": "Semester break",
    "day_before_holiday": "Day before holiday",
    "prev_week_holiday": "Holiday last week",
    "break_change": "Break starting / ending",
    "is_weekend": "Weekend",
    "is_dinner": "Dinner (vs lunch)",
    "menu_special": "Special menu",
    "menu_festival": "Festival menu",
    "month_sin": "Season (sin)",
    "month_cos": "Season (cos)",
    "prev_week_demand": "Last week's demand",
    "avg_last_4_weeks": "4-week average demand",
    "dow_0": "Monday", "dow_1": "Tuesday", "dow_2": "Wednesday", "dow_3": "Thursday",
    "dow_4": "Friday", "dow_5": "Saturday", "dow_6": "Sunday",
}


def _to_bin(s: pd.Series) -> pd.Series:

    num = pd.to_numeric(s, errors="coerce")
    txt = s.astype(str).str.strip().str.lower().map(
        {"yes": 1, "y": 1, "true": 1, "no": 0, "n": 0, "false": 0}
    )
    return num.fillna(txt).fillna(0).clip(0, 1).astype(int)


def load_data(path=DATA_PATH) -> pd.DataFrame:

    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["meal"] = df["meal"].astype(str).str.strip().str.title()
    df["menu_type"] = df["menu_type"].astype(str).str.strip().str.title()
    df.loc[~df["menu_type"].isin(MENUS), "menu_type"] = "Regular"
    for col in ["exam", "holiday", "rain"]:
        df[col] = _to_bin(df[col])
    df["term_break"] = _to_bin(df["term_break"]) if "term_break" in df.columns else 0
    df["temp"] = pd.to_numeric(df["temp"], errors="coerce")
    df["headcount"] = pd.to_numeric(df["headcount"], errors="coerce")

    df = df[df["meal"].isin(MEALS)]
    df = df.dropna(subset=["date", "headcount"])
    df = df[df["headcount"] >= 0].copy()
    df = (
        df.sort_values(["date", "meal"])
        .drop_duplicates(["date", "meal"], keep="last")
        .reset_index(drop=True)
    )
    keep = ["date", "meal", "menu_type", "exam", "holiday", "term_break", "temp", "rain", "headcount"]
    return df[keep]


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:

    out = df.copy()
    base = out[["date", "meal", "headcount", "holiday", "term_break"]]
    for k in range(1, 5):
        sh = base.copy()
        sh["date"] = sh["date"] + pd.Timedelta(days=7 * k)
        if k == 1:
            sh = sh.rename(columns={"headcount": "lag1", "holiday": "prev_week_holiday",
                                    "term_break": "prev_week_break"})
        else:
            sh = sh[["date", "meal", "headcount"]].rename(columns={"headcount": f"lag{k}"})
        out = out.merge(sh, on=["date", "meal"], how="left")

    lag_cols = [f"lag{k}" for k in range(1, 5)]
    out["prev_week_demand"] = out["lag1"]
    out["avg_last_4_weeks"] = out[lag_cols].mean(axis=1)  # missing weeks are skipped
    out = out.drop(columns=lag_cols)

    hol_by_day = out.groupby("date")["holiday"].max()
    out["day_before_holiday"] = (
        (out["date"] + pd.Timedelta(days=1)).map(hol_by_day).fillna(0).astype(int)
    )
    return out


def encode(df: pd.DataFrame, temp_by_month: dict | None = None, temp_default: float = 25.0) -> pd.DataFrame:

    date = pd.to_datetime(df["date"])
    dow = date.dt.dayofweek
    month = date.dt.month

    temp = pd.to_numeric(df["temp"], errors="coerce")
    if temp_by_month:
        temp = temp.fillna(month.map(temp_by_month))
    temp = temp.fillna(temp_default).astype(float)

    prev_break = df["prev_week_break"] if "prev_week_break" in df.columns else df["term_break"]
    prev_break = prev_break.fillna(df["term_break"])
    prev_hol = df["prev_week_holiday"].fillna(0) if "prev_week_holiday" in df.columns else 0

    cols = {
        "temp": temp,
        "rain": df["rain"].astype(int),
        "exam": df["exam"].astype(int),
        "holiday": df["holiday"].astype(int),
        "term_break": df["term_break"].astype(int),
        "day_before_holiday": df["day_before_holiday"].astype(int),
        "prev_week_holiday": prev_hol,
        "break_change": (df["term_break"] - prev_break).astype(int),
        "is_weekend": (dow >= 5).astype(int),
        "is_dinner": (df["meal"] == "Dinner").astype(int),
        "menu_special": (df["menu_type"] == "Special").astype(int),
        "menu_festival": (df["menu_type"] == "Festival").astype(int),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "prev_week_demand": df["prev_week_demand"].astype(float),
        "avg_last_4_weeks": df["avg_last_4_weeks"].astype(float),
    }
    for i in range(7):
        cols[f"dow_{i}"] = (dow == i).astype(int)
    features = pd.DataFrame(cols, index=df.index)
    return features[FEATURES].astype(float)


def make_input_frame(date, meal, menu_type, exam, holiday, term_break, temp, rain,
                     prev_week_demand, avg_last_4_weeks=None, day_before_holiday=0,
                     prev_week_holiday=0, prev_week_break=None) -> pd.DataFrame:

    if avg_last_4_weeks is None or pd.isna(avg_last_4_weeks):
        avg_last_4_weeks = prev_week_demand
    if prev_week_break is None or pd.isna(prev_week_break):
        prev_week_break = int(term_break)
    return pd.DataFrame([{
        "date": pd.Timestamp(date), "meal": meal, "menu_type": menu_type,
        "exam": int(exam), "holiday": int(holiday), "term_break": int(term_break),
        "temp": float(temp), "rain": int(rain),
        "prev_week_demand": float(prev_week_demand),
        "avg_last_4_weeks": float(avg_last_4_weeks),
        "day_before_holiday": int(day_before_holiday),
        "prev_week_holiday": int(prev_week_holiday),
        "prev_week_break": int(prev_week_break),
    }])