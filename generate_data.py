
from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATA_PATH

START, END = "2018-07-01", "2026-11-16"
INCLUDE_COVID = False
HOLI = ["2019-03-21", "2020-03-10", "2021-03-29", "2022-03-18", "2023-03-08",
        "2024-03-25", "2025-03-14", "2026-03-04"]
DIWALI = ["2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04", "2022-10-24",
          "2023-11-12", "2024-11-01", "2025-10-20", "2026-11-08"]
DUSSEHRA = ["2018-10-19", "2019-10-08", "2020-10-25", "2021-10-15", "2022-10-05",
            "2023-10-24", "2024-10-12", "2025-10-02", "2026-10-20"]
GANESH = ["2018-09-13", "2019-09-02", "2020-08-22", "2021-09-10", "2022-08-31",
          "2023-09-19", "2024-09-07", "2025-08-27", "2026-09-14"]
RAKHI = ["2018-08-26", "2019-08-15", "2020-08-03", "2021-08-22", "2022-08-11",
         "2023-08-30", "2024-08-19", "2025-08-09", "2026-08-28"]
EID = ["2018-06-16", "2019-06-05", "2020-05-25", "2021-05-14", "2022-05-03",
       "2023-04-22", "2024-04-11", "2025-03-31", "2026-03-21"]
NATIONAL = [(1, 26), (8, 15), (10, 2), (12, 25)]


MONTH_TEMP = {1: 26, 2: 29, 3: 34, 4: 38, 5: 41, 6: 36, 7: 29, 8: 28, 9: 30, 10: 31, 11: 28, 12: 25}
RAIN_P = {1: .03, 2: .03, 3: .04, 4: .02, 5: .03, 6: .28, 7: .58, 8: .62, 9: .45, 10: .07, 11: .03, 12: .03}

LUNCH_DOW = [1.00, 1.00, 1.00, 1.00, 0.98, 0.92, 0.84]
DINNER_DOW = [1.00, 1.00, 1.00, 1.00, 0.96, 0.89, 0.95]


EXAM_WINDOWS = [(9, 18, 9, 30), (11, 18, 12, 12), (2, 26, 3, 8), (4, 24, 5, 15)]
BREAK_WINDOWS = [(5, 16, 7, 24), (12, 13, 12, 31), (1, 1, 1, 7)]

COVID_CLOSED = (pd.Timestamp("2020-03-22"), pd.Timestamp("2021-08-15"))
COVID_RAMP = (pd.Timestamp("2021-08-16"), pd.Timestamp("2022-02-01"))


def _in_window(day: pd.Timestamp, windows) -> bool:
    for m1, d1, m2, d2 in windows:
        if pd.Timestamp(day.year, m1, d1) <= day <= pd.Timestamp(day.year, m2, d2):
            return True
    return False


def _covid_factor(day: pd.Timestamp) -> float:
    if not INCLUDE_COVID:
        return 1.0
    if COVID_CLOSED[0] <= day <= COVID_CLOSED[1]:
        return 0.03
    if COVID_RAMP[0] <= day <= COVID_RAMP[1]:
        span = (COVID_RAMP[1] - COVID_RAMP[0]).days
        return 0.55 + 0.45 * (day - COVID_RAMP[0]).days / span
    return 1.0


def generate(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, END, freq="D")
    n = len(days)

    feast = {pd.Timestamp(x) for x in HOLI + DIWALI + DUSSEHRA + GANESH + RAKHI + EID}
    diwali_break = set()
    for x in DIWALI:
        for k in range(-3, 3):
            diwali_break.add(pd.Timestamp(x) + pd.Timedelta(days=k))

    covid_closed = np.array([INCLUDE_COVID and COVID_CLOSED[0] <= d <= COVID_CLOSED[1] for d in days])
    holiday = np.array([int(((d.month, d.day) in NATIONAL) or d in feast) for d in days])
    mini_break = np.array([int(d in diwali_break) for d in days])
    regular_break = np.array([int(_in_window(d, BREAK_WINDOWS)) for d in days])
    term_break = np.maximum.reduce([regular_break, mini_break, covid_closed.astype(int)])
    exam = np.array([int(_in_window(d, EXAM_WINDOWS)) for d in days]) * (1 - term_break)
    next_hol = np.append(holiday[1:], 0)


    level = np.zeros(n // 7 + 2)
    for w in range(1, len(level)):
        level[w] = 0.6 * level[w - 1] + rng.normal(0, 0.03)


    event = np.ones(n)
    for _ in range(int(n / 365 * 5)):                      # ~5 food scares a year
        j = int(rng.integers(0, n - 4))
        event[j:j + 3] *= [0.86, 0.92, 0.97]
    cricket = np.zeros(n, dtype=bool)
    for year in range(2018, 2027):
        fridays = [i for i, d in enumerate(days) if d.year == year and d.month == 2 and d.dayofweek == 4]
        if fridays:
            j = int(rng.choice(fridays))
            event[j:j + 3] *= 1.08
        spring = [i for i, d in enumerate(days) if d.year == year and (d.month, d.day) >= (3, 20)
                  and (d.month, d.day) <= (5, 25)]
        if spring:
            cricket[rng.choice(spring, size=min(8, len(spring)), replace=False)] = True

    rows, shock, anomaly, wet = [], 0.0, 0.0, False
    for i, d in enumerate(days):
        dow = d.dayofweek
        shock = 0.5 * shock + rng.normal(0, 0.025)

        anomaly = 0.7 * anomaly + rng.normal(0, 2.2)
        temp = MONTH_TEMP[d.month] + anomaly
        p = RAIN_P[d.month]
        stay = min(0.85, p + 0.30)
        come = p * (1 - stay) / (1 - p)
        wet = bool(rng.random() < (stay if wet else come))
        if wet:
            temp -= 3.5
        temp = float(np.clip(temp, 8, 47))
        temp_logged = np.nan if rng.random() < 0.015 else round(temp, 1)   # sensor/log gaps

        # students: batches join each August, so intake grows year by year
        academic_year = d.year if d.month >= 7 else d.year - 1
        enrolled = 445 + 14 * (academic_year - 2018)
        covid = _covid_factor(d)
        closure = rng.uniform(0.45, 0.75) if (rng.random() < 0.005 and not term_break[i]) else 1.0

        last_saturday = dow == 5 and (d + pd.Timedelta(days=7)).month != d.month
        for meal in ("Lunch", "Dinner"):
            if d in feast:
                menu = "Festival"
            elif holiday[i]:
                menu = "Special"
            elif meal == "Lunch" and dow == 6:
                menu = "Special" if rng.random() < 0.8 else "Regular"
            elif meal == "Dinner" and (dow == 2 or last_saturday):
                menu = "Special" if rng.random() < 0.35 else "Regular"
            else:
                menu = "Special" if rng.random() < 0.04 else "Regular"

            base = enrolled * (0.95 if meal == "Lunch" else 1.0)
            f = (LUNCH_DOW if meal == "Lunch" else DINNER_DOW)[dow]
            f *= {"Regular": 1.0, "Special": 1.07, "Festival": 1.14}[menu]
            if exam[i]:
                f *= 1.05 if meal == "Lunch" else 1.06
            if holiday[i]:
                f *= 0.86
            if next_hol[i]:
                f *= 0.95
            if covid_closed[i]:
                f *= covid
            elif term_break[i]:
                f *= 0.45 if mini_break[i] else 0.35
                if i > 0 and not term_break[i - 1]:
                    f *= 0.6                               # students leaving
                if i < n - 1 and not term_break[i + 1]:
                    f *= 0.55                              # last day of break, mostly gone
            else:
                f *= covid
            if wet:
                f *= 1.04
            if temp > 38 and meal == "Lunch":
                f *= 0.95
            elif temp < 20:
                f *= 1.02
            if meal == "Dinner" and cricket[i]:
                f *= 0.93

            noise = rng.standard_t(6) * 0.02               # heavier tails than a normal curve
            val = base * f * (1 + level[i // 7] + shock + noise) * closure * event[i]
            if val > 600:                                  # mess capacity: demand saturates
                val = 600 + (val - 600) * 0.3
            rows.append({
                "date": d.date().isoformat(), "meal": meal, "menu_type": menu,
                "exam": int(exam[i]), "holiday": int(holiday[i]), "term_break": int(term_break[i]),
                "temp": temp_logged, "rain": int(wet),
                "headcount": int(np.clip(round(val), 5, 640)),
            })

    df = pd.DataFrame(rows)
    df = df[rng.random(len(df)) > 0.01].reset_index(drop=True)   # ~1% of meals were never recorded
    return df


if __name__ == "__main__":
    data = generate()
    data.to_csv(DATA_PATH, index=False)
    print(f"Wrote {len(data):,} rows to {DATA_PATH.name} ({data['date'].min()} to {data['date'].max()})")