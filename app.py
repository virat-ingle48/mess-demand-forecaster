from __future__ import annotations

import base64
import datetime as dt
import inspect

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (BASE, DATA_PATH, FRIENDLY, MEALS, MENUS, MODEL_PATH,
                    add_lag_features, encode, load_data, make_input_frame)

LIGHT = dict(
    bg="#F7F8FC", card="#FFFFFF", border="#E8EAF2", ink="#0F172A", text="#334155", muted="#64748B",
    accent="#4F46E5", teal="#14B8A6", pill_bg="#EEF2FF", pill_bd="#E0E7FF", pill_fg="#4F46E5",
    input="#FFFFFF", g1="#EEF2FF", g2="#ECFEFF", ph_bg="#FBFCFE", ph_bd="#CBD5E1", row="#F1F2F8",
    big1="#4F46E5", big2="#0D9488", shadow="rgba(15,23,42,.04)", shadow2="rgba(15,23,42,.03)",
    up="#0D9488", down="#D97706", bar_base="#CBD5E1", bar_soft="#A5B4FC",
)
DARK = dict(
    bg="#0B1120", card="#131B2E", border="#263250", ink="#F1F5F9", text="#CBD5E1", muted="#94A3B8",
    accent="#818CF8", teal="#2DD4BF", pill_bg="#1C2347", pill_bd="#2E3A73", pill_fg="#A5B4FC",
    input="#0F172A", g1="#1A2150", g2="#0E3340", ph_bg="#0F172A", ph_bd="#334155", row="#1B2540",
    big1="#A5B4FC", big2="#5EEAD4", shadow="rgba(0,0,0,.35)", shadow2="rgba(0,0,0,.25)",
    up="#5EEAD4", down="#FBBF24", bar_base="#475569", bar_soft="#4C57A8",
)
IS_DARK = bool(st.session_state.get("dark_mode", False))
P = DARK if IS_DARK else LIGHT
ACCENT, TEAL, AMBER = P["accent"], P["teal"], "#F59E0B"
INK, MUTED, GRID = P["ink"], P["muted"], P["border"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MEAL_COLORS = [("Lunch", ACCENT), ("Dinner", TEAL)]

# Newer Streamlit versions use width="stretch"; older ones use use_container_width.
_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters

st.set_page_config(page_title="Mess Demand Forecaster", page_icon="🍽️", layout="wide")

ROOT_VARS = ":root{" + ";".join(f"--{k.replace('_', '-')}:{v}" for k, v in P.items()) + "}"

BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {
  font-family: 'Inter', system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif; }
.stApp { background: var(--bg); }
#MainMenu, footer, header { visibility: hidden; height: 0; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px; }

/* hero */
.hero { display:flex; align-items:center; justify-content:space-between; gap:16px;
        margin-bottom:.4rem; flex-wrap:wrap; }
.hero h1 { font-size:1.9rem; font-weight:800; letter-spacing:-.02em; color:var(--ink); margin:0; padding:0; }
.hero p { color:var(--muted) !important; margin:.15rem 0 0 0; font-size:.98rem; }
.pill { display:inline-block; background:var(--pill-bg); color:var(--pill-fg); border:1px solid var(--pill-bd);
        border-radius:999px; padding:.3rem .8rem; font-size:.78rem; font-weight:600; margin-left:6px; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--border); }
.stTabs [data-baseweb="tab"] { height:46px; padding:0 16px; color:var(--muted); font-weight:600;
                               background:transparent; }
.stTabs [aria-selected="true"] { color:var(--accent); }
.stTabs [data-baseweb="tab-highlight"] { background:var(--accent); height:3px; border-radius:3px; }

/* cards */
[data-testid="stVerticalBlockBorderWrapper"] { background:var(--card); border-radius:18px;
        border-color:var(--border) !important;
        box-shadow:0 1px 2px var(--shadow), 0 8px 24px var(--shadow2); }
.sec { font-size:1.02rem; font-weight:700; color:var(--ink); margin:.1rem 0 .15rem 0; }
.sub { font-size:.84rem; color:var(--muted); margin:0 0 .6rem 0; }
.kpi { background:var(--card); border:1px solid var(--border); border-radius:16px; padding:16px 18px;
       height:100%; box-shadow:0 1px 2px var(--shadow); animation: rise .45s ease both; }
.kpi-label { font-size:.72rem; font-weight:600; color:var(--muted); text-transform:uppercase;
             letter-spacing:.07em; }
.kpi-value { font-size:1.75rem; font-weight:800; color:var(--ink); letter-spacing:-.02em; line-height:1.25; }
.kpi-sub { font-size:.82rem; color:var(--muted); }
.kpi-sub.up { color:var(--up); } .kpi-sub.down { color:var(--down); }
.result { background:linear-gradient(135deg,var(--g1) 0%,var(--g2) 100%); border:1px solid var(--pill-bd);
          border-radius:20px; padding:24px 26px; animation: rise .5s ease both; }
.result .big { font-size:4rem; font-weight:800; letter-spacing:-.03em; line-height:1.05;
               background:linear-gradient(135deg,var(--big1),var(--big2)); -webkit-background-clip:text;
               background-clip:text; -webkit-text-fill-color:transparent; }
.result .big span { font-size:1.2rem; font-weight:600; -webkit-text-fill-color:var(--muted); margin-left:8px; }
.result .rng { color:var(--text); font-size:.95rem; margin-top:.35rem; }
.placeholder { border:1.5px dashed var(--ph-bd); border-radius:20px; padding:34px 26px; text-align:center;
               color:var(--muted); background:var(--ph-bg); }
.placeholder b { color:var(--ink); }
@keyframes rise { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:translateY(0); } }

/* animated gradient buttons */
.stButton > button, .stDownloadButton > button {
  width:100%; border:0; border-radius:12px; padding:.72rem 1.4rem; font-weight:700; font-size:.98rem; color:#fff;
  background:linear-gradient(120deg,#4F46E5,#6366F1,#14B8A6,#4F46E5); background-size:300% 100%;
  background-position:0% 50%; box-shadow:0 6px 18px rgba(79,70,229,.28);
  transition: transform .18s ease, box-shadow .18s ease, background-position .6s ease;
}
.stButton > button p, .stDownloadButton > button p { color:#fff !important; font-weight:700; }
.stButton > button:hover, .stDownloadButton > button:hover {
  transform:translateY(-2px); background-position:100% 50%; box-shadow:0 12px 26px rgba(20,184,166,.30);
  color:#fff; border:0; }
.stButton > button:active, .stDownloadButton > button:active {
  transform:translateY(0) scale(.98); box-shadow:0 4px 10px rgba(79,70,229,.25); }
.stButton > button:focus:not(:active) { color:#fff; border:0; box-shadow:0 0 0 4px rgba(99,102,241,.25); }
.stButton > button:focus-visible { animation: ring 1.2s ease infinite; }
@keyframes ring { 0% { box-shadow:0 0 0 0 rgba(99,102,241,.45); } 100% { box-shadow:0 0 0 12px rgba(99,102,241,0); } }

label, .stMarkdown p { color:var(--text); }

/* plain HTML tables (used instead of st.dataframe, so no pyarrow is needed) */
.pt table { width:100%; border-collapse:collapse; font-size:.85rem; }
.pt th { text-align:left; color:var(--muted); padding:6px 10px; border-bottom:1px solid var(--border);
         position:sticky; top:0; background:var(--card); }
.pt td { padding:6px 10px; border-bottom:1px solid var(--row); color:var(--ink); }
</style>
"""

DARK_CSS = """
<style>
:root { color-scheme: dark; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--bg) !important; }
.stApp label, .stApp label p, [data-testid="stWidgetLabel"] p { color: var(--text) !important; }
[data-testid="stRadio"] p, [data-testid="stToggle"] p,
[data-testid="stCheckbox"] p { color: var(--text) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
[data-baseweb="input"], [data-baseweb="base-input"] { background: var(--input) !important;
        border-color: var(--border) !important; }
[data-baseweb="input"] input, [data-baseweb="base-input"] input { color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important; background: transparent !important; }
[data-testid="stNumberInput"] button { background: var(--input) !important; color: var(--ink) !important;
        border-color: var(--border) !important; }
[data-baseweb="popover"] > div, [data-baseweb="calendar"] { background: var(--card) !important; }
[data-baseweb="calendar"] *, [data-baseweb="popover"] li { color: var(--ink) !important; }
[data-testid="stSliderThumbValue"] { color: var(--accent) !important; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--input) !important;
        border: 1px dashed var(--border) !important; }
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] div { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button { background: var(--card) !important; color: var(--ink) !important;
        border: 1px solid var(--border) !important; }
</style>
"""

st.markdown(f"<style>{ROOT_VARS}</style>" + BASE_CSS + (DARK_CSS if IS_DARK else ""), unsafe_allow_html=True)



def kpi(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return (f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub {tone}">{sub}</div></div>')


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="sec">{title}</div><div class="sub">{sub}</div>', unsafe_allow_html=True)


def style(figure: go.Figure, height: int = 340) -> go.Figure:
    figure.update_layout(
        height=height, margin=dict(l=4, r=4, t=28, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=INK, size=12),
        legend=dict(orientation="h", y=1.14, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=P["card"], font_size=12, font_color=INK),
    )
    figure.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False)
    figure.update_yaxes(gridcolor=GRID, zeroline=False)
    return figure


def show(figure: go.Figure) -> None:
    if _PLOTLY_HAS_WIDTH:
        st.plotly_chart(figure, theme=None, width="stretch")
    else:
        st.plotly_chart(figure, theme=None, use_container_width=True)


def html_table(df: pd.DataFrame, height: int | None = None) -> None:
    body = df.to_html(index=False, border=0).replace("\n", "")
    box = "overflow:auto;" + (f"max-height:{height}px;" if height else "")
    st.markdown(f"<div class='pt' style='{box}'>{body}</div>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_bundle(mtime: float) -> dict:
    _ = mtime
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_history(mtime: float) -> pd.DataFrame:
    _ = mtime
    return add_lag_features(load_data(DATA_PATH))


@st.cache_resource(show_spinner=False)
def history_index(mtime: float) -> dict:
    _ = mtime
    h = load_data(DATA_PATH)
    return {
        (row_day, row_meal): (count, is_hol, is_brk, is_exam)
        for row_day, row_meal, count, is_hol, is_brk, is_exam in zip(
            h["date"], h["meal"], h["headcount"], h["holiday"], h["term_break"], h["exam"])
    }


def lookup_lags(index: dict, history: pd.DataFrame, day: dt.date, meal_name: str) -> dict:
    ts = pd.Timestamp(day)

    def record(days_back: int) -> tuple:
        return index.get((ts - pd.Timedelta(days=days_back), meal_name), ())

    weeks = [record(7 * k) for k in range(1, 5)]
    counts = [float(r[0]) for r in weeks if r]
    first = weeks[0]
    last_year = record(364)
    fallback = float(history[history["meal"] == meal_name]["headcount"].tail(14).mean())
    return {
        "found": bool(first),
        "prev": float(first[0]) if first else fallback,
        "avg": float(np.mean(counts)) if counts else fallback,
        "prev_hol": int(first[1]) if first else 0,
        "prev_brk": int(first[2]) if first else None,
        "guess_exam": int(last_year[3]) if last_year else 0,
        "guess_break": int(last_year[2]) if last_year else 0,
    }


FOOT_CSS = """
<style>
.foot { margin-top:2.4rem; background:var(--card); border:1px solid var(--border); border-radius:20px;
        padding:26px 28px 16px 28px; box-shadow:0 1px 2px var(--shadow), 0 8px 24px var(--shadow2); }
.foot-grid { display:flex; gap:34px; flex-wrap:wrap; }
.foot-col { flex:1 1 230px; min-width:220px; }
.foot-col.wide { flex:2 1 340px; }
.foot-title { font-size:1.35rem; font-weight:800; letter-spacing:-.02em; color:var(--ink); }
.foot-tag { font-size:.82rem; font-weight:600; color:var(--accent); margin-bottom:.5rem; }
.foot p { color:var(--muted) !important; font-size:.88rem; line-height:1.55; margin:.25rem 0; }
.foot-h { font-size:.72rem; font-weight:700; color:var(--muted); text-transform:uppercase;
          letter-spacing:.08em; margin:.1rem 0 .55rem 0; }
.member { display:flex; align-items:center; gap:10px; margin-bottom:.6rem; }
.avatar { width:38px; height:38px; border-radius:50%; display:flex; align-items:center;
          justify-content:center; color:#fff; font-weight:700; font-size:.85rem;
          background:linear-gradient(135deg,#4F46E5,#14B8A6); }
.member b { color:var(--ink); font-size:.95rem; }
.college { display:flex; align-items:center; gap:10px; margin-top:.3rem; }
.f-logo { height:46px; width:auto; border-radius:10px; background:#fff; padding:3px; }
.college span { color:var(--ink); font-weight:600; font-size:.9rem; line-height:1.35; }
.chips { margin-top:.7rem; }
.chip { display:inline-block; background:var(--pill-bg); color:var(--pill-fg); border:1px solid var(--pill-bd);
        border-radius:999px; padding:.2rem .65rem; font-size:.74rem; font-weight:600; margin:0 6px 6px 0; }
.foot-bar { margin-top:18px; padding-top:12px; border-top:1px solid var(--border); text-align:center;
            font-size:.78rem; color:var(--muted); }
</style>
"""

TEAM = ["Virat Engle"]
STACK = ["Python", "pandas", "scikit-learn", "XGBoost", "Streamlit", "Plotly"]
LOGO_MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}


def _logo_html() -> str:
    for ext, mime in LOGO_MIME.items():
        path = BASE / f"SVVV_logo.{ext}"
        if path.exists():
            data = base64.b64encode(path.read_bytes()).decode()
            return f'<img class="f-logo" src="data:{mime};base64,{data}" alt="College logo">'
    return ""


def footer() -> None:
    members = "".join(
        f'<div class="member"><div class="avatar">{"".join(w[0] for w in name.split()[:2])}</div>'
        f"<b>{name}</b></div>" for name in TEAM)
    chips = "".join(f'<span class="chip">{item}</span>' for item in STACK)
    html = (
        '<div class="foot"><div class="foot-grid">'
        '<div class="foot-col wide">'
        '<div class="foot-title">Plate Expectations</div>'
        '<div class="foot-tag">The Mess Demand Forecaster</div>'
        "<p>Predicts how many hungry hostelites will show up, so the mess cooks just enough: "
        "no empty dal buckets, no mountains of leftover rice.</p>"
        "<p>Powered by machine learning, which is still a better plan than "
        "&ldquo;sab chalega&rdquo; and hoping for the best.</p>"
        f'<div class="chips">{chips}</div></div>'
        f'<div class="foot-col"><div class="foot-h">Team</div>{members}</div>'
        '<div class="foot-col"><div class="foot-h">Submitted to</div>'
        '<div class="member"><div class="avatar">AK</div><b>Prof. Akash Kumar</b></div>'
        '<div class="foot-h" style="margin-top:.9rem">College</div>'
        f'<div class="college">{_logo_html()}'
        "<span>Shri Vaishnav Vidyapeeth Vishwavidyalaya, Indore</span></div></div>"
        "</div>"
        '<div class="foot-bar">&copy; 2026 Virat Engle &amp;'
        "Demo runs on simulated mess data &middot; Built with &#127835; and a lot of chai</div>"
        "</div>"
    )
    st.markdown(FOOT_CSS + html, unsafe_allow_html=True)


def train_now() -> None:
    import generate_data
    import train
    with st.spinner("Preparing data and training models. This takes about a minute..."):
        if not DATA_PATH.exists():
            generate_data.generate().to_csv(DATA_PATH, index=False)
        train.run(verbose=False)
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()



def main() -> None:
    if not MODEL_PATH.exists() or not DATA_PATH.exists():
        st.markdown('<div class="hero"><div><h1>Mess Demand Forecaster</h1>'
                    '<p>Predict tomorrow\'s plates. Cook just enough.</p></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="placeholder"><b>No trained model yet.</b><br>'
                    'Run <code>python train.py</code> in a terminal, or train right here with one click.</div>',
                    unsafe_allow_html=True)
        st.write("")
        if st.button("Prepare data and train model"):
            train_now()
        st.stop()

    bundle = load_bundle(MODEL_PATH.stat().st_mtime)
    hist = load_history(DATA_PATH.stat().st_mtime)
    idx = history_index(DATA_PATH.stat().st_mtime)
    metrics = pd.DataFrame(bundle["metrics"])
    best_row = metrics[metrics["model"] == bundle["model_name"]].iloc[0]

    st.markdown(
        f'<div class="hero"><div><h1>Mess Demand Forecaster</h1>'
        f'<p>Predict tomorrow\'s plates. Cook just enough.</p></div>'
        f'<div><span class="pill">{bundle["model_name"].split(" (")[0]}</span>'
        f'<span class="pill">Avg. error {best_row["MAE"]:.0f} plates</span>'
        f'<span class="pill">Data to {bundle["data_end"]}</span></div></div>',
        unsafe_allow_html=True,
    )

    _, switch_col = st.columns([5, 1.4])
    switch_col.toggle("🌙 Dark mode", key="dark_mode")

    tab_predict, tab_insights, tab_model, tab_data = st.tabs(
        ["Predict", "Insights", "Model performance", "Data"])

    with tab_predict:
        left, right = st.columns([1, 1.2], gap="large")

        with left:
            with st.container(border=True):
                section("Plan a meal", "Pick the date and conditions. Last week's numbers fill in from your records.")
                c1, c2 = st.columns(2)
                tomorrow = dt.date.today() + dt.timedelta(days=1)
                picked = c1.date_input("Date", value=tomorrow)
                d = picked if isinstance(picked, dt.date) else tomorrow
                meal = str(c2.radio("Meal", MEALS, horizontal=True) or MEALS[0])
                menu = str(st.radio("Menu type", MENUS, horizontal=True) or MENUS[0])

                lag = lookup_lags(idx, hist, d, meal)
                t1, t2 = st.columns(2)
                exam = t1.toggle("Exam period", value=bool(lag["guess_exam"]), key=f"exam_{d}")
                holiday = t2.toggle("Holiday / event", key=f"hol_{d}")
                brk = t1.toggle("Semester break", value=bool(lag["guess_break"]), key=f"brk_{d}")
                before = t2.toggle("Holiday tomorrow", key=f"dbh_{d}")

                w1, w2 = st.columns([2, 1])
                default_t = int(round(bundle["temp_by_month"].get(d.month, bundle["temp_default"])))
                default_t = min(max(default_t, 0), 48)
                temp = w1.slider("Temperature (°C)", 0, 48, default_t, key=f"temp_{d.month}")
                rain = w2.toggle("Rain", key=f"rain_{d}")

                prev = st.number_input("Same meal, previous week (plates)", min_value=0, max_value=2000,
                                       value=int(round(lag["prev"])), step=5, key=f"pw_{d}_{meal}")
                st.caption("Auto-filled from your records." if lag["found"]
                           else "No record for that date, so this starts from the recent average.")
                buffer = st.slider("Safety buffer", 0, 15, 5, format="%d%%",
                                   help="Extra plates to cook on top of the prediction.")
                go_predict = st.button("Predict demand")

            if go_predict:
                frame = make_input_frame(
                    d, meal, menu, exam, holiday, brk, temp, rain, prev, lag["avg"],
                    day_before_holiday=before, prev_week_holiday=lag["prev_hol"],
                    prev_week_break=lag["prev_brk"])
                features = encode(frame, bundle["temp_by_month"], bundle["temp_default"])
                pred = float(max(bundle["model"].predict(features)[0], 0))
                lo_r, hi_r = bundle["interval"]
                st.session_state["res"] = {
                    "date": d, "meal": meal, "pred": pred, "lo": max(pred + lo_r, 0), "hi": pred + hi_r,
                    "prev": prev, "buffer": buffer, "menu": menu,
                }

        with right:
            res = st.session_state.get("res")
            if not res:
                st.markdown('<div class="placeholder"><b>Your prediction will appear here.</b><br>'
                            'Set the conditions on the left and press <b>Predict demand</b>.</div>',
                            unsafe_allow_html=True)
            else:
                pred, lo, hi = res["pred"], res["lo"], res["hi"]
                plates = int(round(float(pred)))
                prep = int(round(pred * (1 + res["buffer"] / 100)))
                delta = plates - int(res["prev"])
                delta = int(delta)
                pct = float(delta) / res["prev"] * 100 if res["prev"] else 0.0
                st.markdown(
                    f'<div class="result"><div class="kpi-label">{res["meal"]} · '
                    f'{res["date"].strftime("%a, %d %b %Y")} · {res["menu"]} menu</div>'
                    f'<div class="big">{plates}<span>plates</span></div>'
                    f'<div class="rng">Likely between <b>{int(round(lo))}</b> and <b>{int(round(hi))}</b> plates '
                    f'(80% of past days fell in this range)</div></div>',
                    unsafe_allow_html=True)
                st.write("")
                k1, k2, k3 = st.columns(3)
                k1.markdown(kpi("Suggested prep", f"{prep}", f"incl. {res['buffer']}% buffer"),
                            unsafe_allow_html=True)
                k2.markdown(kpi("Last week", f"{int(res['prev'])}", "same meal"), unsafe_allow_html=True)
                k3.markdown(kpi("Change", f"{delta:+d}", f"{pct:+.1f}% vs last week",
                                "up" if delta >= 0 else "down"), unsafe_allow_html=True)
                st.write("")
                with st.container(border=True):
                    section("Recent demand and this prediction", f"Last 28 {res['meal'].lower()}s on record")
                    recent = hist[hist["meal"] == res["meal"]].tail(28)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=recent["date"], y=recent["headcount"], mode="lines+markers",
                                             name="Actual", line=dict(color=TEAL, width=2.5),
                                             marker=dict(size=5)))
                    fig.add_trace(go.Scatter(
                        x=[pd.Timestamp(res["date"])], y=[pred], mode="markers", name="Prediction",
                        marker=dict(size=14, color=ACCENT, line=dict(color=P["card"], width=2)),
                        error_y=dict(type="data", symmetric=False, array=[hi - pred], arrayminus=[pred - lo],
                                     color=ACCENT, thickness=2, width=6)))
                    show(style(fig, 300))

    with tab_insights:
        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            with st.container(border=True):
                section("Average plates by weekday", "Lunch vs dinner, all history")
                by_day = (hist.assign(dow=hist["date"].dt.dayofweek)
                          .groupby(["dow", "meal"])["headcount"].mean().unstack())
                fig = go.Figure()
                for meal_name, color in MEAL_COLORS:
                    fig.add_trace(go.Bar(x=WEEKDAYS, y=by_day[meal_name].round(0), name=meal_name,
                                         marker=dict(color=color)))
                fig.update_layout(barmode="group", bargap=0.25)
                show(style(fig, 320))
        with col_r:
            with st.container(border=True):
                section("Monthly trend", "Average plates per meal, by month")
                by_month = (hist.assign(month=hist["date"].dt.to_period("M").dt.to_timestamp())
                            .groupby(["month", "meal"])["headcount"].mean().unstack())
                fig = go.Figure()
                for meal_name, color in MEAL_COLORS:
                    fig.add_trace(go.Scatter(x=by_month.index, y=by_month[meal_name].round(0), name=meal_name,
                                             mode="lines", line=dict(color=color, width=2.5)))
                show(style(fig, 320))

        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            with st.container(border=True):
                section("What moves demand", "Average difference in plates vs. otherwise-normal days")
                all_rows = hist.copy()
                factors = [
                    ("Exam period", all_rows["exam"] == 1),
                    ("Public holiday", all_rows["holiday"] == 1),
                    ("Special menu", all_rows["menu_type"] == "Special"),
                    ("Festival menu", all_rows["menu_type"] == "Festival"),
                    ("Rain", all_rows["rain"] == 1),
                    ("Weekend", all_rows["date"].dt.dayofweek >= 5),
                    ("Semester break", all_rows["term_break"] == 1),
                ]
                effects = []
                for name, mask in factors:
                    subset = all_rows if name == "Semester break" else all_rows[all_rows["term_break"] == 0]
                    in_group = mask.loc[subset.index]
                    if in_group.sum() and (~in_group).sum():
                        ratio = subset[in_group]["headcount"].mean() / subset[~in_group]["headcount"].mean()
                        effects.append((name, ratio - 1))
                effects.sort(key=lambda row: row[1])
                fig = go.Figure(go.Bar(
                    x=[e[1] * 100 for e in effects], y=[e[0] for e in effects], orientation="h",
                    marker=dict(color=[TEAL if e[1] >= 0 else AMBER for e in effects]),
                    text=[f"{e[1] * 100:+.0f}%" for e in effects], textposition="outside", cliponaxis=False))
                fig.update_xaxes(ticksuffix="%")
                show(style(fig, 340))
        with col_r:
            with st.container(border=True):
                section("Top drivers in the model", "How much the error grows if a feature is scrambled")
                top = [(FRIENDLY.get(key, key), val) for key, val in bundle["importance"].items()][:8][::-1]
                fig = go.Figure(go.Bar(x=[val for _, val in top], y=[name for name, _ in top],
                                       orientation="h", marker=dict(color=ACCENT)))
                fig.update_xaxes(title_text="Extra error (plates)")
                show(style(fig, 340))


    with tab_model:
        cards = st.columns(4)
        cards[0].markdown(kpi("Best model", bundle["model_name"].split(" (")[0],
                              f"tuned on {bundle['rows_train']:,} meals"), unsafe_allow_html=True)
        cards[1].markdown(kpi("Average error", f"{best_row['MAE']:.1f}", "plates per meal (MAE)"),
                          unsafe_allow_html=True)
        cards[2].markdown(kpi("R² score", f"{best_row['R2']:.3f}", f"RMSE {best_row['RMSE']:.1f}"),
                          unsafe_allow_html=True)
        cards[3].markdown(kpi("Better than baseline", f"{best_row['improvement_pct']:.0f}%",
                              "lower MAE vs last week's number", "up"), unsafe_allow_html=True)
        st.write("")
        col_l, col_r = st.columns([1, 1.25], gap="large")
        with col_l:
            with st.container(border=True):
                section("Model comparison", f"Tested on {bundle['rows_test']:,} meals after {bundle['cutoff']}")
                order = metrics.sort_values("MAE", ascending=False)
                colors = [P["bar_base"] if m.startswith("Baseline") else ACCENT if m == bundle["model_name"]
                          else P["bar_soft"] for m in order["model"]]
                labels = ["Baseline" if m.startswith("Baseline") else m.split(" (")[0] for m in order["model"]]
                fig = go.Figure(go.Bar(x=order["MAE"].round(1), y=labels, orientation="h",
                                       marker=dict(color=colors), text=order["MAE"].round(1),
                                       textposition="outside", cliponaxis=False))
                fig.update_xaxes(title_text="MAE (plates), lower is better")
                show(style(fig, 300))
        with col_r:
            with st.container(border=True):
                section("Actual vs predicted", "Held-out test period")
                test_meal = st.radio("Meal", MEALS, horizontal=True, key="test_meal",
                                     label_visibility="collapsed")
                test_df = bundle["test"]
                test_df = test_df[test_df["meal"] == test_meal]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=test_df["date"], y=test_df["actual"], name="Actual", mode="lines",
                                         line=dict(color=TEAL, width=2.2)))
                fig.add_trace(go.Scatter(x=test_df["date"], y=test_df["predicted"], name="Predicted",
                                         mode="lines", line=dict(color=ACCENT, width=2)))
                show(style(fig, 300))

        col_l, col_r = st.columns([1.25, 1], gap="large")
        with col_l:
            with st.container(border=True):
                section("All metrics")
                table = metrics[["model", "MAE", "RMSE", "R2", "MAPE", "improvement_pct"]].rename(
                    columns={"model": "Model", "R2": "R²", "MAPE": "MAPE %",
                             "improvement_pct": "Better than baseline %"}).round(2)
                html_table(table)
        with col_r:
            with st.container(border=True):
                section("Error spread", "Actual minus predicted, in plates")
                all_test = bundle["test"]
                fig = go.Figure(go.Histogram(x=all_test["actual"] - all_test["predicted"], nbinsx=40,
                                             marker=dict(color=ACCENT), opacity=.85))
                fig.update_xaxes(title_text="Error (plates)")
                show(style(fig, 240))

    with tab_data:
        col_l, col_r = st.columns([1.5, 1], gap="large")
        with col_l:
            with st.container(border=True):
                section("Mess records",
                        f"{len(hist):,} meals · {bundle['data_start']} to {bundle['data_end']} · latest 200 shown")
                cols = ["date", "meal", "menu_type", "exam", "holiday", "term_break", "temp", "rain",
                        "prev_week_demand", "headcount"]
                latest = hist[cols].tail(200).iloc[::-1].copy()
                latest["date"] = latest["date"].dt.date
                html_table(latest, height=400)
                st.download_button("Download data as CSV", hist[cols].to_csv(index=False).encode(),
                                   "mess_data.csv", "text/csv")
        with col_r:
            with st.container(border=True):
                section("Use your own data", "Upload a CSV and retrain the model in one click.")
                st.caption("Required columns: date, meal (Lunch/Dinner), menu_type (Regular/Special/Festival), "
                           "exam, holiday, temp, rain, headcount. Optional: term_break.")
                upload = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
                if isinstance(upload, list):
                    upload = upload[0] if upload else None
                if upload is not None and st.button("Retrain on this file"):
                    tmp = BASE / "_upload.csv"
                    tmp.write_bytes(upload.getvalue())
                    try:
                        load_data(tmp)
                    except (ValueError, OSError) as exc:
                        tmp.unlink(missing_ok=True)
                        st.error(f"Could not use that file: {exc}")
                    else:
                        tmp.replace(DATA_PATH)
                        train_now()
                if st.button("Retrain on current data"):
                    train_now()
                st.caption(f"Model trained {bundle['trained_at']}")

    footer()


main()