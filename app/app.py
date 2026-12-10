"""Iloilo Coffee Shop Daily Sales Forecaster - Streamlit web app (CS 105 Final Project).

Run locally from the project folder:   streamlit run app/app.py
"""
import html
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import build_single_row  # noqa: E402  (shared with the notebook)

MODEL_PATH = ROOT / "models" / "coffee_sales_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"
DATA_PATH = ROOT / "data" / "S4_iloilo_coffee_shop_daily_sales.csv"

# Calendar patterns seen in the dataset, used only to pre-fill the form (the user can change them)
HOLIDAYS_MMDD = {"01-01", "04-09", "05-01", "06-12", "08-21", "11-01", "11-30", "12-08", "12-25", "12-30"}

FRIENDLY = {
    "days_since_start": "Long-term growth", "is_weekend": "Weekend", "is_holiday": "Holiday",
    "dinagyang_period": "Dinagyang Festival", "school_in_session": "School in session",
    "promo_running": "Promotion running", "nearby_event": "Nearby event", "rainfall_mm": "Rainfall",
    "avg_temp_c": "Temperature", "season": "Time of year", "dow": "Day of the week",
    "lag_1": "Yesterday's sales", "lag_7": "Same day last week", "roll_mean_7": "Past 7-day average",
    "roll_mean_30": "Past 30-day average", "branch": "Branch",
}
OFF_LABEL = {"is_weekend": "Weekday", "is_holiday": "Not a holiday", "dinagyang_period": "Outside Dinagyang",
             "school_in_session": "School break", "promo_running": "No promotion",
             "nearby_event": "No nearby event"}

st.set_page_config(page_title="Iloilo Coffee Sales Forecaster", page_icon="☕", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------- design system
CSS = """
<style>
__FONTS__

:root{
  --leaf:#16352A; --leaf-2:#24503F; --cherry:#B4232C; --cherry-soft:#F6E1E0;
  --paper:#F5F7F3; --sage:#E4EBE3; --sage-2:#CFDBCF; --ink:#1A201C; --muted:#56635A;
  --display:'Bricolage Grotesque', system-ui, sans-serif;
  --body:'Atkinson Hyperlegible', system-ui, sans-serif;
}
html, body, [class*="st-"], .stMarkdown, p, label, input, textarea, button, li { font-family: var(--body); }
h1, h2, h3, h4 { font-family: var(--display) !important; color: var(--ink); letter-spacing:-0.01em; }
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stSidebarCollapsedControl"] { display:none !important; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1180px; }

/* masthead */
.masthead { background: var(--leaf); color:#fff; border-radius: 20px; padding: 28px 32px 26px; margin-bottom: 18px;
  display:flex; justify-content:space-between; align-items:flex-end; gap: 24px; flex-wrap: wrap; position:relative; overflow:hidden; }
.masthead::after { content:""; position:absolute; right:-60px; top:-80px; width:260px; height:260px; border-radius:50%;
  border: 38px solid rgba(255,255,255,0.05); }
.masthead h1 { color:#fff !important; font-size: clamp(1.9rem, 3.6vw, 2.8rem); font-weight:800; margin:0; line-height:1.02; }
.masthead p { color:#CFE0D6; margin:8px 0 0; font-size:1.02rem; max-width: 46ch; }
.masthead .note { color:#CFE0D6; font-size:0.86rem; max-width: 30ch; text-align:right; position:relative; z-index:1; }
.masthead .note b { color:#fff; }

/* tabs */
[role="tablist"] { gap: 4px; border-bottom: 1px solid var(--sage-2); }
[data-testid="stTab"] { padding: 10px 18px !important; border-radius: 12px 12px 0 0; cursor: pointer; }
[data-testid="stTab"] p { font-family: var(--display) !important; font-weight:600 !important; font-size:1.02rem !important; color: var(--muted); }
[data-testid="stTab"][aria-selected="true"] { background: var(--sage); }
[data-testid="stTab"][aria-selected="true"] p { color: var(--leaf); }
[data-testid="stTab"]:hover p { color: var(--leaf); }

/* inputs */
[data-testid="stForm"] { border: 1px solid var(--sage-2); border-radius: 16px; background:#fff; padding: 22px 22px 16px; }
.stNumberInput input, .stDateInput input, [data-baseweb="select"] > div { border-radius: 10px !important; }
label, .stCheckbox label p { color: var(--ink) !important; font-weight: 600 !important; }
.group-title { font-family: var(--display); font-weight:600; font-size:1.12rem; color:var(--ink); margin: 6px 0 2px; }
.group-help { color: var(--muted); font-size: 0.92rem; margin: 0 0 10px; }

/* buttons */
[data-testid="stFormSubmitButton"] button, .stDownloadButton button {
  background: var(--cherry) !important; color:#fff !important; border:0 !important; border-radius: 12px !important;
  font-family: var(--display) !important; font-weight:600 !important; font-size:1.05rem !important; min-height: 50px;
  transition: background .18s ease, transform .18s ease; }
[data-testid="stFormSubmitButton"] button:hover, .stDownloadButton button:hover { background:#951B23 !important; }
[data-testid="stFormSubmitButton"] button:active { transform: translateY(1px); }
.stDownloadButton button { background: var(--leaf) !important; min-height: 44px; font-size: .98rem !important; }
.stDownloadButton button:hover { background: var(--leaf-2) !important; }
button:focus-visible, input:focus-visible, [data-testid="stTab"]:focus-visible { outline: 3px solid #F2B705 !important; outline-offset: 2px; }

/* result panel */
.result { background: var(--leaf); color:#fff; border-radius: 20px; padding: 26px 28px 24px; }
.result .lead { color:#CFE0D6; font-size: 1rem; margin:0; }
.result .countline { display:flex; align-items:baseline; gap: 12px; flex-wrap: wrap; margin: 4px 0 0; }
.result .count { font-family: var(--display); font-weight:800; font-size: clamp(4.2rem, 9vw, 6.6rem); line-height: .95; letter-spacing:-0.03em; }
.result .unit { font-family: var(--display); font-weight:600; font-size: 1.4rem; color:#CFE0D6; white-space: nowrap; }
.result .verdict { display:inline-block; margin-top: 12px; background: #fff; color: var(--leaf); font-weight:700;
  border-radius: 999px; padding: 6px 14px; font-size: .95rem; }
.result .verdict.busy { background: var(--cherry); color:#fff; }
.track { position:relative; height: 74px; margin: 26px 4px 4px; }
.track .rail { position:absolute; left:0; right:0; top: 30px; height: 10px; border-radius: 6px;
  background: linear-gradient(90deg, #3C6B57 0%, #5E8C75 50%, #8AB09A 100%); }
.track .band { position:absolute; top: 26px; height: 18px; border-radius: 9px; background: rgba(255,255,255,.28); border: 2px solid rgba(255,255,255,.75); }
.track .typical { position:absolute; top: 22px; width: 2px; height: 26px; background: #CFE0D6; }
.track .typical span { position:absolute; top: 30px; transform: translateX(-50%); white-space:nowrap; font-size:.78rem; color:#CFE0D6; }
.track .pin { position:absolute; top: 4px; width: 22px; height: 22px; margin-left:-11px; border-radius:50%; background: var(--cherry); border: 3px solid #fff; box-shadow: 0 0 0 4px rgba(180,35,44,.35); }
.track .ends { position:absolute; top: 52px; left:0; right:0; display:flex; justify-content:space-between; font-size:.8rem; color:#CFE0D6; }
.result .facts { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 12px; margin-top: 18px; border-top: 1px solid rgba(255,255,255,.18); padding-top: 16px; }
.result .facts div { font-size:.85rem; color:#CFE0D6; }
.result .facts b { display:block; font-family: var(--display); font-size: 1.35rem; color:#fff; font-weight:600; }
.empty { border: 2px dashed var(--sage-2); border-radius: 20px; padding: 40px 28px; text-align:left; background: #fff; }
.empty h3 { margin: 0 0 6px; font-size: 1.35rem; }
.empty p { color: var(--muted); margin: 0; max-width: 42ch; }

/* reasons */
.reasons { background:#fff; border:1px solid var(--sage-2); border-radius: 16px; padding: 20px 22px; margin-top: 14px; }
.reasons h3 { font-size: 1.15rem; margin: 0 0 4px; }
.reasons .sub { color: var(--muted); font-size: .9rem; margin: 0 0 14px; }
.bar-row { display:grid; grid-template-columns: minmax(120px, 38%) 1fr 56px; align-items:center; gap: 10px; padding: 6px 0; }
.bar-row .name { font-size: .95rem; color: var(--ink); }
.bar-row .axis { position:relative; height: 14px; background: var(--paper); border-radius: 7px; }
.bar-row .axis::before { content:""; position:absolute; left:50%; top:-3px; bottom:-3px; width:1px; background: var(--sage-2); }
.bar-row .fill { position:absolute; top:0; bottom:0; border-radius: 7px; }
.bar-row .fill.up { background: var(--leaf-2); left:50%; }
.bar-row .fill.down { background: var(--cherry); right:50%; }
.bar-row .val { font-family: var(--display); font-weight:600; text-align:right; font-variant-numeric: tabular-nums; }
.bar-row .val.up { color: var(--leaf-2); } .bar-row .val.down { color: var(--cherry); }
.imp-row { display:grid; grid-template-columns: minmax(140px, 34%) 1fr 64px; align-items:center; gap: 12px; padding: 7px 0; }
.imp-row .axis { height: 12px; background: var(--paper); border-radius: 6px; overflow:hidden; }
.imp-row .fill { height:100%; background: var(--leaf-2); border-radius: 6px; }
.imp-row .val { font-family: var(--display); font-weight:600; text-align:right; }

/* about + notices */
.stat-grid { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 12px; margin: 6px 0 4px; }
.stat { background:#fff; border:1px solid var(--sage-2); border-radius: 14px; padding: 14px 16px; }
.stat b { display:block; font-family: var(--display); font-size: 1.9rem; font-weight:800; color: var(--leaf); line-height:1.1; }
.stat span { color: var(--muted); font-size: .88rem; }
.panel { background:#fff; border:1px solid var(--sage-2); border-radius: 16px; padding: 20px 22px; margin-bottom: 14px; }
.panel h3 { font-size: 1.15rem; margin: 0 0 8px; }
.panel p, .panel li { color: var(--ink); line-height: 1.55; }
.disclaimer { background: var(--cherry-soft); color: #6E1419; border-radius: 12px; padding: 10px 14px; font-size: .9rem; margin: 18px 0 0; }
.hint { color: var(--muted); font-size: .9rem; }
@media (max-width: 760px){
  .masthead .note { text-align:left; max-width:none; }
  .stat-grid { grid-template-columns: repeat(2, minmax(0,1fr)); }
  .result .facts { grid-template-columns: 1fr 1fr; }
  [data-testid="stTab"] { padding: 8px 10px !important; }
  [data-testid="stTab"] p { font-size: .92rem !important; }
}
@media (prefers-reduced-motion: reduce){ * { transition: none !important; } }
</style>
"""


def font_faces():
    """Embed the two open-licence fonts (app/fonts) so they load on any network."""
    import base64
    fonts = [("Bricolage Grotesque", "bricolage-grotesque-latin-wght-normal.woff2", "200 800"),
             ("Atkinson Hyperlegible", "atkinson-hyperlegible-latin-400-normal.woff2", "400"),
             ("Atkinson Hyperlegible", "atkinson-hyperlegible-latin-700-normal.woff2", "700")]
    css = []
    for family, file, weight in fonts:
        try:
            data = base64.b64encode((ROOT / "app" / "fonts" / file).read_bytes()).decode()
            css.append(f"@font-face{{font-family:'{family}';font-weight:{weight};font-display:swap;"
                       f"src:url(data:font/woff2;base64,{data}) format('woff2');}}")
        except OSError:
            pass  # falls back to system fonts
    return "\n".join(css)


st.markdown(CSS.replace("__FONTS__", font_faces()), unsafe_allow_html=True)


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(META_PATH) as f:
        return json.load(f)


@st.cache_data
def load_history():
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


try:
    model = load_model()
    meta = load_metadata()
    history = load_history()
except Exception:  # never show a raw stack trace to users
    st.error("The forecasting model could not be loaded. Check that the models folder is in the project, "
             "then reload the page.")
    st.stop()

RANGES = meta["input_ranges"]
TEST_MAE = meta["test_metrics"]["MAE"]
TEST_RMSE = meta["test_metrics"]["RMSE"]
LAST_DATE = history["date"].max().date()
BRANCH_STATS = history.groupby("branch")["cups_sold"].quantile([0.05, 0.5, 0.95]).unstack()


# ---------------------------------------------------------------- helpers
def recent_sales(branch, day):
    """Lag values for `day` from the stored history, if those dates are available."""
    h = history[history["branch"] == branch].set_index("date")["cups_sold"]
    day = pd.Timestamp(day)
    prev = h[h.index < day]
    if len(prev) < 30:
        return None
    return {
        "lag_1": float(prev.iloc[-1]),
        "lag_7": float(h.get(day - pd.Timedelta(days=7), prev.iloc[-7])),
        "roll_mean_7": float(prev.iloc[-7:].mean()),
        "roll_mean_30": float(prev.iloc[-30:].mean()),
        "gap_days": (day - prev.index[-1]).days,
    }


def default_flags(day):
    return {
        "dinagyang": day.month == 1 and 15 <= day.day <= 28,
        "holiday": day.strftime("%m-%d") in HOLIDAYS_MMDD,
        "school": not (day.month in (6, 7) or (day.month == 12 and day.day >= 21)),
    }


def explain(row):
    """Contribution of each input to the forecast, in cups (exact for a linear model)."""
    est = model.named_steps["model"]
    if not hasattr(est, "coef_"):
        return None
    x = model.named_steps["prep"].transform(row)
    x = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
    contrib = pd.Series(est.coef_ * (x - np.array(meta["background_mean"])),
                        index=meta["feature_names_transformed"])
    grouped = {}
    for name, val in contrib.items():
        key = "branch" if name.startswith("branch_") else "season" if name.startswith("month_") else name
        grouped[key] = grouped.get(key, 0.0) + val
    r = row.iloc[0]
    labels = {k: (OFF_LABEL[k] if k in OFF_LABEL and int(r[k]) == 0 else FRIENDLY.get(k, k)) for k in grouped}
    labels["branch"] = f"{r['branch']} branch"
    out = pd.Series(grouped).rename(index=labels)
    return out.reindex(out.abs().sort_values(ascending=False).index)


def validate(rain, temp, lags):
    errors = []
    lo_r, hi_r = RANGES["rainfall_mm"]
    lo_t, hi_t = RANGES["avg_temp_c"]
    hi_c = RANGES["cups_sold"][1] * 1.5
    if not lo_r <= rain <= hi_r:
        errors.append(f"Rainfall must be between {lo_r:.0f} and {hi_r:.0f} mm. You entered {rain:g} mm.")
    if not lo_t - 2 <= temp <= hi_t + 2:
        errors.append(f"Temperature must be between {lo_t - 2:.0f} and {hi_t + 2:.0f} °C. You entered {temp:g} °C.")
    for label, v in lags.items():
        if not 0 < v <= hi_c:
            errors.append(f"{label} must be between 1 and {hi_c:.0f} cups. You entered {v:g}.")
    return errors


def esc(s):
    return html.escape(str(s))


def result_panel(branch, day, pred, low, high, roll_7):
    p5, p50, p95 = BRANCH_STATS.loc[branch]
    lo_end, hi_end = min(p5, low) - 10, max(p95, high) + 10
    pos = lambda v: 100 * (v - lo_end) / (hi_end - lo_end)  # noqa: E731
    diff = pred - p50
    if pred >= p95:
        verdict, cls = "One of this branch's busiest days", "busy"
    elif diff > 20:
        verdict, cls = f"Busier than a typical {branch} day", "busy"
    elif diff < -20:
        verdict, cls = f"Quieter than a typical {branch} day", ""
    else:
        verdict, cls = f"About a typical {branch} day", ""
    return f"""
<div class="result" role="region" aria-label="Forecast result">
  <p class="lead">{esc(branch)} on {day:%A, %B} {day.day}, {day.year}</p>
  <div class="countline"><span class="count">{pred:.0f}</span><span class="unit">cups expected</span></div>
  <span class="verdict {cls}">{esc(verdict)}</span>
  <div class="track" aria-hidden="true">
    <div class="rail"></div>
    <div class="band" style="left:{pos(low):.1f}%; width:{pos(high) - pos(low):.1f}%"></div>
    <div class="typical" style="left:{pos(p50):.1f}%"><span>typical {p50:.0f}</span></div>
    <div class="pin" style="left:{pos(pred):.1f}%"></div>
    <div class="ends"><span>slow day {p5:.0f}</span><span>busy day {p95:.0f}</span></div>
  </div>
  <div class="facts">
    <div><b>{low:.0f} to {high:.0f}</b>likely range (8 in 10 days)</div>
    <div><b>{diff:+.0f}</b>cups vs a typical day</div>
    <div><b>{pred - roll_7:+.0f}</b>cups vs past 7 days</div>
  </div>
</div>"""


def reasons_panel(contrib, pred):
    top = contrib.head(7)
    scale = max(top.abs().max(), 1)
    avg = pred - contrib.sum()
    rows = []
    for name, v in top.items():
        w = 50 * abs(v) / scale
        d = "up" if v >= 0 else "down"
        rows.append(f'<div class="bar-row"><span class="name">{esc(name)}</span>'
                    f'<span class="axis"><span class="fill {d}" style="width:{w:.1f}%"></span></span>'
                    f'<span class="val {d}">{v:+.0f}</span></div>')
    return (f'<div class="reasons"><h3>Why this number</h3>'
            f'<p class="sub">Starting from an average day of {avg:.0f} cups, each factor adds or removes cups.</p>'
            + "".join(rows) + "</div>")


DISCLAIMER_HTML = ('<p class="disclaimer"><b>For learning only.</b> This app is trained on a synthetic dataset '
                   'made for CS 105. Its forecasts are not for real business or financial decisions.</p>')


# ---------------------------------------------------------------- masthead
st.markdown(f"""
<div class="masthead">
  <div>
    <h1>How many cups tomorrow?</h1>
    <p>Daily sales forecasts for four Iloilo City coffee branches, to plan baristas, beans and milk.</p>
  </div>
  <div class="note">Forecasts are off by about <b>{TEST_MAE:.0f} cups a day</b> on average, tested on all of 2025.</div>
</div>""", unsafe_allow_html=True)

tab_forecast, tab_batch, tab_about = st.tabs(["One day", "Many days", "About the model"])

# ---------------------------------------------------------------- forecast tab
with tab_forecast:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        c1, c2 = st.columns(2)
        branch = c1.selectbox("Branch", meta["branches"], index=meta["branches"].index("Mandurriao")
                              if "Mandurriao" in meta["branches"] else 0)
        day = c2.date_input("Date to forecast", value=LAST_DATE + timedelta(days=1),
                            min_value=date(2023, 3, 1), max_value=LAST_DATE + timedelta(days=366),
                            format="MM/DD/YYYY")
        flags = default_flags(day)
        hist = recent_sales(branch, day)

        with st.form("forecast_form", border=False):
            st.markdown('<p class="group-title">The day</p>'
                        f'<p class="group-help">{day:%A} is a {"weekend" if day.weekday() >= 5 else "weekday"}. '
                        'Holiday, Dinagyang and school are pre-set from the calendar, so change them if needed.</p>',
                        unsafe_allow_html=True)
            w1, w2 = st.columns(2)
            temp = w1.number_input("Average temperature (°C)", min_value=15.0, max_value=40.0, value=28.0, step=0.5, format="%.1f")
            rain = w2.number_input("Rainfall (mm)", min_value=0.0, max_value=200.0, value=1.0, step=0.5, format="%.1f",
                                   help="0 means no rain. Above 20 mm is heavy rain.")
            f1, f2 = st.columns(2)
            promo = f1.checkbox("Promotion running")
            event = f1.checkbox("Event nearby")
            holiday = f1.checkbox("Holiday", value=flags["holiday"])
            dinagyang = f2.checkbox("Dinagyang Festival", value=flags["dinagyang"])
            school = f2.checkbox("School in session", value=flags["school"])

            if hist and hist["gap_days"] == 1:
                note = "Filled in from this branch's sales records. Edit them if your numbers differ."
            elif hist:
                note = (f"The records end on {LAST_DATE:%B} {LAST_DATE.day}, {LAST_DATE.year}, so these are the latest "
                        "known numbers. Enter your actual recent sales for a better forecast.")
            else:
                note = "There are no records before this date. Enter this branch's recent sales."
            st.markdown(f'<p class="group-title">Recent sales</p><p class="group-help">{note}</p>',
                        unsafe_allow_html=True)
            base = hist or {"lag_1": 260.0, "lag_7": 260.0, "roll_mean_7": 260.0, "roll_mean_30": 260.0}
            s1, s2 = st.columns(2)   # one pair of columns per row keeps the order right on phones
            lag_1 = s1.number_input("Cups sold yesterday", min_value=0.0, value=float(round(base["lag_1"])),
                                    step=1.0, format="%.0f")
            lag_7 = s2.number_input("Cups sold same day last week", min_value=0.0,
                                    value=float(round(base["lag_7"])), step=1.0, format="%.0f")
            s3, s4 = st.columns(2)
            roll_7 = s3.number_input("Daily average, past 7 days", min_value=0.0,
                                     value=float(round(base["roll_mean_7"], 1)), step=1.0, format="%.1f")
            roll_30 = s4.number_input("Daily average, past 30 days", min_value=0.0,
                                      value=float(round(base["roll_mean_30"], 1)), step=1.0, format="%.1f")
            submitted = st.form_submit_button("Forecast cups", width="stretch")

    if submitted:
        lags = {"Cups sold yesterday": lag_1, "Cups sold same day last week": lag_7,
                "The 7-day average": roll_7, "The 30-day average": roll_30}
        errors = validate(rain, temp, lags)
        if errors:
            st.session_state["result"] = {"errors": errors}
        else:
            try:
                row = build_single_row(branch, day, rain, temp, promo, event, holiday, dinagyang, school,
                                       lag_1, lag_7, roll_7, roll_30)
                pred = max(float(model.predict(row)[0]), 0.0)
                st.session_state["result"] = {
                    "branch": branch, "day": day, "pred": pred, "roll_7": roll_7,
                    "low": max(pred - 1.28 * TEST_RMSE, 0.0), "high": pred + 1.28 * TEST_RMSE,
                    "contrib": explain(row)}
            except Exception:
                st.session_state["result"] = {"errors": ["The forecast could not be made from these inputs. "
                                                         "Check the numbers and try again."]}

    with right:
        res = st.session_state.get("result")
        if res is None:
            st.markdown('<div class="empty"><h3>Your forecast appears here</h3>'
                        '<p>Pick a branch and a date, check the day and recent sales, then press '
                        '<b>Forecast cups</b>.</p></div>', unsafe_allow_html=True)
        elif "errors" in res:
            st.markdown('<div class="empty"><h3>Fix these inputs to see a forecast</h3></div>',
                        unsafe_allow_html=True)
            for e in res["errors"]:
                st.error(e)
        else:
            st.markdown(result_panel(res["branch"], res["day"], res["pred"], res["low"], res["high"],
                                     res["roll_7"]), unsafe_allow_html=True)
            if res["contrib"] is not None:
                st.markdown(reasons_panel(res["contrib"], res["pred"]), unsafe_allow_html=True)
    st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)

# ---------------------------------------------------------------- batch tab
with tab_batch:
    required = ["date", "branch", "rainfall_mm", "avg_temp_c", "promo_running", "nearby_event",
                "is_holiday", "dinagyang_period", "school_in_session",
                "lag_1", "lag_7", "roll_mean_7", "roll_mean_30"]
    b1, b2 = st.columns([1.3, 1], gap="large")
    with b1:
        st.markdown('<div class="panel"><h3>Forecast a week or a month at once</h3>'
                    '<p>Download the template, add one row per branch and day, then upload it. '
                    'Use 1 for yes and 0 for no in the yes/no columns. You can upload up to 1,000 rows.</p></div>',
                    unsafe_allow_html=True)
        file = st.file_uploader("Upload a CSV file", type=["csv"])
    with b2:
        template = pd.DataFrame([{
            "date": str(LAST_DATE + timedelta(days=1)), "branch": meta["branches"][0], "rainfall_mm": 1.0,
            "avg_temp_c": 28.0, "promo_running": 0, "nearby_event": 0, "is_holiday": 1, "dinagyang_period": 0,
            "school_in_session": 1, "lag_1": 270, "lag_7": 265, "roll_mean_7": 268.0, "roll_mean_30": 262.0}])
        st.download_button("Download the CSV template", template.to_csv(index=False), "forecast_template.csv",
                           "text/csv", width="stretch")
        st.markdown('<p class="hint">Columns: ' + ", ".join(required) + "</p>", unsafe_allow_html=True)

    if file is not None:
        try:
            data = pd.read_csv(file)
        except Exception:
            data = None
            st.error("This file could not be read as a CSV. Save it as CSV (comma-separated) and upload it again.")
        if data is not None:
            missing = [c for c in required if c not in data.columns]
            if missing:
                st.error("The file is missing these columns: " + ", ".join(missing) +
                         ". Download the template to see the expected format.")
            elif len(data) > 1000:
                st.error(f"The file has {len(data):,} rows. Upload at most 1,000 rows at a time.")
            else:
                results, problems = [], []
                for n, r in data.iterrows():
                    try:
                        if r["branch"] not in meta["branches"]:
                            raise ValueError(f"unknown branch '{r['branch']}'. Use one of: "
                                             + ", ".join(meta["branches"]))
                        errs = validate(float(r["rainfall_mm"]), float(r["avg_temp_c"]),
                                        {c: float(r[c]) for c in ["lag_1", "lag_7", "roll_mean_7", "roll_mean_30"]})
                        if errs:
                            raise ValueError(errs[0])
                        row = build_single_row(r["branch"], pd.to_datetime(r["date"]), r["rainfall_mm"],
                                               r["avg_temp_c"], r["promo_running"], r["nearby_event"],
                                               r["is_holiday"], r["dinagyang_period"], r["school_in_session"],
                                               r["lag_1"], r["lag_7"], r["roll_mean_7"], r["roll_mean_30"])
                        results.append(round(max(float(model.predict(row)[0]), 0)))
                    except Exception as e:
                        results.append(None)
                        problems.append(f"Row {n + 2}: {e}")
                data.insert(2, "predicted_cups", results)
                done = sum(v is not None for v in results)
                st.success(f"Forecast ready for {done} of {len(data)} rows.")
                if problems:
                    st.warning("Rows skipped:\n\n" + "\n\n".join(problems[:10]))
                st.dataframe(data, width="stretch", hide_index=True)
                st.download_button("Download the forecasts", data.to_csv(index=False), "forecast_results.csv",
                                   "text/csv")
    st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)

# ---------------------------------------------------------------- about tab
with tab_about:
    t = meta["test_metrics"]
    st.markdown(f"""
<div class="panel"><h3>{esc(meta['model_name'])}</h3>
<p>The model adds up the effect of each factor (branch, weekday or weekend, festivals, school days, promotions,
weather, recent sales and the long-term growth trend) to estimate the day's cups. Branch names are one-hot
encoded and numbers are standardized inside the same saved pipeline. It was trained on {esc(meta['trained_on'])}
and tested once on {esc(meta['tested_on'])}, a full year it never saw during training or tuning.</p></div>
<div class="stat-grid">
  <div class="stat"><b>{t['MAE']:.1f}</b><span>MAE: average miss, in cups</span></div>
  <div class="stat"><b>{t['RMSE']:.1f}</b><span>RMSE: like MAE, big misses count more</span></div>
  <div class="stat"><b>{t['R2']:.3f}</b><span>R²: share of daily variation explained</span></div>
  <div class="stat"><b>{t['MAPE (%)']:.1f}%</b><span>MAPE: average miss as a percent</span></div>
</div>""", unsafe_allow_html=True)

    a1, a2 = st.columns([1.1, 1], gap="large")
    with a1:
        st.markdown('<h3 style="font-size:1.15rem;margin-top:18px">Models compared on Jul to Dec 2024</h3>',
                    unsafe_allow_html=True)
        comp = pd.DataFrame(meta["compared_models"]).sort_values("MAE")
        st.dataframe(comp, width="stretch", hide_index=True)
        st.markdown('<p class="hint">The model with the lowest validation MAE was chosen.</p>',
                    unsafe_allow_html=True)
    with a2:
        imp = pd.Series(meta["top_features"])
        scale = imp.max()
        rows = "".join(
            f'<div class="imp-row"><span>{esc(FRIENDLY.get(k, k.replace("branch_", "Branch: ")))}</span>'
            f'<span class="axis"><span class="fill" style="width:{100 * v / scale:.1f}%;display:block"></span></span>'
            f'<span class="val">{v:.1f}</span></div>' for k, v in imp.items())
        st.markdown('<div class="panel" style="margin-top:18px"><h3>What moves the forecast most</h3>'
                    '<p class="hint">Average effect on a 2025 forecast, in cups (SHAP values).</p>'
                    + rows + "</div>", unsafe_allow_html=True)

    st.markdown(f"""
<div class="panel"><h3>Data and limits</h3>
<ul>
<li>{esc(meta['dataset'])}: daily sales of City Proper, Jaro, Mandurriao and Molo from January 2023 to December 2025.</li>
<li>The data is synthetic, so the patterns do not describe real coffee shops.</li>
<li>Forecasts are least accurate on festival and holiday peaks, where the model tends to come in low.</li>
<li>The model needs a branch's recent sales, so it cannot forecast a new branch.</li>
<li>The app collects and stores no personal data (Data Privacy Act of 2012, RA 10173).</li>
<li>Use the forecast to support a manager's judgment, not to replace it.</li>
</ul>
<p class="hint">CS 105 Final Project, ISAT-U College of Computing and Information</p></div>""",
                unsafe_allow_html=True)
    st.markdown(DISCLAIMER_HTML, unsafe_allow_html=True)
