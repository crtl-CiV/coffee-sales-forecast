"""Feature engineering shared by the notebook AND the web app.

Keeping this in one file guarantees the app builds features exactly the
same way the model was trained (guide section 4.1, "Model persistence").
"""
import numpy as np
import pandas as pd

BRANCHES = ["City Proper", "Jaro", "Mandurriao", "Molo"]
FIRST_DATE = pd.Timestamp("2023-01-01")  # start of the dataset, used for the trend counter

# Columns the model sees. revenue_php is deliberately NOT here (it is ~cups x 135 -> leakage).
FEATURES = [
    "branch",
    "is_weekend", "is_holiday", "dinagyang_period", "school_in_session",
    "promo_running", "nearby_event",
    "rainfall_mm", "avg_temp_c",
    "month_sin", "month_cos", "dow", "days_since_start",
    "lag_1", "lag_7", "roll_mean_7", "roll_mean_30",
]
CATEGORICAL = ["branch"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
TARGET = "cups_sold"


def load_data(path):
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["branch", "date"]).reset_index(drop=True)


def add_calendar_features(df):
    """Features that come from the date only (known in advance)."""
    df = df.copy()
    month = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)   # Dec and Jan end up close together
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["dow"] = df["date"].dt.dayofweek                 # 0 = Monday ... 6 = Sunday
    df["days_since_start"] = (df["date"] - FIRST_DATE).dt.days  # captures the yearly growth trend
    return df


def add_lag_features(df):
    """Past sales of the SAME branch. shift(1) makes sure a row never sees its own day's sales."""
    df = df.copy()
    g = df.groupby("branch")[TARGET]
    df["lag_1"] = g.shift(1)                                           # yesterday
    df["lag_7"] = g.shift(7)                                           # same weekday last week
    df["roll_mean_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["roll_mean_30"] = g.transform(lambda s: s.shift(1).rolling(30).mean())
    return df


def build_features(df):
    """Full pipeline for the training data. Drops the first 30 days per branch (lags are empty)."""
    df = add_lag_features(add_calendar_features(df))
    return df.dropna(subset=["lag_1", "lag_7", "roll_mean_7", "roll_mean_30"]).reset_index(drop=True)


def build_single_row(branch, date, rainfall_mm, avg_temp_c, promo_running, nearby_event,
                     is_holiday, dinagyang_period, school_in_session,
                     lag_1, lag_7, roll_mean_7, roll_mean_30):
    """Build one feature row from the web-app form."""
    date = pd.Timestamp(date)
    row = pd.DataFrame([{
        "date": date, "branch": branch,
        "is_weekend": int(date.dayofweek >= 5),
        "is_holiday": int(is_holiday), "dinagyang_period": int(dinagyang_period),
        "school_in_session": int(school_in_session),
        "promo_running": int(promo_running), "nearby_event": int(nearby_event),
        "rainfall_mm": float(rainfall_mm), "avg_temp_c": float(avg_temp_c),
        "lag_1": float(lag_1), "lag_7": float(lag_7),
        "roll_mean_7": float(roll_mean_7), "roll_mean_30": float(roll_mean_30),
    }])
    return add_calendar_features(row)[FEATURES]
