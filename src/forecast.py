"""Shared PM2.5 helpers: cleaning, features, loading saved models, prediction.

Model training and evaluation are done in notebooks/air_quality_analysis.ipynb.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

LAG_HOURS = [0, 1, 2, 5, 11, 23]
TREND = ["pm25_mean6", "pm25_std6", "pm25_max24", "pm25_diff1"]
CORE = ([f"pm25_lag{k}" for k in LAG_HOURS] + ["pm25_mean24"] + TREND
        + ["hour", "dayofweek", "hour_sin", "hour_cos"])
MIN_ROWS = 300
HORIZONS = list(range(1, 25)) 
MODEL_DIR = Path("models")


def model_path(horizon: int) -> Path:
    return MODEL_DIR / f"pm25_h{horizon}.joblib"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Hourly, sorted, de-duplicated numeric table; impossible PM2.5 values removed."""
    if "pm25" not in df.columns or "datetime" not in df.columns:
        raise ValueError("Data needs 'datetime' and 'pm25' columns.")
    d = df.copy()
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
    d = d.sort_values("datetime").drop_duplicates("datetime").set_index("datetime")
    d = d.select_dtypes("number").resample("1h").mean()
    d.loc[(d["pm25"] < 0) | (d["pm25"] > 1000), "pm25"] = np.nan
    return d.interpolate(limit=3)


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    for k in LAG_HOURS:
        X[f"pm25_lag{k}"] = d["pm25"].shift(k)
    X["pm25_mean24"] = d["pm25"].rolling(24, min_periods=12).mean()
    X["pm25_mean6"] = d["pm25"].rolling(6, min_periods=3).mean()
    X["pm25_std6"] = d["pm25"].rolling(6, min_periods=3).std()
    X["pm25_max24"] = d["pm25"].rolling(24, min_periods=12).max()
    X["pm25_diff1"] = d["pm25"].diff(1)
    X["hour"] = d.index.hour
    X["dayofweek"] = d.index.dayofweek
    X["hour_sin"] = np.sin(2 * np.pi * d.index.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * d.index.hour / 24)
    for c in d.columns:
        if c != "pm25" and d[c].notna().mean() >= 0.7:
            X[c] = d[c].ffill(limit=6)
    return X


def available_horizons():
    """Horizons that have a saved model file."""
    hs = []
    for h in HORIZONS:
        if model_path(h).exists():
            hs.append(h)
    return hs


def load_summary():
    p = MODEL_DIR / "summary.csv"
    return pd.read_csv(p) if p.exists() else None


def load_model(horizon: int):
    p = model_path(horizon)
    return joblib.load(p) if p.exists() else None


def _prepare(art, df):
    d = clean(df)
    X = build_features(d)
    missing = [c for c in art["features"] if c not in X.columns]
    X = X.reindex(columns=art["features"]).dropna(subset=CORE)
    if X.empty:
        raise ValueError("Not enough consecutive PM2.5 readings (need about 24 hours) to make a prediction.")
    return X.fillna(art["medians"]), d, missing


def predict_history(art, df):
    """Model predictions for the fetched period, indexed by the time each prediction refers to."""
    X, _, missing = _prepare(art, df)
    p = np.clip(art["model"].predict(X), 0, None)
    return pd.Series(p, index=X.index + pd.Timedelta(hours=art["horizon"])), missing


def forecast_latest(art, df):
    """Forecast from the newest usable hour. Returns (data-as-of time, forecast time, value, missing cols)."""
    X, _, missing = _prepare(art, df)
    last = X.iloc[[-1]]
    v = float(np.clip(art["model"].predict(last)[0], 0, None))
    return last.index[0], last.index[0] + pd.Timedelta(hours=art["horizon"]), v, missing


def pm25_category(v: float):
    """US EPA PM2.5 breakpoints (µg/m³) -> (label, emoji, advice)."""
    if v <= 9.0:
        return "Good", "🟢", "Air quality is satisfactory."
    if v <= 35.4:
        return "Moderate", "🟡", "Unusually sensitive people should limit prolonged outdoor exertion."
    if v <= 55.4:
        return "Unhealthy for sensitive groups", "🟠", "Children, older adults and people with heart or lung conditions should reduce outdoor activity."
    if v <= 125.4:
        return "Unhealthy", "🔴", "Everyone should reduce prolonged outdoor exertion; consider a mask."
    if v <= 225.4:
        return "Very unhealthy", "🟣", "Avoid outdoor activity."
    return "Hazardous", "🟤", "Stay indoors."