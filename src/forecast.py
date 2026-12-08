"""PM2.5 forecasting: cleaning, features, model comparison, saved-model prediction.

Models follow the approved proposal:
  - Linear Regression  -> baseline
  - Decision Tree      -> alternative
  - Random Forest      -> main algorithm
Metrics: MAE, MSE, RMSE, R².
"""
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

LAG_HOURS = [0, 1, 2, 5, 11, 23]  # now, 1h, 2h, 6h, 12h, 24h ago
TREND = ["pm25_mean6", "pm25_std6", "pm25_max24", "pm25_diff1"]
CORE = ([f"pm25_lag{k}" for k in LAG_HOURS] + ["pm25_mean24"] + TREND
        + ["hour", "dayofweek", "hour_sin", "hour_cos"])
MIN_ROWS = 300
HORIZONS = list(range(1, 25))   # one direct model per hour ahead (1-24)
MODEL_DIR = Path("models")


def model_path(horizon: int) -> Path:
    return MODEL_DIR / f"pm25_h{horizon}.joblib"


# ---------- cleaning & features ----------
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
    for c in d.columns:  # other pollutants/weather with decent coverage
        if c != "pm25" and d[c].notna().mean() >= 0.7:
            X[c] = d[c].ffill(limit=6)
    return X


def _scores(name, y, p):
    mse = mean_squared_error(y, p)
    return {"Model": name, "MAE": mean_absolute_error(y, p), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R²": r2_score(y, p)}


# ---------- training ----------
def train_and_evaluate(dfs, horizon: int, save: bool = True) -> dict:
    """Train/compare models on one or many stations' DataFrames (chronological 80/20 split per station)."""
    if isinstance(dfs, pd.DataFrame):
        dfs = [dfs]
    frames = []
    for df in dfs:
        try:
            d = clean(df)
            X = build_features(d)
            X["target"] = d["pm25"].shift(-horizon)
            X = X.dropna(subset=CORE + ["target"])
            if len(X) >= MIN_ROWS:
                frames.append(X)
        except ValueError:
            continue
    if not frames:
        raise ValueError(f"No station has {MIN_ROWS}+ usable hourly rows. Use a longer date range.")

    common = [c for c in frames[0].columns if all(c in f.columns for f in frames)]
    feats = [c for c in common if c != "target"]
    frames = [f[common] for f in frames]

    train = pd.concat([f.iloc[: int(len(f) * 0.8)] for f in frames])
    tests = [f.iloc[int(len(f) * 0.8):] for f in frames]
    test = pd.concat(tests)
    medians = train[feats].median()
    train = train.fillna(medians)
    tests = [t.fillna(medians) for t in tests]
    test = test.fillna(medians)

    candidates = {
        "Linear Regression (baseline)": make_pipeline(StandardScaler(), LinearRegression()),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=120, min_samples_leaf=4, max_features=0.6,
                                               max_depth=18, n_jobs=-1, random_state=42),
    }
    rows = [_scores("Persistence (reference)", test["target"], test["pm25_lag0"])]
    for name, m in candidates.items():
        m.fit(train[feats], train["target"])
        rows.append(_scores(name, test["target"], np.clip(m.predict(test[feats]), 0, None)))
    results = pd.DataFrame(rows)

    ml = results[results["Model"].isin(candidates)]
    best = ml.loc[ml["RMSE"].idxmin(), "Model"]

    # chart data: the station with the longest test period
    t = max(tests, key=len)
    chart = pd.DataFrame({"actual": t["target"],
                          "predicted": np.clip(candidates[best].predict(t[feats]), 0, None)})
    chart.index = chart.index + pd.Timedelta(hours=horizon)

    # refit the best model on all data, then save
    allX = pd.concat([train, test])
    final = candidates[best].fit(allX[feats], allX["target"])
    art = {
        "model": final, "model_name": best, "features": feats, "medians": medians,
        "horizon": horizon, "results": results, "chart": chart,
        "n_records": int(len(allX)), "n_stations": len(frames),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    if save:
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(art, model_path(horizon), compress=3)
    return art


def available_horizons():
    """Horizons that have a saved model file."""
    hs = []
    for h in HORIZONS:
        if model_path(h).exists():
            hs.append(h)
    return hs


def save_summary(artifacts: dict):
    """Small CSV of every model's scores per horizon (used for the accuracy-vs-horizon chart)."""
    MODEL_DIR.mkdir(exist_ok=True)
    rows = []
    for h, a in artifacts.items():
        r = a["results"].copy()
        r.insert(0, "Horizon", h)
        r["Best"] = r["Model"] == a["model_name"]
        rows.append(r)
    pd.concat(rows).to_csv(MODEL_DIR / "summary.csv", index=False)


def load_summary():
    p = MODEL_DIR / "summary.csv"
    return pd.read_csv(p) if p.exists() else None


def load_model(horizon: int):
    p = model_path(horizon)
    return joblib.load(p) if p.exists() else None


# ---------- prediction with a saved model ----------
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
