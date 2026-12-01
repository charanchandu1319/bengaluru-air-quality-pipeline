import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE = Path(r"D:\Air_Quality_Pipeline")
DB = BASE / "data" / "air_quality.db"
OUT = BASE / "data" / "tableau"
OUT.mkdir(exist_ok=True)

# 1. Load hourly data
with sqlite3.connect(DB) as conn:
    hourly = pd.read_sql_query(
        "SELECT time, pm10, pm2_5, us_aqi FROM aqi_hourly", conn, parse_dates=["time"]
    )
hourly["date"] = hourly["time"].dt.normalize()
hourly["hour"] = hourly["time"].dt.hour

# 2. Daily summary (skip days with fewer than 20 hours, e.g. today)
daily = hourly.groupby("date").agg(
    avg_aqi=("us_aqi", "mean"),
    max_aqi=("us_aqi", "max"),
    avg_pm25=("pm2_5", "mean"),
    avg_pm10=("pm10", "mean"),
    hours=("us_aqi", "count"),
).reset_index()
daily = daily[daily["hours"] >= 20].drop(columns="hours")


def aqi_category(x):
    if x <= 50: return "Good"
    if x <= 100: return "Moderate"
    if x <= 150: return "Unhealthy for Sensitive Groups"
    if x <= 200: return "Unhealthy"
    if x <= 300: return "Very Unhealthy"
    return "Hazardous"


daily["category"] = daily["avg_aqi"].apply(aqi_category)

# 3. Features: use only information available BEFORE the day being predicted
d = daily.set_index("date").asfreq("D")
d[["avg_aqi", "max_aqi", "avg_pm25", "avg_pm10"]] = d[
    ["avg_aqi", "max_aqi", "avg_pm25", "avg_pm10"]
].interpolate(limit=2)


def make_features(frame):
    f = pd.DataFrame(index=frame.index)
    for lag in (1, 2, 3, 7):
        f[f"aqi_lag{lag}"] = frame["avg_aqi"].shift(lag)
    f["aqi_roll7"] = frame["avg_aqi"].shift(1).rolling(7).mean()
    f["pm25_lag1"] = frame["avg_pm25"].shift(1)
    f["day_of_week"] = frame.index.day_of_week
    f["month"] = frame.index.month
    return f


X = make_features(d)
y = d["avg_aqi"]
data = pd.concat([X, y], axis=1).dropna()
X, y = data.drop(columns="avg_aqi"), data["avg_aqi"]

# 4. Time-based split: train on 2023-2025, test on 2026
split = pd.Timestamp("2026-01-01")
X_train, y_train = X[X.index < split], y[y.index < split]
X_test, y_test = X[X.index >= split], y[y.index >= split]
print(f"Train days: {len(X_train)} | Test days: {len(X_test)}")

# 5. Models
baseline = X_test["aqi_lag1"]  # "tomorrow = today"
lin = LinearRegression().fit(X_train, y_train)
rf = RandomForestRegressor(
    n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42
).fit(X_train, y_train)

preds = pd.DataFrame(
    {
        "actual": y_test,
        "baseline_yesterday": baseline,
        "linear_regression": lin.predict(X_test),
        "random_forest": rf.predict(X_test),
    }
)


def metrics(name):
    mae = mean_absolute_error(preds["actual"], preds[name])
    rmse = np.sqrt(mean_squared_error(preds["actual"], preds[name]))
    return round(mae, 2), round(rmse, 2)


print("\nModel comparison on 2026 (lower is better):")
results = []
for name in ["baseline_yesterday", "linear_regression", "random_forest"]:
    mae, rmse = metrics(name)
    results.append({"model": name, "MAE": mae, "RMSE": rmse})
    print(f"  {name:20s} MAE={mae:6.2f}  RMSE={rmse:6.2f}")
results = pd.DataFrame(results)

print("\nRandom forest feature importance:")
print(pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).round(3))

# 6. Forecast for the day after the last complete day
next_date = d.index.max() + pd.Timedelta(days=1)
d_ext = d.reindex(d.index.append(pd.DatetimeIndex([next_date])))
next_X = make_features(d_ext).loc[[next_date]]
next_pred = pd.DataFrame(
    {
        "date": [next_date],
        "random_forest": rf.predict(next_X),
        "linear_regression": lin.predict(next_X),
    }
)
print(f"\nForecast for {next_date.date()}:")
print(next_pred.assign(
    random_forest=next_pred["random_forest"].round(1),
    linear_regression=next_pred["linear_regression"].round(1),
).to_string(index=False))

# 7. Export for Tableau + SQLite
preds.reset_index().rename(columns={"index": "date"}).to_csv(OUT / "predictions.csv", index=False)
daily.to_csv(OUT / "daily_aqi.csv", index=False)
results.to_csv(OUT / "model_results.csv", index=False)
next_pred.to_csv(OUT / "next_day_forecast.csv", index=False)

hourly.groupby("hour", as_index=False)["us_aqi"].mean().rename(
    columns={"us_aqi": "avg_aqi"}
).to_csv(OUT / "hourly_pattern.csv", index=False)

monthly = daily.assign(month=daily["date"].dt.strftime("%Y-%m")).groupby(
    "month", as_index=False
)["avg_aqi"].mean()
monthly.to_csv(OUT / "monthly_avg.csv", index=False)

with sqlite3.connect(DB) as conn:
    preds.reset_index().rename(columns={"index": "date"}).to_sql(
        "predictions", conn, if_exists="replace", index=False
    )
print("\nSaved CSVs to:", OUT)