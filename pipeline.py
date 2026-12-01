import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE = Path(r"D:\Air_Quality_Pipeline")
DB_PATH = BASE / "data" / "air_quality.db"
LOG_PATH = BASE / "data" / "pipeline.log"

URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
LAT, LON = 12.97, 77.59          # Bengaluru
FIRST_DATE = date(2023, 1, 1)    # how far back the first run goes


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def init_db(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS aqi_hourly (
            time        TEXT PRIMARY KEY,
            pm10        REAL,
            pm2_5       REAL,
            us_aqi      REAL,
            fetched_at  TEXT
        )
    """)
    conn.commit()


def extract(start, end):
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": "pm10,pm2_5,us_aqi",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "Asia/Kolkata",
    }
    response = requests.get(URL, params=params, timeout=60)
    response.raise_for_status()
    return pd.DataFrame(response.json()["hourly"])


def transform(df):
    df["time"] = pd.to_datetime(df["time"])

    # keep only hours that have already happened (the API also returns forecasts)
    df = df[df["time"] <= pd.Timestamp.now().floor("h")]

    # drop hours with no readings at all, and any duplicate hours
    df = df.dropna(subset=["pm10", "pm2_5", "us_aqi"], how="all")
    df = df.drop_duplicates(subset="time")

    df["time"] = df["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["fetched_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # turn NaN into None so SQLite stores NULL
    df = df.astype(object).where(df.notna(), None)
    return df[["time", "pm10", "pm2_5", "us_aqi", "fetched_at"]]


def load(df, conn):
    before = conn.execute("SELECT COUNT(*) FROM aqi_hourly").fetchone()[0]
    conn.executemany(
        "INSERT OR REPLACE INTO aqi_hourly VALUES (?, ?, ?, ?, ?)",
        df.itertuples(index=False, name=None),
    )
    conn.commit()
    after = conn.execute("SELECT COUNT(*) FROM aqi_hourly").fetchone()[0]
    return after - before


def main():
    (BASE / "data").mkdir(exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        init_db(conn)

        last = conn.execute("SELECT MAX(time) FROM aqi_hourly").fetchone()[0]
        if last is None:
            start = FIRST_DATE
            log("First run: downloading full history")
        else:
            # re-fetch the last 2 days, because recent values can be revised
            start = datetime.strptime(last[:10], "%Y-%m-%d").date() - timedelta(days=2)
            log(f"Incremental run from {start}")

        end = date.today()

        raw = extract(start, end)
        log(f"Extracted {len(raw)} rows")

        clean = transform(raw)
        log(f"After cleaning: {len(clean)} rows")

        new_rows = load(clean, conn)
        total, first, latest = conn.execute(
            "SELECT COUNT(*), MIN(time), MAX(time) FROM aqi_hourly"
        ).fetchone()
        log(f"New rows added: {new_rows} | Total: {total} | Range: {first} to {latest}")

        nulls = conn.execute(
            "SELECT SUM(us_aqi IS NULL), SUM(pm2_5 IS NULL), SUM(pm10 IS NULL) FROM aqi_hourly"
        ).fetchone()
        log(f"Missing values (us_aqi, pm2_5, pm10): {nulls}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"PIPELINE FAILED: {e}")
        raise