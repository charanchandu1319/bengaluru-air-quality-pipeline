import requests
import pandas as pd

url = "https://air-quality-api.open-meteo.com/v1/air-quality"
params = {
    "latitude": 12.97,
    "longitude": 77.59,
    "hourly": "pm10,pm2_5,us_aqi",
    "past_days": 7,
    "timezone": "Asia/Kolkata",
}

response = requests.get(url, params=params, timeout=30)
print("Status:", response.status_code)

data = response.json()
df = pd.DataFrame(data["hourly"])
print(df.shape)
print(df.columns.tolist())
print(df.head(5))
print(df.tail(5))
print(df.isna().sum())