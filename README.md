# Bengaluru Air Quality: Data Pipeline and Forecast

An end-to-end project that collects hourly air quality data for Bengaluru, stores it in a database, predicts next-day air quality with machine learning, and presents the results in an interactive Tableau dashboard.

**Live dashboard:** https://public.tableau.com/app/profile/charan.chandu/viz/BengaluruAirQualityPipelineandForecast/Dashboard1

![Dashboard](dashboard.png)

## What it does
1. **Extract** (`pipeline.py`): pulls hourly PM10, PM2.5, and US AQI for Bengaluru from the free Open-Meteo Air Quality API.
2. **Transform:** keeps only hours that have already happened (the API also returns forecasts), removes duplicates and empty rows, and standardizes timestamps.
3. **Load:** stores the data in SQLite. The hour is the primary key, so re-running never creates duplicates. Each run fetches only recent days, with a 2-day overlap to pick up revised values.
4. **Monitor:** every run writes row counts, the date range, and missing-value counts to `pipeline.log`; failures are logged too.
5. **Schedule:** configured to run daily with Windows Task Scheduler.
6. **Forecast** (`forecast.py`): predicts each day's average AQI from information available the day before.
7. **Visualize:** a five-chart Tableau Public dashboard.

## Data
- Source: Open-Meteo Air Quality API (model-based estimates, not readings from a ground sensor).
- 34,310 hourly records, from 1 January 2023 to 30 November 2026, with no missing values after cleaning.

## Forecast model
**Target:** next-day average US AQI.
**Features:** AQI from the previous 1, 2, 3, and 7 days, the 7-day rolling average, the previous day's PM2.5, day of week, and month.
**Validation:** time-based split. Trained on 2023 to 2025 (1,089 days) and tested on 2026 (333 days), so the model is always scored on days it has not seen.

| Model | MAE | RMSE |
|---|---|---|
| Yesterday's AQI (baseline) | 10.32 | 14.18 |
| Linear regression | 8.30 | 11.11 |
| Random forest | 7.22 | 10.15 |

The random forest's average error is about 30% lower than the "tomorrow equals today" baseline. The latest forecast (30 November 2026) is an average AQI of about 98 (Moderate).

## Findings
- Average AQI by hour of day varies only a little (roughly 72 to 81), with a slight rise in the evening.
- Yesterday's PM2.5 and AQI are the strongest predictors. They carry almost the same information, because US AQI is calculated mostly from PM2.5.

## How to run
```
pip install requests pandas scikit-learn
python pipeline.py     # first run downloads history; later runs add new hours
python forecast.py     # trains the models and writes CSVs to data/tableau
```
Update the file paths at the top of each script for your machine.

## Limitations
- Air quality values are model-based estimates from the API, not sensor measurements.
- Daily forecasts are for the city as a whole, using a single point (12.97 N, 77.59 E).
- The model uses only past air quality and calendar features. It does not use weather data, which would likely improve it.

## Tools
Python (requests, pandas, scikit-learn), SQLite, Windows Task Scheduler, Tableau Public
