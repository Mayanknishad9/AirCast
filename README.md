<div align="center">

# AirCast

### Forecasting India's air pollution 72 hours ahead with deep learning

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**Deep Learning Project · B.Tech CSE (Data Science), Semester V · Manipal University Jaipur**
Author: **Mayank** · Guide: **Dr. Ram Kumar Yadav**

</div>

---

AirCast reads the **last 7 days** of hourly air-quality readings and predicts **PM2.5 for each of the
next 72 hours**. It is trained on 5.5 years of official CPCB data from **7 Indian cities**, compares
**LSTM, GRU and PatchTST (a time-series Transformer)** against strong classical baselines, and is
evaluated on a full held-out year containing Diwali 2019, the 2019–20 winter smog season and the
COVID-19 lockdown. It ships as a **FastAPI service**, a **Streamlit dashboard** and a **Docker** image.

> **Headline:** the GRU cuts 72-hour forecast error by **21%** versus persistence
> (RMSE 35.8 vs 45.2 µg/m³) over 60,998 forecast windows in a year it never saw.

<p align="center"><img src="reports/figures/presentation/window_dark.png" alt="A typical 72-hour forecast for Delhi" width="100%"></p>
<p align="center"><sub>A typical (median-error) Delhi winter forecast: 7 days of input on the left, the GRU's 72-hour forecast (green) against what actually happened (white).</sub></p>

## Contents

- [Why this problem](#why-this-problem)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Quick start](#quick-start)
- [API](#api)
- [Project structure](#project-structure)
- [Limitations and future work](#limitations-and-future-work)
- [KAAI integration](#kaai-integration)

## Why this problem

Between 2015 and 2020, Delhi's PM2.5 averaged **117.7 µg/m³**. It was above India's 24-hour limit
(60 µg/m³) on **72% of days**, and "Severe" (above 250 µg/m³) on **147 days**. Today we react once the
air is already bad. A reliable 1–3 day forecast lets schools, hospitals, citizens and air-purification
systems act *before* a spike.

Pollution is also highly patterned. Seasons, daily cycles and multi-day persistence make it a good fit
for sequence models:

<p align="center"><img src="reports/figures/presentation/seasonality_light.png" alt="Average PM2.5 by month and city" width="80%"></p>
<p align="center"><sub>Average PM2.5 (µg/m³) by month, 2015–2020. Northern winters run 4–5× monsoon levels.</sub></p>

## Dataset

| | |
|---|---|
| Source | Central Pollution Control Board (CPCB), via Kaggle: [Air Quality Data in India (2015–2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) |
| Cities | Delhi, Lucknow, Jaipur, Kolkata, Hyderabad, Chennai, Bengaluru (≥90% PM2.5 coverage) |
| Period | January 2015 – July 2020, hourly |
| Size | 287k hourly records, 94% with a measured PM2.5 value |
| Inputs per hour (12) | PM2.5, NO2, CO, SO2, O3 · a "PM2.5 was measured" flag · hour, weekday and day-of-year as sin/cos |

PM10 is excluded because it is mostly missing for Lucknow and Chennai. The raw data is not
redistributed here. Download `city_hour.csv` into `data/raw/`.

## Method

### Pipeline

```
city_hour.csv
  → clean    hourly grid · readings > 1000 µg/m³ dropped as sensor errors
  → fill     gaps ≤ 24 h interpolated; longer gaps stay missing and flagged
  → scale    log1p, then per-city z-score fitted on training years only
  → window   168 h of input → next 72 h of PM2.5
  → train    LSTM | GRU | PatchTST | XGBoost | persistence
  → evaluate on measured hours only → FastAPI + Streamlit
```

**No fake targets:** interpolated hours may appear in the *input*, but the loss and every metric use
only genuinely measured readings.

### Evaluation split (chronological, never shuffled)

| Split | Period | Forecast windows |
|---|---|---|
| Train | 2015 – 2018 | 28,679 (an origin every 6 h) |
| Validation | Jan – Jun 2019 | 9,975 |
| **Test** | **Jul 2019 – Jun 2020** | **60,998 (every hour)** |

A window belongs to a split only if its whole 72-hour forecast lies inside it. The model is chosen
on **validation loss only**; the test year is never used to choose anything.

### Models

| Model | Type | Details |
|---|---|---|
| Persistence | Baseline | Next 72 h = the last observed hour |
| XGBoost | Baseline | 53 engineered lag, rolling, co-pollutant and calendar features; one model per horizon |
| LSTM / GRU | Deep (RNN) | 2 layers × 64 units → final state + city embedding → MLP → all 72 hours at once (77k–90k params) |
| PatchTST | Deep (Transformer) | [Nie et al., ICLR 2023](https://arxiv.org/abs/2211.14730): RevIN, 24-h patches (stride 12) as tokens, shared 3-layer encoder (4 heads); the head combines PM2.5 tokens, a pooled pollutant summary and a city embedding (217k params) |

**Training:** masked Huber loss · AdamW with a one-cycle schedule (peak LR 1e-3) · batch 256 ·
gradient clipping 1.0 · up to 12 epochs with early stopping (patience 3) · trained on a 2-core CPU.

## Results

Held-out test year, 7 cities. Errors in µg/m³ on measured hours only.

| Model | RMSE 24h | RMSE 48h | RMSE 72h | MAE (avg) | AQI-band accuracy @24h | vs persistence |
|---|---|---|---|---|---|---|
| Persistence | 34.5 | 41.3 | 45.2 | 20.8 | 63.0% | — |
| XGBoost | 30.2 | 34.3 | 35.8 | **17.6** | **64.9%** | −17.1% |
| LSTM | 30.2 | 34.2 | 36.0 | 18.4 | 63.2% | −17.0% |
| **GRU (selected)** | **30.1** | **34.2** | **35.8** | 18.0 | 64.1% | **−17.3%** |
| PatchTST | 31.3 | 35.9 | 37.8 | 18.2 | 64.4% | −13.2% |

<table>
<tr>
<td width="50%"><img src="reports/figures/presentation/horizon_light.png" alt="Error vs hours ahead"></td>
<td width="50%"><img src="reports/figures/presentation/cities_light.png" alt="Error by city"></td>
</tr>
<tr>
<td><sub>Error vs lead time: persistence wins only at hour 1; by day 3 the learned models are ~9 µg/m³ better.</sub></td>
<td><sub>Every city improves. Biggest gains in Chennai (−22%) and Bengaluru (−20%); Delhi is hardest (−10%).</sub></td>
</tr>
</table>

<p align="center"><img src="reports/figures/presentation/diwali_dark.png" alt="Diwali 2019 stress test" width="100%"></p>
<p align="center"><sub>Stress test, Delhi around Diwali 2019 (24-hour-ahead forecasts). The GRU tracks the daily rhythm but under-predicts 600–850 µg/m³ smog spikes.</sub></p>

### Key findings

1. **Inputs beat architecture.** GRU, LSTM and a tuned XGBoost land within 1% of each other. The GRU
   is best on RMSE, but XGBoost is effectively tied (within 0.1 µg/m³) and slightly better on MAE.
2. **Transformers need data.** PatchTST peaked at epoch 4 and then overfit: 217k parameters for 29k
   training windows is too much capacity.
3. **Extreme spikes come from outside the data.** Firecrackers, crop fires and weather inversions drive
   Delhi's worst days, and the dataset contains no weather or fire information.

## Quick start

Needs Python 3.10+. The repository has trained weights but **no data**: every forecast, including one
from your own readings, needs the city scaling built from the Kaggle file below (Kaggle account required).

```bash
git clone https://github.com/Mayanknishad9/AirCast.git
cd AirCast
pip install -r requirements.txt
pip install -e .

# Trained weights are included in models/. To run the dashboard or API, prepare the data once:
#   download city_hour.csv from Kaggle into data/raw/
python -c "from aircast.data import prepare; prepare()"

streamlit run app/streamlit_app.py          # interactive dashboard
uvicorn api.main:app --reload               # API docs at http://127.0.0.1:8000/docs
pytest -q                                   # unit tests
```

Reproduce everything from scratch (about 45 minutes on a CPU):

```bash
bash scripts/run_all.sh     # prepare → baselines → LSTM, GRU, PatchTST → evaluation + figures
```

This overwrites the weights in `models/` and the files in `reports/`.

Docker:

```bash
docker build -t aircast .
docker run -p 8000:8000 -v "$(pwd)/data:/app/data" aircast                       # API
docker run -p 8501:8501 -v "$(pwd)/data:/app/data" aircast \
  streamlit run app/streamlit_app.py --server.address 0.0.0.0                    # dashboard
```

Run the prepare step first so that `data/processed/` exists.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Model in use and available cities |
| `GET /cities` | Each city and the date range you can forecast from |
| `GET /forecast/{city}?origin=2019-10-28T00:00` | Replay a 72-hour forecast from the archive, with actual values |
| `POST /forecast` | Forecast from your own ≥168 hours of hourly readings |

```json
POST /forecast
{
  "profile_city": "Jaipur",
  "readings": [
    {"time": "2026-10-01T00:00", "PM2.5": 82.0, "NO2": 31.0},
    "... at least 168 hourly rows ..."
  ]
}
```

Every response includes the hourly forecast, an Indian AQI band for each hour (Good → Severe) and
daily means.

Status codes: `404` unknown city in the URL; `422` invalid input, under 168 hours of history, or real
PM2.5 for less than 75% of the last 168 hours (the same floor the training windows use); `503` data not
prepared. Timezone offsets are dropped, not converted: send local clock time, as in the CPCB data.

## Project structure

```
AirCast/
├── src/aircast/
│   ├── config.py       cities, horizons, split dates, AQI bands
│   ├── data.py         loading, cleaning, normalisation, windowing, sensor adapter
│   ├── models.py       LSTM/GRU forecaster and PatchTST
│   ├── baselines.py    persistence and XGBoost
│   ├── train.py        training loop with early stopping
│   ├── evaluate.py     metrics, model selection, figures
│   └── predict.py      inference shared by the API and dashboard
├── api/main.py              FastAPI service
├── app/streamlit_app.py     Streamlit dashboard
├── models/                  trained weights (.pt) and training histories
├── reports/                 results.md, results.json, figures/
├── scripts/run_all.sh       end-to-end pipeline
├── tests/                   unit tests
├── Dockerfile
└── requirements.txt
```

## Limitations and future work

- **A research project, not a health warning system.** Do not use it for health or safety decisions.
- **Seven cities only.** Your own readings are scaled with the statistics of the `profile_city` you pick;
  accuracy on other places or sensors has not been measured.
- **Big spikes are under-predicted** (see the Diwali figure above).
- **The API has no authentication or rate limit.** Do not expose it to the internet as it is.

- **No weather or fire data.** Adding wind, temperature, humidity and boundary-layer height (ERA5 or
  Open-Meteo) and NASA FIRMS crop-fire counts is the clearest route to catching extreme spikes.
- **CPU-limited training.** Set `TRAIN_STRIDE = 1` in `config.py` on a GPU for 6× more training
  windows; PatchTST in particular is data-limited.
- **Data ends in mid-2020.** The models should be retrained on recent CPCB data before real-world use.

## KAAI integration

AirCast was built as the forecasting layer for **KAAI**, a microalgae air purifier by Matiyari
Technology. A sensor adapter (`aircast.data.load_sensor_csv`) reads a logger's CSV into hourly data, and
`POST /forecast` accepts hourly readings as JSON. Forecasting purifier load and flagging performance
drops are ideas for later; no code for them exists here.

## Acknowledgements

- Guide: **Dr. Ram Kumar**, Manipal University Jaipur
- Data: Central Pollution Control Board, compiled on Kaggle by Vopani (rohanrao)
- PatchTST: Nie, Nguyen, Sinthong and Kalagnanam, *A Time Series is Worth 64 Words*, ICLR 2023

## License

Released under the [MIT License](LICENSE).
