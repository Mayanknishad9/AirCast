# AirCast — 72-hour PM2.5 forecasting for Indian cities

Deep-learning forecaster that reads the last 7 days of hourly air-quality readings and predicts
PM2.5 for each of the next 72 hours. Trained on 5 years of CPCB data from 7 Indian cities and
benchmarked against classical baselines on a held-out year that includes Diwali 2019, the
2019–20 winter smog season and the COVID-19 lockdown.

Built as the forecasting layer for **KAAI**, a microalgae air purifier by Matiyari Technology:
the same pipeline accepts any hourly sensor log through a small adapter (`load_sensor_csv`,
`POST /forecast`), so KAAI units can be plugged in once they log data.

![Forecast error vs lead time](reports/figures/rmse_vs_horizon.png)

## Results

Held-out test year **Jul 2019 – Jun 2020**, 61,000 forecast windows across 7 cities.
Errors in µg/m³ on genuinely observed hours only (interpolated hours are never scored).

| Model | RMSE 24h | RMSE 48h | RMSE 72h | MAE (avg) | AQI-band accuracy @24h | Error reduction vs persistence |
|---|---|---|---|---|---|---|
| Persistence (baseline) | 34.5 | 41.3 | 45.2 | 20.8 | 63.0% | — |
| XGBoost (baseline) | 30.2 | 34.3 | 35.8 | **17.6** | **64.9%** | 17.1% |
| LSTM | 30.2 | 34.2 | 36.0 | 18.4 | 63.2% | 17.0% |
| **GRU (selected)** | **30.1** | **34.2** | **35.8** | 18.0 | 64.1% | **17.3%** |
| PatchTST (Transformer) | 31.3 | 35.9 | 37.8 | 18.2 | 64.4% | 13.2% |

**Findings**

- All learned models cut error 13–17% versus persistence, and the gain grows with lead time
  (−21% RMSE at 72 h for the GRU).
- The GRU was selected on **validation loss** (the test year was never used for choosing).
  It is best on RMSE, but a well-tuned XGBoost on engineered lag features is effectively tied
  (within 0.1 µg/m³ RMSE) and slightly better on MAE. On this dataset the bottleneck is the inputs, not the architecture.
- PatchTST overfit after 4 epochs: with ~29k training windows the Transformer has more capacity
  than the data can support.
- Every model under-predicts extreme smog spikes (600–850 µg/m³ in Delhi, Nov 2019). These are
  driven by stubble burning and weather inversions, and the dataset contains neither weather nor
  fire data. That is the clearest path to improvement (see *Next steps*).
- Error tracks pollution level: 24-h RMSE ranges from 11 µg/m³ (Hyderabad) to 52 µg/m³ (Delhi).

| Diwali 2019 & November smog (Delhi) | Error by city |
|---|---|
| ![](reports/figures/delhi_diwali_2019.png) | ![](reports/figures/rmse_by_city.png) |

## How it works

```
city_hour.csv ──► clean (hourly grid, drop >1000 µg/m³, log1p, fill gaps ≤24 h)
               ──► per-city z-score fitted on training years only
               ──► windows: 168 h history ─► 72 h PM2.5 target  (chronological split)
               ──► models (LSTM | GRU | PatchTST | XGBoost | persistence)
               ──► evaluation on observed hours ─► FastAPI + Streamlit
```

- **Inputs (12 per hour):** PM2.5, NO2, CO, SO2, O3 (log-scaled, per-city normalised), an
  "observed" flag for PM2.5, and hour/day-of-week/day-of-year encoded as sin/cos.
- **Split:** train 2015–2018 · validation Jan–Jun 2019 · test Jul 2019–Jun 2020.
  A window belongs to a split only if its whole 72-h forecast window lies inside it.
- **Loss:** Huber, masked so that interpolated hours never count as targets.
- **RNNs:** 2-layer LSTM/GRU (64 units) → final state + city embedding → MLP → 72 outputs.
- **PatchTST** ([Nie et al., ICLR 2023](https://arxiv.org/abs/2211.14730)): RevIN normalisation,
  24-h patches (stride 12) as tokens, a shared 3-layer Transformer encoder per channel, and a head
  that combines the PM2.5 tokens with a pooled summary of all pollutants.
- **XGBoost:** one model per horizon on lag, rolling-statistic, co-pollutant and calendar features.

## Run it

```bash
pip install -r requirements.txt && pip install -e .
# Download "Air Quality Data in India (2015-2020)" from Kaggle (rohanrao) and put
# city_hour.csv in data/raw/
bash scripts/run_all.sh          # prepare → baselines → 3 deep models → evaluate (~45 min on CPU)
pytest -q                        # unit tests

uvicorn api.main:app --reload    # API docs at http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
```

### API

| Endpoint | What it does |
|---|---|
| `GET /health` | model in use and available cities |
| `GET /forecast/{city}?origin=2019-10-28T00:00` | replay a 72-h forecast from the archive, with actuals |
| `POST /forecast` | forecast from your own ≥168 h of hourly readings (e.g. a KAAI unit) |

```json
POST /forecast
{"profile_city": "Jaipur",
 "readings": [{"time": "2026-10-01T00:00", "PM2.5": 82.0, "NO2": 31.0}, "..."]}
```

Responses include the hourly forecast, an Indian AQI band for every hour, and daily means.

### Docker

```bash
bash scripts/run_all.sh                       # produces data/processed and models/
docker build -t aircast . && docker run -p 8000:8000 aircast
```

## Project layout

```
src/aircast/
  config.py      cities, horizons, split dates, AQI bands
  data.py        loading, cleaning, normalisation, windowing, sensor adapter
  models.py      LSTM/GRU forecaster, PatchTST
  baselines.py   persistence, XGBoost
  train.py       training loop with early stopping
  evaluate.py    metrics, model selection, figures
  predict.py     inference shared by API and dashboard
api/main.py            FastAPI service
app/streamlit_app.py   interactive dashboard
reports/               results.md, results.json, figures/
models/                trained weights and training histories
```

## Next steps

1. **Weather inputs** — wind speed/direction, temperature, humidity and boundary-layer height
   (ERA5 or Open-Meteo); the main driver of the spikes the models miss.
2. **Fire data** — NASA FIRMS active-fire counts over Punjab/Haryana for the Oct–Nov season.
3. **More training windows** — set `TRAIN_STRIDE = 1` in `config.py` on a GPU (6× more data);
   PatchTST in particular is data-limited.
4. **KAAI integration** — log inlet/outlet PM2.5 and CO₂ per unit; fine-tune the GRU on that
   data to forecast purifier load and detect performance drops.

## Data

CPCB hourly city-level readings, via Kaggle: *Air Quality Data in India (2015–2020)* by
Vopani (rohanrao). The raw data is not redistributed in this repository.
