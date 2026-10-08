# Test results (Jul 2019 – Jun 2020, 60,998 forecast windows, 7 cities)

Errors in µg/m³ on genuinely observed hours only. Best deep model: **GRU**.

| Model | RMSE 24h | RMSE 48h | RMSE 72h | MAE avg | AQI-band acc. 24h | Skill vs persistence |
|---|---|---|---|---|---|---|
| Persistence | 34.5 | 41.3 | 45.2 | 20.8 | 63.0% | +0.0% |
| XGBoost | 30.2 | 34.3 | 35.8 | 17.6 | 64.9% | +17.1% |
| LSTM | 30.2 | 34.2 | 36.0 | 18.4 | 63.2% | +17.0% |
| **GRU** | 30.1 | 34.2 | 35.8 | 18.0 | 64.1% | +17.3% |
| PatchTST | 31.3 | 35.9 | 37.8 | 18.2 | 64.4% | +13.2% |
