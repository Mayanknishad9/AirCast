"""API and inference behaviour with the shipped GRU weights and made-up scaling (no CPCB data needed)."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aircast import config as C
from aircast import predict
from aircast.data import Normalizer, Prepared
from api.main import app

client = TestClient(app)


class FakePrepared:
    sites = C.CITIES
    norm = Normalizer({c: {"mean": dict.fromkeys(C.POLLUTANTS, 3.0), "std": dict.fromkeys(C.POLLUTANTS, 1.0)}
                       for c in C.CITIES})


@pytest.fixture(autouse=True)
def fake_data(monkeypatch):
    monkeypatch.setattr(predict, "Prepared", FakePrepared)
    predict.get_forecaster.cache_clear()
    yield
    predict.get_forecaster.cache_clear()


def readings(hours=168, **values):
    times = pd.date_range("2026-01-01", periods=hours, freq="h")
    return [{"time": t.isoformat(), "PM2.5": 80.0, **values} for t in times]


def post(rows):
    return client.post("/forecast", json={"readings": rows})


def test_post_forecast_returns_72_hours():
    res = post(readings())
    assert res.status_code == 200
    body = res.json()
    assert len(body["forecast"]) == C.HORIZON and len(body["daily_mean"]) == 3
    assert body["forecast"][0]["time"] == "2026-01-08 00:00:00"


def test_post_accepts_mixed_timezone_offsets():
    rows = readings()
    rows[0]["time"] += "Z"
    rows[1]["time"] += "+05:30"
    res = post(rows)
    assert res.status_code == 200 and res.json()["history"][0]["time"] == "2026-01-01 00:00:00"


@pytest.mark.parametrize("rows", [
    [],
    readings(100),                                    # too short
    [readings()[0], readings()[-1]],                  # spans 168 h but almost empty
    [{**r, "PM2.5": None} for r in readings()],       # no PM2.5 at all
])
def test_post_rejects_unusable_history(rows):
    assert post(rows).status_code == 422


def test_reading_rejects_infinity():
    res = client.post("/forecast", content='{"readings": [{"time": "2026-01-01T00:00", "NO2": 1e999}]}',
                      headers={"content-type": "application/json"})
    assert res.status_code == 422


def test_archive_forecast_rejects_gap_and_accepts_offset(monkeypatch):
    hours = 400
    times = np.datetime64("2019-07-01T00", "h") + np.arange(hours).astype("timedelta64[h]")
    obs = np.ones(hours, dtype=bool)
    obs[:100] = False
    for name, value in [("times", times), ("obs", obs), ("raw", np.full(hours, 80.0, np.float32)),
                        ("X", np.zeros((hours, 12), np.float32))]:
        monkeypatch.setattr(FakePrepared, name, [value] * len(C.CITIES), raising=False)
    gap = client.get("/forecast/Delhi", params={"origin": "2019-07-08T00:00"})
    assert gap.status_code == 422
    ok = client.get("/forecast/Delhi", params={"origin": "2019-07-15T00:00Z"})
    assert ok.status_code == 200 and ok.json()["forecast"][0]["time"] == "2019-07-15 00:00:00"


def test_missing_prepared_data_is_503(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "Prepared", lambda: Prepared(tmp_path))
    res = client.get("/health")
    assert res.status_code == 503 and "prepare" in res.json()["detail"]
