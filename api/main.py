"""AirCast REST API.

    uvicorn api.main:app --reload
    open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from aircast.predict import get_forecaster

app = FastAPI(title="AirCast", version="1.0",
              description="72-hour PM2.5 forecasts for Indian cities (LSTM / GRU / PatchTST).")


class Reading(BaseModel):
    time: datetime
    pm25: float | None = Field(None, alias="PM2.5")
    no2: float | None = Field(None, alias="NO2")
    co: float | None = Field(None, alias="CO")
    so2: float | None = Field(None, alias="SO2")
    o3: float | None = Field(None, alias="O3")
    model_config = {"populate_by_name": True}


class HistoryRequest(BaseModel):
    readings: list[Reading] = Field(..., description="At least 168 hourly readings, oldest first")
    profile_city: str = Field("Delhi", description="City whose scaling to borrow for this device")


@app.get("/health")
def health():
    f = get_forecaster()
    return {"status": "ok", "model": f.name, "cities": f.cities}


@app.get("/cities")
def cities():
    f = get_forecaster()
    return [{"city": c, "first_origin": str(f.origin_range(c)[0]), "last_origin": str(f.origin_range(c)[1])}
            for c in f.cities]


@app.get("/forecast/{city}")
def forecast_city(city: str, origin: datetime):
    """Replay a forecast from the CPCB archive (e.g. origin=2019-10-25T00:00)."""
    f = get_forecaster()
    if city not in f.cities:
        raise HTTPException(404, f"unknown city; choose from {f.cities}")
    try:
        return f.forecast_city(city, origin)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.post("/forecast")
def forecast_history(req: HistoryRequest):
    """Forecast from your own sensor history (e.g. a KAAI unit's logger)."""
    f = get_forecaster()
    if req.profile_city not in f.cities:
        raise HTTPException(422, f"profile_city must be one of {f.cities}")
    df = pd.DataFrame([r.model_dump(by_alias=True) for r in req.readings]).set_index("time")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    try:
        return f.forecast_history(df, req.profile_city)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
