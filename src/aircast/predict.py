"""Inference used by the API and the dashboard."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from . import config as C
from .data import FEATURES, TARGET_IDX, Prepared, build_matrix, clean_site
from .models import build


def aqi_label(v: float) -> str:
    return C.AQI_LABELS[int(np.digitize(v, C.AQI_BINS[1:-1]))]


def _require_observed(observed: np.ndarray) -> None:
    """Same floor as training windows: missing PM2.5 reaches the model as zeros, so reject it."""
    share = float(observed.mean())
    if share < C.MIN_INPUT_OBS:
        raise ValueError(f"need real PM2.5 readings for at least {C.MIN_INPUT_OBS:.0%} of the last "
                         f"{C.INPUT_LEN} hours, got {share:.0%}")


def default_model() -> str:
    f = C.REPORTS / "results.json"
    return json.loads(f.read_text())["best_model"] if f.exists() else "patchtst"


class Forecaster:
    def __init__(self, model_name: str | None = None):
        self.name = model_name or default_model()
        self.data = Prepared()
        ckpt = torch.load(C.MODELS / f"{self.name}.pt", map_location="cpu", weights_only=True)
        self.model = build(self.name, len(FEATURES), C.HORIZON, len(self.data.sites), TARGET_IDX, C.INPUT_LEN)
        self.model.load_state_dict(ckpt["state"])
        self.model.eval()

    @property
    def cities(self):
        return list(self.data.sites)

    def origin_range(self, city: str):
        i = self.data.sites.index(city)
        t = self.data.times[i]
        return pd.Timestamp(t[C.INPUT_LEN]), pd.Timestamp(t[-1])

    @torch.no_grad()
    def _run(self, x: np.ndarray, site: int) -> np.ndarray:
        z = self.model(torch.from_numpy(x[None].astype(np.float32)), torch.tensor([site]))
        return self.data.norm.target_to_ugm3(self.data.sites[site], z.numpy()[0])

    def forecast_city(self, city: str, origin) -> dict:
        """Forecast the 72 h starting at `origin` using the 168 h of CPCB history before it."""
        i = self.data.sites.index(city)
        times = self.data.times[i]
        t = int(np.searchsorted(times, np.datetime64(pd.Timestamp(origin).floor("h"), "h")))
        if t < C.INPUT_LEN or t >= len(times):
            lo, hi = self.origin_range(city)
            raise ValueError(f"origin must be between {lo} and {hi} for {city}")
        _require_observed(self.data.obs[i][t - C.INPUT_LEN:t])
        pred = self._run(self.data.X[i][t - C.INPUT_LEN:t], i)
        hist_t = times[t - C.INPUT_LEN:t]
        fut_t = pd.date_range(pd.Timestamp(times[t]), periods=C.HORIZON, freq="h")
        actual = self.data.raw[i][t:t + C.HORIZON]
        actual = np.concatenate([actual, np.full(C.HORIZON - len(actual), np.nan)])
        return self._package(city, hist_t, self.data.raw[i][t - C.INPUT_LEN:t], fut_t, pred, actual)

    def forecast_history(self, history: pd.DataFrame, profile_city: str = "Delhi") -> dict:
        """Forecast from any user-supplied hourly history (e.g. a KAAI unit's logger).

        `history` needs a DatetimeIndex and any subset of config.POLLUTANTS (PM2.5 required),
        covering at least the last 168 hours. `profile_city` picks which city's scaling and
        site embedding to borrow - use the nearest city until the device has its own model.
        """
        if C.TARGET not in history:
            raise ValueError("history must contain PM2.5")
        df = history.copy()
        for p in C.POLLUTANTS:
            if p not in df:
                df[p] = np.nan
        df = df[C.POLLUTANTS].sort_index().resample("1h").mean()
        if len(df) < C.INPUT_LEN:
            raise ValueError(f"need at least {C.INPUT_LEN} hours of history, got {len(df)}")
        logv, observed, raw = clean_site(df.iloc[-C.INPUT_LEN:])
        _require_observed(observed)
        X = build_matrix(profile_city, logv, observed, self.data.norm)
        i = self.data.sites.index(profile_city)
        pred = self._run(X, i)
        fut_t = pd.date_range(logv.index[-1] + pd.Timedelta(hours=1), periods=C.HORIZON, freq="h")
        return self._package(profile_city, logv.index.to_numpy(), raw, fut_t, pred, None)

    def _package(self, city, hist_t, hist_v, fut_t, pred, actual):
        def clean(v):
            return None if v is None or np.isnan(v) else round(float(v), 1)
        out = {
            "model": self.name, "city": city,
            "history": [{"time": str(pd.Timestamp(a)), "pm25": clean(b)} for a, b in zip(hist_t, hist_v)],
            "forecast": [{"time": str(a), "pm25": clean(b), "aqi_band": aqi_label(b),
                          **({"actual": clean(actual[k])} if actual is not None else {})}
                         for k, (a, b) in enumerate(zip(fut_t, pred))],
        }
        daily = [pred[d * 24:(d + 1) * 24].mean() for d in range(C.HORIZON // 24)]
        out["daily_mean"] = [{"day": d + 1, "pm25": clean(v), "aqi_band": aqi_label(v)} for d, v in enumerate(daily)]
        return out


@lru_cache(maxsize=2)
def get_forecaster(model_name: str | None = None) -> Forecaster:
    return Forecaster(model_name)
