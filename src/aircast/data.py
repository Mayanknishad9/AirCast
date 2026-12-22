"""Data loading, cleaning, normalisation and windowing.

Any data source (CPCB city files today, KAAI unit sensor logs later) goes through
the same path: an hourly DataFrame per site with columns = config.POLLUTANTS.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C

TIME_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
FEATURES = list(C.POLLUTANTS) + ["pm25_observed"] + TIME_FEATURES
TARGET_IDX = FEATURES.index(C.TARGET)


# ---------------------------------------------------------------- loading

def load_cpcb_hourly(path=C.DATA_RAW, cities=C.CITIES) -> dict[str, pd.DataFrame]:
    """Kaggle 'Air Quality Data in India' city_hour.csv -> {city: hourly frame}."""
    df = pd.read_csv(path, usecols=["City", "Datetime"] + C.POLLUTANTS, parse_dates=["Datetime"])
    df = df[df.City.isin(cities)]
    return {c: g.drop(columns="City").set_index("Datetime").sort_index() for c, g in df.groupby("City")}


def load_sensor_csv(path, column_map: dict, site: str = "KAAI-01", time_col: str = "timestamp"):
    """Adapter for any other logger (e.g. a KAAI unit's ESP32 CSV).

    column_map maps the logger's column names to pollutant names, e.g.
    {"pm25_in": "PM2.5", "no2": "NO2"}. Readings are averaged to hourly;
    pollutants the logger doesn't measure become NaN (the model sees them as missing).
    """
    raw = pd.read_csv(path, parse_dates=[time_col])
    df = raw.rename(columns=column_map).set_index(time_col).sort_index()
    df = df.resample("1h").mean(numeric_only=True)
    for p in C.POLLUTANTS:
        if p not in df:
            df[p] = np.nan
    return {site: df[C.POLLUTANTS]}


# ---------------------------------------------------------------- cleaning

def time_features(idx: pd.DatetimeIndex) -> np.ndarray:
    tau = 2 * np.pi
    h, dow, doy = idx.hour.to_numpy(), idx.dayofweek.to_numpy(), idx.dayofyear.to_numpy()
    return np.stack([
        np.sin(tau * h / 24), np.cos(tau * h / 24),
        np.sin(tau * dow / 7), np.cos(tau * dow / 7),
        np.sin(tau * doy / 365.25), np.cos(tau * doy / 365.25),
    ], axis=1).astype(np.float32)


def clean_site(df: pd.DataFrame):
    """Regular hourly grid, physical clipping, log1p, short-gap interpolation.

    Returns (log-space frame with gaps <= MAX_INTERP_GAP filled,
             boolean mask of genuinely observed PM2.5,
             raw PM2.5 in ug/m3 with NaN where unobserved).
    """
    df = df[~df.index.duplicated()].astype("float64")
    full = pd.date_range(df.index.min().floor("h"), df.index.max().floor("h"), freq="h")
    df = df.reindex(full)
    df = df.clip(lower=0)
    df.loc[df[C.TARGET] > C.PM25_MAX, C.TARGET] = np.nan
    observed = df[C.TARGET].notna().to_numpy()
    raw = df[C.TARGET].to_numpy(np.float32)
    logv = np.log1p(df).interpolate(method="time", limit=C.MAX_INTERP_GAP, limit_area="inside")
    return logv, observed, raw


# ---------------------------------------------------------------- normaliser

class Normalizer:
    """Per-site z-score in log1p space, fitted on the training period only."""

    def __init__(self, stats: dict | None = None):
        self.stats = stats or {}

    def fit(self, site: str, logv: pd.DataFrame, end=C.TRAIN_END):
        part = logv[logv.index < end]
        if part[C.TARGET].notna().sum() < 24 * 30:   # site too new: fall back to all history
            part = logv
        mean, std = part.mean(), part.std().replace(0, 1).fillna(1)
        self.stats[site] = {"mean": mean.fillna(0).to_dict(), "std": std.to_dict()}

    def transform(self, site: str, logv: pd.DataFrame) -> pd.DataFrame:
        s = self.stats[site]
        return (logv - pd.Series(s["mean"])) / pd.Series(s["std"])

    def target_to_ugm3(self, site: str, z: np.ndarray) -> np.ndarray:
        s = self.stats[site]
        return np.clip(np.expm1(z * s["std"][C.TARGET] + s["mean"][C.TARGET]), 0, None)

    def ugm3_to_target(self, site: str, x: np.ndarray) -> np.ndarray:
        s = self.stats[site]
        return (np.log1p(x) - s["mean"][C.TARGET]) / s["std"][C.TARGET]


def build_matrix(site: str, logv: pd.DataFrame, observed: np.ndarray, norm: Normalizer) -> np.ndarray:
    z = norm.transform(site, logv)[C.POLLUTANTS].fillna(0.0).to_numpy(np.float32)
    return np.concatenate([z, observed[:, None].astype(np.float32), time_features(logv.index)], axis=1)


# ---------------------------------------------------------------- windows

def window_starts(times: np.ndarray, observed: np.ndarray, start, end, stride: int) -> np.ndarray:
    """Forecast origins t such that the whole forecast window [t, t+H) lies in [start, end)."""
    L, H = C.INPUT_LEN, C.HORIZON
    T = len(times)
    t = np.arange(L, T - H + 1)
    first, last = times[t], times[t + H - 1]
    ok = (first >= np.datetime64(start)) & (last < np.datetime64(end))
    cs = np.concatenate([[0], np.cumsum(observed)])
    in_obs = (cs[t] - cs[t - L]) / L
    out_obs = (cs[t + H] - cs[t]) / H
    ok &= (in_obs >= C.MIN_INPUT_OBS) & (out_obs >= C.MIN_TARGET_OBS)
    return t[ok][::stride]


SPLITS = {
    "train": (C.TRAIN_START, C.TRAIN_END, C.TRAIN_STRIDE),
    "val": (C.TRAIN_END, C.VAL_END, 3),
    "test": (C.VAL_END, C.TEST_END, 1),
}


def prepare(path=C.DATA_RAW, out=C.PROCESSED):
    out.mkdir(parents=True, exist_ok=True)
    sites = load_cpcb_hourly(path)
    norm = Normalizer()
    meta = {"sites": [], "features": FEATURES, "input_len": C.INPUT_LEN, "horizon": C.HORIZON}
    arrays = {}
    for si, site in enumerate(C.CITIES):
        logv, observed, raw = clean_site(sites[site])
        norm.fit(site, logv)
        X = build_matrix(site, logv, observed, norm)
        times = logv.index.to_numpy()
        arrays[f"X_{si}"], arrays[f"obs_{si}"] = X, observed
        arrays[f"raw_{si}"], arrays[f"times_{si}"] = raw, times.astype("datetime64[h]").astype(np.int64)
        for split, (a, b, stride) in SPLITS.items():
            arrays[f"{split}_{si}"] = window_starts(times, observed, a, b, stride)
        meta["sites"].append(site)
        counts = {s: len(arrays[f"{s}_{si}"]) for s in SPLITS}
        print(f"{site:10s} hours={len(times):6d}  observed={observed.mean():.0%}  windows={counts}")
    meta["normalizer"] = norm.stats
    np.savez_compressed(out / "dataset.npz", **arrays)
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


# ---------------------------------------------------------------- loading prepared data

class Prepared:
    """In-memory view of the prepared dataset."""

    def __init__(self, folder=C.PROCESSED):
        if not (folder / "dataset.npz").exists() or not (folder / "meta.json").exists():
            raise FileNotFoundError(f"no prepared data in {folder}: put city_hour.csv in data/raw/ and run "
                                    'python -c "from aircast.data import prepare; prepare()"')
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        z = np.load(folder / "dataset.npz")
        self.sites = self.meta["sites"]
        self.norm = Normalizer(self.meta["normalizer"])
        n = len(self.sites)
        self.X = [z[f"X_{i}"] for i in range(n)]
        self.obs = [z[f"obs_{i}"] for i in range(n)]
        self.raw = [z[f"raw_{i}"] for i in range(n)]
        self.times = [z[f"times_{i}"].astype("datetime64[h]") for i in range(n)]
        self.index = {
            s: np.concatenate([np.stack([np.full(len(z[f"{s}_{i}"]), i), z[f"{s}_{i}"]], 1) for i in range(n)])
            for s in SPLITS
        }

    def batch(self, idx: np.ndarray):
        """idx: (B, 2) array of (site, origin). Returns x (B,L,F), y (B,H) z-scored, mask (B,H), site (B,)."""
        L, H = C.INPUT_LEN, C.HORIZON
        x = np.stack([self.X[s][t - L:t] for s, t in idx])
        y = np.stack([self.X[s][t:t + H, TARGET_IDX] for s, t in idx])
        m = np.stack([self.obs[s][t:t + H] for s, t in idx])
        return x, y, m, idx[:, 0]

    def truth_ugm3(self, idx: np.ndarray):
        H = C.HORIZON
        return np.stack([self.raw[s][t:t + H] for s, t in idx])   # NaN where unobserved

    def to_ugm3(self, idx: np.ndarray, z: np.ndarray) -> np.ndarray:
        out = np.empty_like(z)
        for i, site in enumerate(self.sites):
            sel = idx[:, 0] == i
            out[sel] = self.norm.target_to_ugm3(site, z[sel])
        return out
