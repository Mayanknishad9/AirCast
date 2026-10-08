"""Baselines every deep model must beat.

* persistence   - tomorrow looks exactly like the last hour
* daily_naive   - each of the next 3 days repeats the last 24 hours (captures the daily cycle)
* xgboost       - gradient-boosted trees on engineered lag/rolling features, one model per
                  evaluation horizon (24, 48, 72 h)

    python -m aircast.baselines
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb

from . import config as C
from .data import FEATURES, TARGET_IDX, Prepared

TIME_COLS = [FEATURES.index(f) for f in FEATURES if f.endswith(("_sin", "_cos"))]
OTHER_POLL = [FEATURES.index(p) for p in C.POLLUTANTS if p != C.TARGET]


def persistence(data: Prepared, idx):
    x, *_ = data.batch(idx)
    z = np.repeat(x[:, -1:, TARGET_IDX], C.HORIZON, axis=1)
    return data.to_ugm3(idx, z)


def daily_naive(data: Prepared, idx):
    x, *_ = data.batch(idx)
    z = np.tile(x[:, -24:, TARGET_IDX], (1, C.HORIZON // 24))
    return data.to_ugm3(idx, z)


def features(data: Prepared, idx):
    x, *_ = data.batch(idx)
    pm = x[:, :, TARGET_IDX]
    nxt = np.stack([data.X[s][t, TIME_COLS] for s, t in idx])          # calendar of the first forecast hour
    return np.concatenate([
        pm[:, -24:],                                                    # last 24 hourly lags
        pm[:, -168::24],                                                # same hour on each of the last 7 days
        np.stack([pm[:, -24:].mean(1), pm[:, -72:].mean(1), pm.mean(1),
                  pm[:, -24:].std(1), pm[:, -24:].max(1), pm[:, -24:].min(1)], 1),
        x[:, -1, OTHER_POLL], x[:, -24:, OTHER_POLL].mean(1),
        x[:, -168:, FEATURES.index("pm25_observed")].mean(1, keepdims=True),
        nxt, idx[:, :1].astype(np.float32),
    ], axis=1)


def xgboost(data: Prepared, idx_test):
    tr, va = data.index["train"], data.index["val"]
    Xtr, Xva, Xte = features(data, tr), features(data, va), features(data, idx_test)
    _, ytr, mtr, _ = data.batch(tr)
    _, yva, mva, _ = data.batch(va)
    pred = np.full((len(idx_test), C.HORIZON), np.nan, dtype=np.float32)
    for h in C.EVAL_HORIZONS:
        k = h - 1
        model = xgb.XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=6, subsample=0.8,
                                 colsample_bytree=0.8, early_stopping_rounds=50, n_jobs=2,
                                 random_state=C.SEED)
        model.fit(Xtr[mtr[:, k]], ytr[mtr[:, k], k], eval_set=[(Xva[mva[:, k]], yva[mva[:, k], k])],
                  verbose=False)
        z = model.predict(Xte)
        pred[:, k] = data.to_ugm3(idx_test, np.repeat(z[:, None], C.HORIZON, 1))[:, 0]
        print(f"  xgboost h={h}: {model.best_iteration} trees")
    return pred


def main():
    data = Prepared()
    te = data.index["test"]
    C.PREDS.mkdir(parents=True, exist_ok=True)
    for name, fn in [("persistence", persistence), ("daily_naive", daily_naive), ("xgboost", xgboost)]:
        print(name)
        np.savez_compressed(C.PREDS / f"{name}.npz", pred=fn(data, te).astype(np.float32), idx=te)


if __name__ == "__main__":
    main()
