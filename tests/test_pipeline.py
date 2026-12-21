import numpy as np
import pandas as pd
import torch

from aircast import config as C
from aircast.data import (
    FEATURES,
    TARGET_IDX,
    Normalizer,
    build_matrix,
    clean_site,
    window_starts,
)
from aircast.models import build


def fake_site(hours=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2018-01-01", periods=hours, freq="h")
    df = pd.DataFrame(rng.gamma(4, 20, size=(hours, len(C.POLLUTANTS))), index=idx, columns=C.POLLUTANTS)
    df.iloc[50:60, 0] = np.nan          # short gap: interpolated, not counted as observed
    df.iloc[100, 0] = 5000              # impossible reading: dropped
    return df


def test_cleaning_and_matrix():
    logv, obs, _raw = clean_site(fake_site())
    assert not obs[50:60].any() and not obs[100]
    assert logv[C.TARGET].iloc[50:60].notna().all()       # gap filled for model input
    norm = Normalizer()
    norm.fit("x", logv, end="2030-01-01")
    X = build_matrix("x", logv, obs, norm)
    assert X.shape == (400, len(FEATURES)) and np.isfinite(X).all()
    z = norm.ugm3_to_target("x", np.array([80.0]))
    assert np.allclose(norm.target_to_ugm3("x", z), 80.0, atol=1e-3)


def test_windows_stay_inside_split():
    logv, obs, _ = clean_site(fake_site())
    t = window_starts(logv.index.to_numpy(), obs, "2018-01-05", "2018-01-15", 1)
    times = logv.index.to_numpy()
    assert len(t) and (times[t] >= np.datetime64("2018-01-05")).all()
    assert (times[t + C.HORIZON - 1] < np.datetime64("2018-01-15")).all()


def test_models_output_shape():
    x, s = torch.randn(4, C.INPUT_LEN, len(FEATURES)), torch.tensor([0, 1, 2, 0])
    for name in ["lstm", "gru", "patchtst"]:
        m = build(name, len(FEATURES), C.HORIZON, 3, TARGET_IDX, C.INPUT_LEN)
        assert m(x, s).shape == (4, C.HORIZON)


def test_shipped_checkpoints_load_with_weights_only():
    # weights_only=True refuses pickled code, so a tampered .pt file cannot run code on load.
    ckpts = sorted(C.MODELS.glob("*.pt"))
    assert ckpts
    for path in ckpts:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        m = build(path.stem, len(FEATURES), C.HORIZON, len(ckpt["sites"]), TARGET_IDX, C.INPUT_LEN)
        m.load_state_dict(ckpt["state"])
