"""Score every model on the held-out test year and draw the report figures.

    python -m aircast.evaluate
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .data import Prepared

MODELS = ["persistence", "xgboost", "lstm", "gru", "patchtst"]
LABELS = {"persistence": "Persistence", "daily_naive": "Daily naive", "xgboost": "XGBoost",
          "lstm": "LSTM", "gru": "GRU", "patchtst": "PatchTST"}
DEEP = ["lstm", "gru", "patchtst"]
STYLE = {  # baselines recede in grey; deep models carry the colour
    "persistence": {"color": "#9a9893", "ls": (0, (4, 3)), "lw": 1.6},
    "daily_naive": {"color": "#9a9893", "ls": (0, (1, 2)), "lw": 1.8},
    "xgboost": {"color": "#52514e", "ls": "-", "lw": 1.6},
    "lstm": {"color": "#2a78d6", "ls": "-", "lw": 2},
    "gru": {"color": "#eb6834", "ls": "-", "lw": 2},
    "patchtst": {"color": "#1baf7a", "ls": "-", "lw": 2.4},
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def aqi_class(v):
    return np.digitize(v, C.AQI_BINS[1:-1])


def rmse(p, y):
    ok = ~np.isnan(p) & ~np.isnan(y)
    return float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2))) if ok.any() else float("nan")


def mae(p, y):
    ok = ~np.isnan(p) & ~np.isnan(y)
    return float(np.mean(np.abs(p[ok] - y[ok]))) if ok.any() else float("nan")


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def load(data):
    te = data.index["test"]
    preds = {}
    for m in MODELS:
        f = C.PREDS / f"{m}.npz"
        if f.exists():
            z = np.load(f)
            assert np.array_equal(z["idx"], te), f"{m}: test index mismatch"
            preds[m] = z["pred"]
    return te, data.truth_ugm3(te), preds


def scores(te, y, preds, sites):
    res = {}
    for m, p in preds.items():
        r = {}
        for h in C.EVAL_HORIZONS:
            k = h - 1
            r[f"rmse_{h}h"], r[f"mae_{h}h"] = rmse(p[:, k], y[:, k]), mae(p[:, k], y[:, k])
            ok = ~np.isnan(y[:, k])
            r[f"aqi_acc_{h}h"] = float((aqi_class(p[ok, k]) == aqi_class(y[ok, k])).mean())
        r["rmse_avg"] = float(np.mean([r[f"rmse_{h}h"] for h in C.EVAL_HORIZONS]))
        r["mae_avg"] = float(np.mean([r[f"mae_{h}h"] for h in C.EVAL_HORIZONS]))
        r["rmse_by_city_24h"] = {s: rmse(p[te[:, 0] == i, 23], y[te[:, 0] == i, 23]) for i, s in enumerate(sites)}
        if not np.isnan(p).any():
            r["rmse_curve"] = [rmse(p[:, k], y[:, k]) for k in range(C.HORIZON)]
        res[m] = r
    base = res["persistence"]["rmse_avg"]
    for r in res.values():
        r["skill_vs_persistence"] = 1 - r["rmse_avg"] / base
    return res


def table_md(res):
    rows = ["| Model | RMSE 24h | RMSE 48h | RMSE 72h | MAE avg | AQI-band acc. 24h | Skill vs persistence |",
            "|---|---|---|---|---|---|---|"]
    best = min(res, key=lambda m: res[m]["rmse_avg"])  # bold = lowest test error
    for m in MODELS:
        if m not in res:
            continue
        r = res[m]
        name = f"**{LABELS[m]}**" if m == best else LABELS[m]
        rows.append(f"| {name} | {r['rmse_24h']:.1f} | {r['rmse_48h']:.1f} | {r['rmse_72h']:.1f} | "
                    f"{r['mae_avg']:.1f} | {r['aqi_acc_24h']:.1%} | {r['skill_vs_persistence']:+.1%} |")
    return "\n".join(rows)


def fig_horizon(res):
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=150)
    h = np.arange(1, C.HORIZON + 1)
    for m in MODELS:
        if m in res and "rmse_curve" in res[m]:
            ax.plot(h, res[m]["rmse_curve"], label=LABELS[m], **STYLE[m])
    if "xgboost" in res:
        ax.plot(C.EVAL_HORIZONS, [res["xgboost"][f"rmse_{k}h"] for k in C.EVAL_HORIZONS], "o",
                color=STYLE["xgboost"]["color"], ms=8, mec="white", mew=2, label="XGBoost (24/48/72h)")
    ax.set_xlabel("Hours ahead", color=INK2)
    ax.set_ylabel("RMSE (µg/m³)", color=INK2)
    ax.set_xticks([1, 12, 24, 36, 48, 60, 72])
    ax.set_title("Forecast error vs. lead time — test year Jul 2019–Jun 2020, 7 cities",
                 color=INK, loc="left", fontsize=11)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, ncol=2, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "rmse_vs_horizon.png")
    plt.close(fig)


def series_at_lead(data, te, arr, site, lead):
    """Turn per-origin forecasts into a time series of what was predicted `lead` hours earlier."""
    i = data.sites.index(site)
    sel = te[:, 0] == i
    origin = data.times[i][te[sel, 1]]
    return pd.Series(arr[sel, lead - 1], index=pd.DatetimeIndex(origin + np.timedelta64(lead - 1, "h")))


def fig_event(data, te, y, preds, best, site, start, end, title, fname, lead=24):
    truth = series_at_lead(data, te, y, site, 1)
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    t = truth[start:end]
    ax.plot(t.index, t.values, color=INK, lw=1.4, label="Actual")
    for m in ["persistence", best]:
        if m in preds:
            s = series_at_lead(data, te, preds[m], site, lead)[start:end]
            ax.plot(s.index, s.values, label=f"{LABELS[m]} ({lead}h ahead)", **STYLE[m])
    ax.set_ylabel("PM2.5 (µg/m³)", color=INK2)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(C.FIGURES / fname)
    plt.close(fig)


def fig_cities(res, sites, best):
    show = [m for m in ["persistence", "xgboost", best] if m in res]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    w = 0.8 / len(show)
    x = np.arange(len(sites))
    for j, m in enumerate(show):
        v = [res[m]["rmse_by_city_24h"][s] for s in sites]
        ax.bar(x + (j - (len(show) - 1) / 2) * w, v, w * 0.92, label=LABELS[m], color=STYLE[m]["color"])
    ax.set_xticks(x, sites)
    ax.set_ylabel("RMSE at 24h (µg/m³)", color=INK2)
    ax.set_title("24-hour-ahead error by city", color=INK, loc="left", fontsize=11)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "rmse_by_city.png")
    plt.close(fig)


def main():
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    data = Prepared()
    te, y, preds = load(data)
    res = scores(te, y, preds, data.sites)
    # Model selection uses validation loss only - the test year is never used to choose.
    val = {m: json.loads((C.MODELS / f"{m}_history.json").read_text())["best_val"]
           for m in DEEP if m in res and (C.MODELS / f"{m}_history.json").exists()}
    best = min(val, key=val.get) if val else min(res, key=lambda m: res[m]["rmse_avg"])
    fig_horizon(res)
    fig_cities(res, data.sites, best)
    fig_event(data, te, y, preds, best, "Delhi", "2019-10-15", "2019-11-20",
              "Delhi around Diwali (27 Oct 2019) and the November smog episode", "delhi_diwali_2019.png")
    fig_event(data, te, y, preds, best, "Delhi", "2020-03-01", "2020-04-30",
              "Delhi into the COVID-19 lockdown (from 25 Mar 2020)", "delhi_lockdown_2020.png")
    out = {"best_model": best, "val_loss": val, "n_test_windows": len(te), "models": res}
    (C.REPORTS / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    md = table_md(res)
    (C.REPORTS / "results.md").write_text(
        f"# Test results (Jul 2019 – Jun 2020, {len(te):,} forecast windows, 7 cities)\n\n"
        f"Errors in µg/m³ on genuinely observed hours only. Best deep model: **{LABELS[best]}**.\n\n{md}\n",
        encoding="utf-8")
    print(md)
    return out


if __name__ == "__main__":
    main()
