"""Train a deep model and write its test-set forecasts.

    python -m aircast.train --model patchtst --epochs 15
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from . import config as C
from .data import FEATURES, TARGET_IDX, Prepared
from .models import build, n_params


def masked_huber(pred, y, mask, delta=1.0):
    err = torch.nn.functional.huber_loss(pred, y, reduction="none", delta=delta)
    return (err * mask).sum() / mask.sum().clamp_min(1)


def to_tensors(data: Prepared, idx: np.ndarray):
    x, y, m, s = data.batch(idx)
    return (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m.astype(np.float32)),
            torch.from_numpy(s.astype(np.int64)))


@torch.no_grad()
def predict(model, data: Prepared, idx: np.ndarray, bs=1024) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        x, _, _, s = to_tensors(data, idx[i:i + bs])
        out.append(model(x, s).numpy())
    return np.concatenate(out)


@torch.no_grad()
def evaluate_loss(model, data, idx, bs=1024):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(idx), bs):
        x, y, m, s = to_tensors(data, idx[i:i + bs])
        tot += masked_huber(model(x, s), y, m).item() * len(x)
        n += len(x)
    return tot / n


def train(name: str, epochs=15, bs=256, lr=1e-3, patience=3, threads=None):
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    if threads:
        torch.set_num_threads(threads)
    data = Prepared()
    model = build(name, len(FEATURES), C.HORIZON, len(data.sites), TARGET_IDX, C.INPUT_LEN)
    print(f"{name}: {n_params(model):,} parameters")
    tr, va = data.index["train"], data.index["val"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(tr) // bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    C.MODELS.mkdir(exist_ok=True)
    ckpt = C.MODELS / f"{name}.pt"
    best, bad, history = float("inf"), 0, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        order = np.random.permutation(len(tr))
        for i in range(0, len(order), bs):
            x, y, m, s = to_tensors(data, tr[order[i:i + bs]])
            loss = masked_huber(model(x, s), y, m)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item() * len(x)
        tl, vl = run / len(tr), evaluate_loss(model, data, va)
        history.append({"epoch": ep, "train": tl, "val": vl, "sec": time.time() - t0})
        flag = ""
        if vl < best:
            best, bad, flag = vl, 0, " *"
            torch.save({"name": name, "state": model.state_dict(), "features": FEATURES,
                        "sites": data.sites, "input_len": C.INPUT_LEN, "horizon": C.HORIZON}, ckpt)
        else:
            bad += 1
        print(f"  epoch {ep:2d}  train {tl:.4f}  val {vl:.4f}  ({time.time() - t0:.0f}s){flag}", flush=True)
        if bad >= patience:
            print("  early stop")
            break

    model.load_state_dict(torch.load(ckpt, weights_only=True)["state"])
    te = data.index["test"]
    pred = data.to_ugm3(te, predict(model, data, te))
    C.PREDS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.PREDS / f"{name}.npz", pred=pred.astype(np.float32), idx=te)
    (C.MODELS / f"{name}_history.json").write_text(json.dumps(
        {"params": n_params(model), "best_val": best, "history": history}, indent=1))
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["lstm", "gru", "patchtst"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    train(a.model, a.epochs, a.bs, a.lr, threads=a.threads)
