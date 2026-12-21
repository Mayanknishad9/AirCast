"""Forecasting models. All map x (B, L, F) + site id (B,) -> PM2.5 forecast (B, H) in z-space."""
from __future__ import annotations

import torch
from torch import nn


class RNNForecaster(nn.Module):
    """Stacked LSTM/GRU encoder; the final hidden state is decoded into all H steps at once."""

    def __init__(self, n_features, horizon, n_sites, cell="lstm", hidden=64, layers=2, dropout=0.2, site_dim=8):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.site = nn.Embedding(n_sites, site_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden + site_dim, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, horizon)
        )

    def forward(self, x, site):
        out, _ = self.rnn(x)
        return self.head(torch.cat([out[:, -1], self.site(site)], dim=-1))


class PatchTST(nn.Module):
    """PatchTST (Nie et al., ICLR 2023), adapted for a single target with covariates.

    * RevIN: each channel is normalised by its own window mean/std (handles level shifts
      such as winter vs monsoon) and the forecast is de-normalised at the end.
    * Each channel's 168-hour history is cut into overlapping 24-hour patches, which become
      the Transformer's tokens. Channels share one encoder (channel independence).
    * The head reads the target channel's patch tokens, plus a pooled summary of every
      channel (so NO2/CO/O3 inform the PM2.5 forecast), plus a site embedding.
    """

    def __init__(self, n_features, horizon, n_sites, input_len=168, target_idx=0,
                 patch_len=24, stride=12, d_model=64, n_heads=4, layers=3, dropout=0.2, site_dim=8):
        super().__init__()
        self.target_idx, self.patch_len, self.stride = target_idx, patch_len, stride
        self.n_patches = (input_len - patch_len) // stride + 1
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 2, dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.channel_mix = nn.Linear(n_features * d_model, d_model)
        self.site = nn.Embedding(n_sites, site_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.n_patches * d_model + d_model + site_dim, horizon),
        )

    def forward(self, x, site):
        B, _L, F = x.shape
        mean = x.mean(1, keepdim=True)
        std = x.std(1, keepdim=True).clamp_min(1e-3)
        xn = ((x - mean) / std).permute(0, 2, 1)                              # B, F, L
        patches = xn.unfold(-1, self.patch_len, self.stride)                  # B, F, P, patch
        tok = self.embed(patches).reshape(B * F, self.n_patches, -1) + self.pos
        tok = self.encoder(tok).reshape(B, F, self.n_patches, -1)            # B, F, P, D
        target = tok[:, self.target_idx].flatten(1)                           # B, P*D
        mix = self.channel_mix(tok.mean(2).flatten(1))                        # B, D
        y = self.head(torch.cat([target, mix, self.site(site)], dim=-1))      # B, H (RevIN space)
        t = self.target_idx
        return y * std[:, :, t] + mean[:, :, t]


def build(name: str, n_features: int, horizon: int, n_sites: int, target_idx: int, input_len: int):
    if name in ("lstm", "gru"):
        return RNNForecaster(n_features, horizon, n_sites, cell=name)
    if name == "patchtst":
        return PatchTST(n_features, horizon, n_sites, input_len=input_len, target_idx=target_idx)
    raise ValueError(f"unknown model {name}")


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
