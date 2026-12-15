"""Neural SDF codes for brick stores (U5 "neural detail codes" test, 2026-12-15).

Per level-0 brick a (G+1)^3 lattice of C-channel latents (u8 after training, per-channel affine) spans the brick;
a corner's features are the trilinear mix of its lattice cell, then one small MLP per store maps
[features, local position] -> distance in band units. Trained on the very corners the tracer reads (the f16
apron of the u8 store, 729 per brick, in cells), so the errors here are against the u8 field.

Training runs in PyTorch (CUDA on the 4090, CPU locally). ``decode_np`` mirrors neural.slang bit for bit up to
float rounding (f16 weights, u8 latents), so the CPU error numbers are the ones the Slang tracer sees.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

APRON = 9


@dataclass
class Config:
    G: int  # lattice cells per brick side (1, 2 or 4)
    C: int  # latent channels (multiple of 4)
    H: int  # hidden width
    name: str = ""

    @property
    def L(self) -> int:
        return (self.G + 1) ** 3

    @property
    def IN(self) -> int:  # padded to a multiple of 8 for cooperative vectors
        return -(-(self.C + 3) // 8) * 8

    def bytes_per_brick(self) -> int:
        return self.L * self.C

    def label(self) -> str:
        return self.name or f"G{self.G}C{self.C}H{self.H}"


def corner_weights(G: int) -> np.ndarray:
    """(729, (G+1)^3): trilinear weights of each apron corner (x fastest) on the brick's latent lattice."""
    L1 = G + 1
    W = np.zeros((APRON**3, L1**3), np.float32)
    for c in range(APRON**3):
        p = np.array([c % 9, (c // 9) % 9, c // 81], np.float64)
        u = p * G / 8.0
        i0 = np.minimum(np.floor(u).astype(int), G - 1)
        w = u - i0
        for k in range(8):
            d = np.array([k & 1, (k >> 1) & 1, k >> 2])
            wk = np.prod(np.where(d == 1, w, 1 - w))
            if wk == 0:
                continue
            i = i0 + d
            W[c, i[0] + L1 * (i[1] + L1 * i[2])] += wk
    return W


def corner_pos() -> np.ndarray:
    c = np.arange(APRON**3)
    return np.stack([c % 9, (c // 9) % 9, c // 81], 1).astype(np.float32) * 0.25 - 1.0


class NeuralStore(nn.Module):
    def __init__(self, cfg: Config, n_bricks: int, band: float, sat: float, device):
        super().__init__()
        self.cfg, self.band, self.sat = cfg, band, sat
        self.lat = nn.Parameter(torch.randn(n_bricks, cfg.L, cfg.C, device=device) * 0.1)
        self.l1 = nn.Linear(cfg.C + 3, cfg.H)
        self.l2 = nn.Linear(cfg.H, cfg.H)
        self.l3 = nn.Linear(cfg.H, 1)
        self.to(device)
        self.Wc = torch.tensor(corner_weights(cfg.G), device=device)
        self.pos = torch.tensor(corner_pos(), device=device)

    def mlp(self, f):
        return self.l3(torch.relu(self.l2(torch.relu(self.l1(f))))).squeeze(-1)

    def forward(self, idx, lat=None):
        lat = self.lat[idx] if lat is None else lat
        f = torch.einsum("cl,blk->bck", self.Wc, lat)
        f = torch.cat([f, self.pos.expand(len(f), -1, -1)], -1)
        return self.mlp(f) * self.band


def _loss(pred, tgt, sat):
    w = 1.0 + 8.0 * torch.exp(-tgt.abs())  # the surface matters most
    sat_hi = (tgt >= sat - 1e-3) & (pred >= tgt)
    sat_lo = (tgt <= -sat + 1e-3) & (pred <= tgt)
    e = torch.where(sat_hi | sat_lo, torch.zeros_like(pred), pred - tgt)
    return (w * e * e).mean()


@dataclass
class Trained:
    cfg: Config
    lat_q: np.ndarray  # (n, L, C) uint8
    q: np.ndarray  # (C, 2) scale, offset
    w1: np.ndarray  # (H, IN) f16 (padded)
    w2: np.ndarray
    bias: np.ndarray  # b1, b2, w3, b3 f16
    band: float
    sat: float
    train_s: float = 0.0
    curve: list = field(default_factory=list)  # (seconds, rms near) during training


def quantize(lat: np.ndarray):
    lo = lat.min((0, 1))
    hi = lat.max((0, 1))
    scale = np.maximum(hi - lo, 1e-8) / 255.0
    q = np.clip(np.round((lat - lo) / scale), 0, 255).astype(np.uint8)
    return q, np.stack([scale, lo], 1).astype(np.float32)


def _export(m: NeuralStore, lat_q, q) -> Trained:
    cfg = m.cfg
    w1 = np.zeros((cfg.H, cfg.IN), np.float16)
    w1[:, : cfg.C + 3] = m.l1.weight.detach().cpu().numpy()
    w2 = m.l2.weight.detach().cpu().numpy().astype(np.float16)
    bias = np.concatenate([m.l1.bias.detach().cpu().numpy(), m.l2.bias.detach().cpu().numpy(),
                           m.l3.weight.detach().cpu().numpy().ravel(), m.l3.bias.detach().cpu().numpy()]).astype(np.float16)
    return Trained(cfg, lat_q, q, w1, w2, bias, m.band, m.sat)


def decode_np(t: Trained, bricks: np.ndarray | None = None, chunk: int = 2048) -> np.ndarray:
    """(n, 729) corner distances in cells exactly as neural.slang computes them (f16 weights, u8 latents)."""
    cfg = t.cfg
    Wc = corner_weights(cfg.G)
    pos = corner_pos()
    lat = t.lat_q if bricks is None else t.lat_q[bricks]
    w1 = t.w1.astype(np.float32)[:, : cfg.C + 3]
    w2 = t.w2.astype(np.float32)
    b = t.bias.astype(np.float32)
    H = cfg.H
    out = np.empty((len(lat), APRON**3), np.float32)
    for s in range(0, len(lat), chunk):
        f = np.einsum("cl,blk->bck", Wc, lat[s:s + chunk].astype(np.float32))
        f = f * t.q[:, 0] + t.q[:, 1]
        f = np.concatenate([f, np.broadcast_to(pos, f.shape[:2] + (3,))], -1)
        h = np.maximum(f @ w1.T + b[:H], 0)
        h = np.maximum(h @ w2.T + b[H:2 * H], 0)
        o = h @ b[2 * H:3 * H] + b[3 * H]
        out[s:s + chunk] = np.clip(o * t.band, -t.sat, t.sat)
    return out


def errors(pred: np.ndarray, tgt: np.ndarray, step: float) -> dict:
    """Errors in cells against the u8 field; ``step`` = one u8 quantisation step in cells."""
    e = pred - tgt
    near = np.abs(tgt) < 1.0
    sat = np.abs(tgt) >= tgt.max() - 1e-3
    e_all = np.where(sat & (np.sign(e) == np.sign(tgt)), 0, e)
    flip = near & (np.abs(tgt) > 2 * step) & (np.sign(pred) != np.sign(tgt))
    return {"rms_cells": float(np.sqrt(np.mean(e_all**2))), "rms_near_cells": float(np.sqrt(np.mean(e[near] ** 2))),
            "p99_near_cells": float(np.percentile(np.abs(e[near]), 99)), "max_near_cells": float(np.abs(e[near]).max()),
            "rms_near_u8_steps": float(np.sqrt(np.mean(e[near] ** 2)) / step),
            "sign_flips_near": float(flip.sum() / max(near.sum(), 1))}


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def train(cfg: Config, apron: np.ndarray, band: float, device, seconds: float = 120.0, max_steps: int = 20000,
          batch_bricks: int = 2048, seed: int = 0, log_every: float = 5.0) -> Trained:
    """Fit latents + MLP to the (n, 729) apron (cells). Stops at ``max_steps`` or ``seconds``, then quantises
    the latents to u8 and fine-tunes the MLP on the quantised latents for 10% more steps."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    sat = float(band)  # far corners (coarser-level fill reaches 8 band) only need their sign: clamp to the band
    apron = np.clip(apron, -sat, sat)
    tgt_all = torch.tensor(apron, dtype=torch.float32, device=dev)
    n = len(apron)
    m = NeuralStore(cfg, n, band, sat, dev)
    opt = torch.optim.Adam([{"params": [m.lat], "lr": 2e-2},
                            {"params": list(m.l1.parameters()) + list(m.l2.parameters()) + list(m.l3.parameters()),
                             "lr": 3e-3}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 if s < 0.6 * max_steps else 0.2)
    near = tgt_all.abs() < 1.0
    curve = []
    _sync(dev)
    t0 = time.perf_counter()
    last = -1e9
    step = 0
    for step in range(max_steps):
        idx = torch.randint(0, n, (min(batch_bricks, n),), device=dev) if n > batch_bricks else torch.arange(n, device=dev)
        loss = _loss(m(idx), tgt_all[idx], sat)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        el = time.perf_counter() - t0
        if el - last > log_every:
            _sync(dev)
            with torch.no_grad():
                sub = torch.arange(0, n, max(1, n // 4096), device=dev)
                p = m(sub)
                e = (p - tgt_all[sub])[near[sub]]
                curve.append((time.perf_counter() - t0, float(torch.sqrt((e * e).mean()))))
            last = el
        if el > seconds:
            break
    # quantise latents, then refit the MLP to them
    lat_q, q = quantize(m.lat.detach().cpu().numpy())
    deq = torch.tensor(lat_q.astype(np.float32) * q[:, 0] + q[:, 1], device=dev)
    opt2 = torch.optim.Adam(list(m.l1.parameters()) + list(m.l2.parameters()) + list(m.l3.parameters()), lr=5e-4)
    for _ in range(max(50, (step + 1) // 10)):
        idx = torch.randint(0, n, (min(batch_bricks, n),), device=dev)
        loss = _loss(m(idx, deq[idx]), tgt_all[idx], sat)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        opt2.step()
    _sync(dev)
    t = _export(m, lat_q, q)
    t.train_s = time.perf_counter() - t0
    t.curve = curve + [(t.train_s, float("nan"))]
    t.steps = step + 1
    t._model = m  # kept for the rebake test
    return t


def rebake(t: Trained, apron_new: np.ndarray, dirty: np.ndarray, device, steps: int = 300) -> dict:
    """An edit changed bricks ``dirty``: refit only their latents (MLP frozen, as a shipped decoder would be)
    and re-quantise them with the store's existing scales. Returns time and errors on the dirty bricks."""
    m = t._model
    dev = torch.device(device)
    tgt = torch.tensor(apron_new[dirty], dtype=torch.float32, device=dev)
    lat0 = torch.tensor(t.lat_q[dirty].astype(np.float32) * t.q[:, 0] + t.q[:, 1], device=dev)
    lat = nn.Parameter(lat0.clone())
    opt = torch.optim.Adam([lat], lr=2e-2)
    for p in m.parameters():
        p.requires_grad_(False)
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(steps):
        loss = _loss(m(None, lat), tgt, t.sat)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    _sync(dev)
    fit_s = time.perf_counter() - t0
    for p in m.parameters():
        p.requires_grad_(True)
    lq = np.clip(np.round((lat.detach().cpu().numpy() - t.q[:, 1]) / t.q[:, 0]), 0, 255).astype(np.uint8)
    return {"dirty_bricks": int(len(dirty)), "steps": steps, "fit_s": fit_s, "lat_q": lq}
