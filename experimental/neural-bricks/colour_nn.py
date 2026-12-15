"""Neural texture compression (NTC-style) of the colour/material tiles vs the U1 BC codecs (2026-12-15 test).

The brick tiles are the object's surface colour re-laid per brick facing (U1: ~1.23 texels per texture texel), so
bytes per texel and error carry over from texture space; this test runs in the helmet's UV space, where the
reference maps live, on covered texels only (the UV islands, rasterised from the mesh).

Baseline (U1): base colour BC7 (1 B/texel), normal BC5 (1), roughness+metal BC5 (1), occlusion BC4 (0.5) =
3.5 B/texel, at full and half resolution. Neural: two latent grids (1/4 and 1/8 resolution, C channels, b-bit
quantised) + one MLP (2C + 4 -> 64 -> 64 -> 8) decoding all eight channels together.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CH = {"base": 3, "normal": 2, "rough_metal": 2, "ao": 1}


@dataclass
class NtcConfig:
    """Latent grids as (divisor of the map size, channels, bits); one MLP (features + 8 PE -> H x layers -> 8)."""
    grids: tuple
    H: int = 64
    layers: int = 2
    name: str = ""

    def bytes_per_texel(self) -> float:
        return sum(c * b / 8 / (d * d) for d, c, b in self.grids)

    def label(self) -> str:
        return self.name or "+".join(f"{c}x{b}b/{d}" for d, c, b in self.grids) + f"-H{self.H}"

    @property
    def n_feat(self) -> int:
        return sum(c for _, c, _ in self.grids) + 8

    @property
    def IN(self) -> int:
        return -(-self.n_feat // 8) * 8


def uv_mask(size: int) -> np.ndarray:
    import json

    from PIL import Image, ImageDraw

    import assets as A

    d = A.fetch()
    g = json.loads((d / "SciFiHelmet.gltf").read_text())
    buf = (d / "SciFiHelmet.bin").read_bytes()
    prim = g["meshes"][0]["primitives"][0]

    def acc(i, dt, k):
        a = g["accessors"][i]
        bv = g["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(buf, dt, a["count"] * k, off).reshape(a["count"], k)

    uv = acc(prim["attributes"]["TEXCOORD_0"], np.float32, 2)
    idx = acc(prim["indices"], np.uint32, 1).reshape(-1, 3)
    im = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(im)
    px = (uv % 1.0) * size
    for t in px[idx]:
        dr.polygon([tuple(p) for p in t], fill=255, outline=255)
    m = np.asarray(im) > 0
    # 2-texel dilation: bilinear reads at island edges touch these
    from scipy.ndimage import binary_dilation

    return binary_dilation(m, iterations=2)


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    e = (a.astype(np.float64) - b.astype(np.float64))[mask]
    mse = float(np.mean(e * e))
    return 99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse)


def normal_err_deg(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> dict:
    def n3(x):
        v = x.astype(np.float64) / 127.5 - 1
        z = np.sqrt(np.clip(1 - (v * v).sum(-1), 0, 1))
        return np.concatenate([v, z[..., None]], -1)

    c = np.clip((n3(a) * n3(b)).sum(-1), -1, 1)
    ang = np.degrees(np.arccos(c))[mask]
    return {"normal_deg_mean": float(ang.mean()), "normal_deg_p99": float(np.percentile(ang, 99))}


def score(maps: dict, dec: dict, mask: np.ndarray) -> dict:
    r = {f"psnr_{k}": psnr(maps[k], dec[k], mask) for k in CH}
    r.update(normal_err_deg(maps["normal"], dec["normal"], mask))
    return r


# -- BC baselines (the U1 codecs, bit-exact) ---------------------------------------------------------------------
def _to_blocks(img):
    h, w, c = img.shape
    return img.reshape(h // 4, 4, w // 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(-1, 16, c).astype(np.float32)


def _from_blocks(b, h, w):
    c = b.shape[-1]
    return b.reshape(h // 4, w // 4, 4, 4, c).transpose(0, 2, 1, 3, 4).reshape(h, w, c)


def bc_baseline(maps: dict, half: bool = False) -> tuple[dict, float, float]:
    """Encode+decode every map with the U1 codec; ``half`` = at half resolution, bilinear back up.
    Returns decoded maps, bytes per full-res texel and encode seconds."""
    from orrunfx.unified import blocks as BL

    codec = {"base": (BL.bc7_encode, BL.bc7_decode, 1.0), "normal": (BL.bc5_encode, BL.bc5_decode, 1.0),
             "rough_metal": (BL.bc5_encode, BL.bc5_decode, 1.0),
             "ao": (lambda b: BL.bc4_encode(b[..., 0]), lambda d: BL.bc4_decode(d)[..., None], 0.5)}
    out, bpt, t0 = {}, 0.0, time.perf_counter()
    for k, img in maps.items():
        enc, dec, b = codec[k]
        src = img
        if half:
            src = img.reshape(img.shape[0] // 2, 2, img.shape[1] // 2, 2, -1).mean((1, 3))
        h, w = src.shape[:2]
        d = np.clip(np.round(_from_blocks(dec(enc(_to_blocks(src))), h, w)), 0, 255)
        if half:
            t = torch.tensor(d, dtype=torch.float32).permute(2, 0, 1)[None]
            d = F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
            d = np.clip(np.round(d), 0, 255)
        out[k] = d.astype(np.uint8)
        bpt += b / (4 if half else 1)
    return out, bpt, time.perf_counter() - t0


# -- neural ---------------------------------------------------------------------------------------------------------
class Ntc(nn.Module):
    def __init__(self, cfg: NtcConfig, size: int, device):
        super().__init__()
        self.cfg = cfg
        self.grids = nn.ParameterList([nn.Parameter(torch.randn(1, c, size // d, size // d, device=device) * 0.1)
                                       for d, c, _ in cfg.grids])
        dims = [cfg.n_feat] + [cfg.H] * cfg.layers
        mods = []
        for i in range(cfg.layers):
            mods += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        self.mlp = nn.Sequential(*mods, nn.Linear(cfg.H, 8)).to(device)
        self.size = size
        self.fine = size // min(d for d, _, _ in cfg.grids)
        self.noise = False

    def q(self, g, bits):
        L = 2**bits - 1
        g = torch.clamp(g, -1, 1)
        if self.noise:
            return g + (torch.rand_like(g) - 0.5) * (2 / L)
        return g

    def hard_quantise(self):
        with torch.no_grad():
            for g, (_, _, bits) in zip(self.grids, self.cfg.grids):
                L = 2**bits - 1
                g.copy_(torch.round((torch.clamp(g, -1, 1) + 1) / 2 * L) / L * 2 - 1)

    def forward(self, uv):  # uv (n, 2) in [0, 1]
        grid = (uv * 2 - 1)[None, None]
        fs = [F.grid_sample(self.q(g, b), grid, mode="bilinear", align_corners=False)[0, :, 0].T
              for g, (_, _, b) in zip(self.grids, self.cfg.grids)]
        fr = uv * self.fine - 0.5
        pe = torch.cat([torch.sin(2 * math.pi * fr), torch.cos(2 * math.pi * fr),
                        torch.sin(math.pi * fr), torch.cos(math.pi * fr)], 1)
        return torch.sigmoid(self.mlp(torch.cat(fs + [pe], 1)))


def _target(maps: dict) -> np.ndarray:
    return np.concatenate([maps[k] for k in CH], -1).astype(np.float32) / 255.0


def train_ntc(cfg: NtcConfig, maps: dict, mask: np.ndarray, device, seconds: float = 120.0, steps: int = 8000,
              batch: int = 1 << 18, seed: int = 0) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    dev = torch.device(device)
    size = mask.shape[0]
    tgt = torch.tensor(_target(maps), device=dev).reshape(-1, 8)
    ids = torch.tensor(np.flatnonzero(mask.ravel()), device=dev)
    m = Ntc(cfg, size, dev)
    opt = torch.optim.Adam([{"params": list(m.grids), "lr": 1e-2}, {"params": m.mlp.parameters(), "lr": 2e-3}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(k / steps, 1))))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    s = 0
    for s in range(steps):
        if s >= int(0.7 * steps) or time.perf_counter() - t0 > 0.7 * seconds:
            m.noise = True
        pick = ids[torch.randint(0, len(ids), (batch,), device=dev)]
        uv = torch.stack([(pick % size).float() + 0.5, (pick // size).float() + 0.5], 1) / size
        loss = F.mse_loss(m(uv), tgt[pick])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if time.perf_counter() - t0 > seconds:
            break
    m.noise = False
    m.hard_quantise()
    opt2 = torch.optim.Adam(m.mlp.parameters(), lr=3e-4)
    for _ in range(max(100, (s + 1) // 10)):
        pick = ids[torch.randint(0, len(ids), (batch,), device=dev)]
        uv = torch.stack([(pick % size).float() + 0.5, (pick // size).float() + 0.5], 1) / size
        loss = F.mse_loss(m(uv), tgt[pick])
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        opt2.step()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    # decode the whole map
    with torch.no_grad():
        outs = []
        ys, xs = np.mgrid[0:size, 0:size]
        uv_all = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1).astype(np.float32) / size
        for i in range(0, len(uv_all), 1 << 20):
            outs.append(m(torch.tensor(uv_all[i:i + (1 << 20)], device=dev)).cpu().numpy())
    img = np.clip(np.round(np.concatenate(outs).reshape(size, size, 8) * 255), 0, 255).astype(np.uint8)
    dec, o = {}, 0
    for k, c in CH.items():
        dec[k] = img[..., o:o + c]
        o += c
    n_w = sum(p.numel() for p in m.mlp.parameters())
    info = {"train_s": train_s, "steps": s + 1, "bytes_per_texel": cfg.bytes_per_texel(),
            "mlp_bytes_f16": 2 * n_w, "model": m}
    return dec, info
