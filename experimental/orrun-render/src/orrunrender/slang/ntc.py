# SPDX-License-Identifier: GPL-3.0-or-later
"""Neural texture low-memory tier: a brick store's surface tiles as neural texture compression (NTC).

The renderer's texel tiles hold colour (RGBA8), roughness + metal, occlusion and the normal (f16): 14 bytes a
texel in VRAM. The neural tier keeps instead, per (brick, facing) tile, three 4-bit latent grids at 1/2, 1/4 and
1/8 of the tile resolution with 4, 8 and 16 channels (0.875 bytes a texel at r = 8), and one small MLP per store
(features + 8 positional terms -> 96 -> 96 -> 8) that decodes all eight values at a shading point: 16x less
memory, at about 41.7 dB base colour / 36.1 dB normals on the SciFi helmet where full BC is 51.9 / 44.3 and
half-resolution BC 35.4 / 28.9 (config E of the 2026-12-15 tuning pass, judges/2026-12-15/neural-bricks/
NTC-TUNING.md). Full tiles stay the default; this is the tier for very large scenes, distant assets and film scenes
over the VRAM budget (``SlangRenderer(textures="neural" | "auto")``).

The latent grids are tiles like the texel tiles, read across brick borders from the neighbour's tile of the same
facing exactly as the bilinear tile filter reads texels (``field_tiles.filter_taps``), so the decoded surface has
no tile seams and needs no atlas. The bake trains on the GPU in Slang (``ntc_train.slang``; no PyTorch), a few
minutes a store on a 4090, and is cached by content (:func:`model_for`).

The numpy decoder here (:func:`decode_reference`) is the reference the GPU decoder (``ntc.slang``, ``field.slang``
``ntc_prime``) and the trainer are tested against.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# config E (ntc_cfg.slang: keep in step)
GRIDS = ((2, 4), (4, 8), (8, 16))  # (divisor of the tile resolution, channels)
NF = sum(c for _, c in GRIDS)
IN = 40
H = 96
OUT = 8
W1, W2 = 0, H * IN
W3 = W2 + H * H
B1 = W3 + OUT * H
B2 = B1 + H
B3 = B2 + H
WN = B3 + 32
CHANNELS = ("colour", "roughmetal", "occlusion", "normal")  # field_layout.CHANNELS
WIDTHS = (3, 2, 1, 2)  # values each channel gives the network (colour rgb, roughness metal, occlusion, normal xy)
TEXEL_BYTES = 14  # the texel tier in VRAM: RGBA8 + roughness, metal, occlusion, normal x, y as f16
VERSION = 3  # of the bake (cache key); 2: trained at any in-tile point against the bilinear read; 3: integer texel draw
ROW = 2097152  # ntc_train.slang ROW


@dataclass
class TrainSettings:
    """The bake's schedule (the tuning pass: 60k steps, cosine decay to 5%, quantisation noise for the last 30%,
    then 10% more steps of MLP-only fine-tuning on the hard-quantised latents)."""

    steps: int = 60000
    batch: int = 1 << 16
    lr_latent: float = 1e-2
    lr_mlp: float = 2e-3
    lr_fine: float = 3e-4
    seed: int = 0

    def key(self) -> str:
        return f"{self.steps}-{self.batch}-{self.lr_latent}-{self.lr_mlp}-{self.lr_fine}-{self.seed}"


@dataclass
class NtcModel:
    """One store's neural tiles: latents (per grid, (ntiles, res, res, C) uint8 0..15) and the MLP (float16,
    W1 (H, IN), W2 (H, H), W3 (OUT, H), b1, b2, b3)."""

    r: int
    res: tuple
    latents: list
    w: dict
    info: dict = field(default_factory=dict)

    @property
    def ntiles(self) -> int:
        return int(self.latents[0].shape[0])

    def latent_bytes(self) -> int:
        return sum(int(np.prod(q.shape)) for q in self.latents) // 2

    def nbytes(self) -> int:
        """VRAM bytes: 4-bit latents + the MLP in f16."""
        return self.latent_bytes() + 2 * WN

    def bytes_per_texel(self) -> float:
        return self.latent_bytes() / max(self.ntiles * self.r * self.r, 1)

    def save(self, path: Path) -> None:
        a = {f"lat{g}": q for g, q in enumerate(self.latents)}
        a.update({f"w_{k}": v for k, v in self.w.items()})
        a["meta"] = np.frombuffer(repr({"r": self.r, "res": list(self.res), "info": self.info}).encode(), np.uint8)
        buf = io.BytesIO()
        np.savez_compressed(buf, **a)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(buf.getvalue())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "NtcModel":
        import ast

        with np.load(path) as z:
            meta = ast.literal_eval(bytes(z["meta"]).decode())
            lat = [z[f"lat{g}"] for g in range(len(GRIDS))]
            w = {k[2:]: z[k] for k in z.files if k.startswith("w_")}
        return cls(int(meta["r"]), tuple(meta["res"]), lat, w, meta.get("info", {}))


def grid_res(r: int) -> tuple:
    return tuple(max(1, r // d) for d, _ in GRIDS)


# -- the store's tiles --------------------------------------------------------------------------------------------
def tile_list(bs, level: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Every tile's brick row and facing, in tile order."""
    lv = bs.levels[level]
    mask = lv.facing.astype(np.int64)
    rows, fs = [], []
    for f in range(6):
        has = np.nonzero((mask >> f) & 1)[0]
        rows.append(has)
        fs.append(np.full(len(has), f, np.int64))
    rows, fs = np.concatenate(rows), np.concatenate(fs)
    below = np.zeros(len(rows), np.int64)
    for k in range(6):
        below += ((mask[rows] >> k) & 1) * (k < fs)
    t = lv.tile_first.astype(np.int64)[rows] + below
    order = np.argsort(t, kind="stable")
    assert np.array_equal(t[order], np.arange(lv.ntiles)), "tile numbering"
    return rows[order], fs[order]


def neighbour_table(bs, level: int = 0) -> np.ndarray:
    """(ntiles, 9) int32: the tile of the same facing at (du, dv) in -1..1 (index (dv + 1) * 3 + du + 1), -1 none:
    the GPU's ``nb_tile`` (field_tiles.neighbour_tile)."""
    from .. import field_tiles as FT

    rows, fs = tile_list(bs, level)
    coord = bs.levels[level].coord[rows]
    out = np.full((len(rows), 9), -1, np.int64)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            k = (dv + 1) * 3 + du + 1
            if du == 0 and dv == 0:
                out[:, k] = np.arange(len(rows))
                continue
            n = len(rows)
            out[:, k] = FT.neighbour_tile(bs, coord, fs, np.full(n, du), np.full(n, dv), level)
    return out.astype(np.int32)


def eligible(bs, level: int = 0) -> str:
    """'' if the store's tiles can go neural, else why not."""
    lv = bs.levels[level]
    if lv.facing is None or lv.ntiles == 0:
        return "no tiles"
    rs = {bs.channels[n].r for n in CHANNELS if n in bs.channels and n in lv.tiles}
    if not rs:
        return "none of colour, roughmetal, occlusion, normal"
    if len(rs) > 1:
        return f"its channels have different tile sizes {sorted(rs)}"
    return ""


def targets(bs, level: int = 0) -> tuple[np.ndarray, np.ndarray, int]:
    """Per texel the 8 values the network learns (0..1, as stored bytes / 255) in (tile, texel) order, the channel
    weights (0 where the store lacks a channel) and the tile resolution."""
    from .. import field_tiles as FT

    why = eligible(bs, level)
    if why:
        raise ValueError(f"neural tiles: {why}")
    lv = bs.levels[level]
    r = next(bs.channels[n].r for n in CHANNELS if n in bs.channels and n in lv.tiles)
    n = lv.ntiles * r * r
    tgt = np.zeros((n, OUT), np.float32)
    chw = np.zeros(OUT, np.float32)
    o = 0
    for name, wd in zip(CHANNELS, WIDTHS):
        if name in bs.channels and name in lv.tiles:
            t = np.asarray(FT.texels(bs, name, level), np.float32)
            tgt[:, o:o + wd] = np.clip(t.reshape(n, -1)[:, :wd] / 255.0, 0.0, 1.0)
            chw[o:o + wd] = 1.0
        o += wd
    return tgt, chw, r


# -- the reference decoder ----------------------------------------------------------------------------------------
def positional(uv: np.ndarray, res0: int) -> np.ndarray:
    fr = uv * res0 - 0.5
    return np.stack([np.sin(2 * np.pi * fr[:, 0]), np.sin(2 * np.pi * fr[:, 1]), np.cos(2 * np.pi * fr[:, 0]),
                     np.cos(2 * np.pi * fr[:, 1]), np.sin(np.pi * fr[:, 0]), np.sin(np.pi * fr[:, 1]),
                     np.cos(np.pi * fr[:, 0]), np.cos(np.pi * fr[:, 1])], 1)


def features(lat: list, res: tuple, nbt: np.ndarray, t: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """(m, IN) network inputs at in-tile coords ``uv`` of tiles ``t``; ``lat`` per grid (ntiles, res, res, C) in
    -1..1."""
    t = np.asarray(t, np.int64)
    m = len(t)
    out = np.zeros((m, IN))
    off = 0
    for g, (rg, (_, nc)) in enumerate(zip(res, GRIDS)):
        x = uv[:, 0] * rg - 0.5
        y = uv[:, 1] * rg - 0.5
        fx, fy = np.floor(x), np.floor(y)
        tx, ty = x - fx, y - fy
        for q in range(4):
            ix = fx.astype(np.int64) + (q & 1)
            iy = fy.astype(np.int64) + (q >> 1)
            du, dv = np.floor_divide(ix, rg), np.floor_divide(iy, rg)
            tt = nbt[t, (dv + 1) * 3 + du + 1].astype(np.int64)
            lx, ly = ix - du * rg, iy - dv * rg
            miss = tt < 0
            tt = np.where(miss, t, tt)
            lx = np.where(miss, np.clip(ix, 0, rg - 1), lx)
            ly = np.where(miss, np.clip(iy, 0, rg - 1), ly)
            w = (tx if q & 1 else 1 - tx) * (ty if q >> 1 else 1 - ty)
            out[:, off:off + nc] += w[:, None] * lat[g][tt, ly, lx]
        off += nc
    out[:, NF:NF + 8] = positional(uv, res[0])
    return out


def mlp(w: dict, x: np.ndarray) -> np.ndarray:
    f = {k: np.asarray(v, np.float64) for k, v in w.items()}
    h1 = np.maximum(x @ f["W1"].T + f["b1"], 0.0)
    h2 = np.maximum(h1 @ f["W2"].T + f["b2"], 0.0)
    return 1.0 / (1.0 + np.exp(-(h2 @ f["W3"].T + f["b3"])))


def bilinear_read(tgt: np.ndarray, r: int, nbt: np.ndarray, t: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """(m, 8) the full tier's bilinear read of the texels (``targets`` rows) at in-tile ``uv`` of tiles ``t``, across
    brick borders (tile_read's "bilinear" filter): what the network learns at every point."""
    grid = [tgt.reshape(-1, r, r, OUT)]
    t = np.asarray(t, np.int64)
    out = np.zeros((len(t), OUT))
    x = uv[:, 0] * r - 0.5
    y = uv[:, 1] * r - 0.5
    fx, fy = np.floor(x), np.floor(y)
    tx, ty = x - fx, y - fy
    for q in range(4):
        ix = fx.astype(np.int64) + (q & 1)
        iy = fy.astype(np.int64) + (q >> 1)
        du, dv = np.floor_divide(ix, r), np.floor_divide(iy, r)
        tt = nbt[t, (dv + 1) * 3 + du + 1].astype(np.int64)
        lx, ly = ix - du * r, iy - dv * r
        miss = tt < 0
        tt = np.where(miss, t, tt)
        lx = np.where(miss, np.clip(ix, 0, r - 1), lx)
        ly = np.where(miss, np.clip(iy, 0, r - 1), ly)
        w = (tx if q & 1 else 1 - tx) * (ty if q >> 1 else 1 - ty)
        out += w[:, None] * grid[0][tt, ly, lx]
    return out


def score_between(model: NtcModel, tgt: np.ndarray, chw: np.ndarray, nbt: np.ndarray, n: int = 200_000,
                  seed: int = 0) -> dict:
    """``score`` at random points inside the tiles (not texel centres), against the full tier's bilinear read."""
    rng = np.random.default_rng(seed)
    t = rng.integers(0, model.ntiles, n)
    uv = rng.random((n, 2))
    out = {}
    dec = np.concatenate([decode_reference(model, nbt, t[k:k + 50_000], uv[k:k + 50_000]) for k in range(0, n, 50_000)])
    ref = bilinear_read(tgt, model.r, nbt, t, uv)
    out.update(score(dec, ref, chw))
    return out


def dequantise(model: NtcModel) -> list:
    return [q.astype(np.float64) * (2.0 / 15.0) - 1.0 for q in model.latents]


def decode_reference(model: NtcModel, nbt: np.ndarray, t: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """(m, 8) decoded values 0..1 at in-tile coords ``uv`` of tiles ``t`` (what the GPU's ``ntc_prime`` gives)."""
    return mlp(model.w, features(dequantise(model), model.res, nbt, t, np.asarray(uv, np.float64)))


def texel_uv(r: int, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.asarray(i, np.int64)
    t = i // (r * r)
    k = i % (r * r)
    return t, (np.stack([k % r, k // r], 1) + 0.5) / r


def channel(values: np.ndarray, name: str) -> np.ndarray:
    """A channel's 8-bit-scale values (0..255, like the store's texels) out of decoded 0..1 rows."""
    o = sum(WIDTHS[:CHANNELS.index(name)])
    return values[:, o:o + WIDTHS[CHANNELS.index(name)]] * 255.0


# -- the bake -----------------------------------------------------------------------------------------------------
_HERE = Path(__file__).parent


class NtcTrainer:
    """Trains one store's model on a SlangPy device (``ntc_train.slang``)."""

    def __init__(self, dev):
        import slangpy as spy

        self.spy = spy
        self.dev = dev
        self.k = {e: dev.create_compute_kernel(dev.load_program("ntc_train.slang", [e]))
                  for e in ("fwd_bwd", "wgrad", "adam", "quantise", "decode_all")}

    def _buf(self, a):
        spy = self.spy
        a = np.ascontiguousarray(a)
        return self.dev.create_buffer(usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access,
                                      data=a.reshape(-1).view(np.uint8) if a.size else np.zeros(4, np.uint8))

    def _zeros(self, n, dt=np.float32):
        return self._buf(np.zeros(max(int(n), 1), dt))

    def train(self, tgt: np.ndarray, chw: np.ndarray, r: int, nbt: np.ndarray, cfg: TrainSettings | None = None,
              log=lambda _s: None) -> NtcModel:
        cfg = cfg or TrainSettings()
        rng = np.random.default_rng(cfg.seed)
        ntiles = len(nbt)
        res = grid_res(r)
        n = ntiles * r * r
        lat0, nlat = [], 0
        for rg, (_, nc) in zip(res, GRIDS):
            lat0.append(nlat)
            nlat += ntiles * rg * rg * nc
        lat = (rng.standard_normal(nlat) * 0.1).astype(np.float32)
        # torch.nn.Linear's init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weights and biases
        w = []
        for rows, fan in ((H, IN), (H, H), (OUT, H)):
            b = 1.0 / math.sqrt(fan if fan != IN else NF + 8)
            m = rng.uniform(-b, b, (rows, fan + 1)).astype(np.float32)
            if fan == IN:
                m[:, NF + 8:IN] = 0.0  # padding inputs (always 0)
            w.append(m.ravel())
        w = np.concatenate(w)
        B = int(cfg.batch)
        bufs = {"g_lat": self._buf(lat), "g_lat_grad": self._zeros(nlat), "g_nbt": self._buf(nbt.astype(np.int32)),
                "g_tgt": self._buf(tgt.astype(np.float32)), "g_chw": self._buf(chw.astype(np.float32)),
                "g_w": self._buf(w), "g_x": self._zeros(B * IN), "g_h1": self._zeros(B * H), "g_h2": self._zeros(B * H),
                "g_d1": self._zeros(B * H), "g_d2": self._zeros(B * H), "g_d3": self._zeros(B * OUT),
                "g_loss": self._zeros(B), "g_out": self._zeros(1)}
        wgrad = self._zeros(len(w))
        mom = {"lat": (self._zeros(nlat), self._zeros(nlat)), "w": (self._zeros(len(w)), self._zeros(len(w)))}
        common = {"g_res": self.spy.int4(*res, 0), "g_lat0": self.spy.int4(*lat0, 0), "g_r": int(r), "g_n": int(n),
                  "g_batch": B}
        steps = int(cfg.steps)
        fine = max(100, steps // 10)
        layers = ((0, H, IN, "g_d1", "g_x"), (H * (IN + 1), H, H, "g_d2", "g_h1"),
                  (H * (IN + 1) + H * (H + 1), OUT, H, "g_d3", "g_h2"))
        slices = max(1, min(64, B // 1024))
        slice_n = -(-B // slices)
        t0 = time.perf_counter()
        losses = []

        def lr_at(s):
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0)))

        def adam(enc, p, g, mm, count, lr, s):
            self.k["adam"].dispatch(self._grid(count, 256), vars={
                "g_p": p, "g_g": g, "g_m1": mm[0], "g_m2": mm[1], "g_count": int(count), "g_lr": float(lr),
                "g_bc1": float(1 - 0.9 ** s), "g_bc2": float(1 - 0.999 ** s)}, command_encoder=enc)

        total = steps + fine
        chunk = 50
        s = 0
        quantised = False
        while s < total:
            enc = self.dev.create_command_encoder()
            for _ in range(min(chunk, total - s)):
                if s == steps and not quantised:  # hard-quantise the latents, then the MLP alone
                    self.k["quantise"].dispatch(self._grid(nlat, 256), vars={"g_p": bufs["g_lat"], "g_count": nlat},
                                                command_encoder=enc)
                    quantised = True
                mode = 2 if s >= steps else (1 if s >= int(0.7 * steps) else 0)
                self.k["fwd_bwd"].dispatch([B, 1, 1], vars={**bufs, **common, "g_seed": int(s * 2654435761 % (1 << 32)),
                                                            "g_mode": mode, "g_first": 0}, command_encoder=enc)
                for off, M, N, d, a in layers:
                    self.k["wgrad"].dispatch([-(-(N + 1) // 16) * 16, -(-M // 16) * 16, slices], vars={
                        "g_gD": bufs[d], "g_gA": bufs[a], "g_grad": wgrad, "g_M": M, "g_N": N, "g_goff": off,
                        "g_slice": slice_n, "g_batch": B}, command_encoder=enc)
                if mode < 2:
                    adam(enc, bufs["g_lat"], bufs["g_lat_grad"], mom["lat"], nlat, cfg.lr_latent * lr_at(s), s + 1)
                    adam(enc, bufs["g_w"], wgrad, mom["w"], len(w), cfg.lr_mlp * lr_at(s), s + 1)
                else:
                    adam(enc, bufs["g_w"], wgrad, mom["w"], len(w), cfg.lr_fine, s - steps + 1)
                s += 1
            self.dev.submit_command_buffer(enc.finish())
            if s % 1000 < chunk or s >= total:
                ls = bufs["g_loss"].to_numpy().view(np.float32)[:B]
                losses.append((s, float(ls.mean()) / max(float(chw.sum()), 1.0)))
                log(f"ntc step {s}/{total}: mse {losses[-1][1]:.3e} ({time.perf_counter() - t0:.0f} s)")
        self.dev.wait()
        train_s = time.perf_counter() - t0
        lat = bufs["g_lat"].to_numpy().view(np.float32)[:nlat].astype(np.float64)
        wv = bufs["g_w"].to_numpy().view(np.float32)[:len(w)]
        q = []
        for g, (rg, (_, nc)) in enumerate(zip(res, GRIDS)):
            a = lat[lat0[g]:lat0[g] + ntiles * rg * rg * nc]
            q.append(np.clip(np.round((a + 1.0) * 7.5), 0, 15).astype(np.uint8).reshape(ntiles, rg, rg, nc))
        m1 = wv[:H * (IN + 1)].reshape(H, IN + 1)
        m2 = wv[H * (IN + 1):H * (IN + 1) + H * (H + 1)].reshape(H, H + 1)
        m3 = wv[H * (IN + 1) + H * (H + 1):].reshape(OUT, H + 1)
        weights = {"W1": m1[:, :IN], "b1": m1[:, IN], "W2": m2[:, :H], "b2": m2[:, H], "W3": m3[:, :H],
                   "b3": m3[:, H]}
        weights = {k: np.ascontiguousarray(v).astype(np.float16) for k, v in weights.items()}
        info = {"train_s": round(train_s, 2), "steps": total, "batch": B, "losses": losses[-5:],
                "settings": cfg.key()}
        return NtcModel(int(r), res, q, weights, info)

    @staticmethod
    def _grid(count: int, group: int = 0) -> list:
        """Threads for a 1D kernel whose index is tid.x + tid.y * ROW (dispatch sizes are in threads)."""
        count = max(int(count), 1)
        return [min(count, ROW), -(-count // ROW), 1]


def decode_gpu(dev, model: NtcModel, nbt: np.ndarray) -> np.ndarray:
    """Every texel centre decoded by the trainer's network on the GPU (float32; the latents dequantised): the bake's
    quality score without the numpy decoder's cost."""
    tr = NtcTrainer(dev)
    r = model.r
    n = model.ntiles * r * r
    lat = np.concatenate([(q.astype(np.float32) * (2 / 15) - 1).ravel() for q in model.latents])
    lat0 = np.cumsum([0] + [q.size for q in model.latents])[:3]
    w = np.concatenate([np.concatenate([model.w["W1"], model.w["b1"][:, None]], 1).ravel(),
                        np.concatenate([model.w["W2"], model.w["b2"][:, None]], 1).ravel(),
                        np.concatenate([model.w["W3"], model.w["b3"][:, None]], 1).ravel()]).astype(np.float32)
    step = 1 << 20
    out = np.zeros((n, OUT), np.float32)
    o = tr._zeros(step * OUT)
    bufs = {"g_lat": tr._buf(lat), "g_nbt": tr._buf(nbt.astype(np.int32)), "g_w": tr._buf(w), "g_out": o}
    for first in range(0, n, step):
        m = min(step, n - first)
        tr.k["decode_all"].dispatch(tr._grid(m), vars={
            **bufs, "g_res": tr.spy.int4(*model.res, 0), "g_lat0": tr.spy.int4(*map(int, lat0), 0), "g_r": r,
            "g_n": n, "g_batch": m, "g_first": first, "g_mode": 2})
        out[first:first + m] = o.to_numpy().view(np.float32)[:m * OUT].reshape(m, OUT)
    return out


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """dB on the 0..255 scale."""
    e = (np.asarray(a, np.float64) - np.asarray(b, np.float64)) * 255.0
    mse = float(np.mean(e * e)) if e.size else 0.0
    return 99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse)


def score(dec: np.ndarray, tgt: np.ndarray, chw: np.ndarray) -> dict:
    """PSNR per channel (texel centres) and the normal's angle error, of decoded rows against the targets."""
    out, o = {}, 0
    for name, wd in zip(CHANNELS, WIDTHS):
        if chw[o] > 0:
            out[f"psnr_{name}"] = round(psnr(dec[:, o:o + wd], tgt[:, o:o + wd]), 2)
        o += wd
    if chw[6] > 0:
        def n3(v):
            xy = v * 2.0 - 1.0
            return np.concatenate([xy, np.sqrt(np.clip(1 - (xy * xy).sum(1, keepdims=True), 0, 1))], 1)

        c = np.clip((n3(dec[:, 6:8].astype(np.float64)) * n3(tgt[:, 6:8].astype(np.float64))).sum(1), -1, 1)
        ang = np.degrees(np.arccos(c))
        out["normal_deg_mean"] = round(float(ang.mean()), 3)
        out["normal_deg_p99"] = round(float(np.percentile(ang, 99)), 3)
    return out


# -- cache --------------------------------------------------------------------------------------------------------
def cache_dir() -> Path:
    env = os.environ.get("ORRUN_NTC_CACHE")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "orrunrender" / "ntc"


def content_key(tgt: np.ndarray, chw: np.ndarray, r: int, nbt: np.ndarray, cfg: TrainSettings) -> str:
    h = hashlib.sha256()
    for a in (tgt, chw, nbt):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(f"v{VERSION}-r{r}-{cfg.key()}".encode())
    return h.hexdigest()[:32]


def cached(bs, cfg: TrainSettings | None = None, level: int = 0) -> NtcModel | None:
    """The store's model if a bake is cached (no training)."""
    cfg = cfg or TrainSettings()
    if eligible(bs, level):
        return None
    tgt, chw, r = targets(bs, level)
    p = cache_dir() / f"{content_key(tgt, chw, r, neighbour_table(bs, level), cfg)}.npz"
    return NtcModel.load(p) if p.exists() else None


def model_for(bs, dev, cfg: TrainSettings | None = None, level: int = 0, log=lambda _s: None,
              use_cache: bool = True) -> NtcModel:
    """The store's model: from the cache, else baked on ``dev`` (and cached)."""
    cfg = cfg or TrainSettings()
    tgt, chw, r = targets(bs, level)
    nbt = neighbour_table(bs, level)
    p = cache_dir() / f"{content_key(tgt, chw, r, nbt, cfg)}.npz"
    if use_cache and p.exists():
        return NtcModel.load(p)
    model = NtcTrainer(dev).train(tgt, chw, r, nbt, cfg, log)
    model.info.update(score(decode_gpu(dev, model, nbt), tgt, chw))
    model.info["between"] = score_between(model, tgt, chw, nbt)
    if use_cache:
        p.parent.mkdir(parents=True, exist_ok=True)
        model.save(p)
    return model


# -- renderer arrays ----------------------------------------------------------------------------------------------
NTC_DT = np.dtype([("res", "<i4", 4), ("lat", "<i4", 4), ("w", "<i4", 4)])


def pack(models: list) -> dict:
    """The renderer's g_ntc / g_ntc_lat / g_ntc_w for models in order (model k = InstInfo.fx.y - 1)."""
    info = np.zeros(max(len(models), 1), NTC_DT)
    nibs, ws = [], []
    nnib = 0
    for k, m in enumerate(models):
        info[k]["res"][:3] = m.res
        for g, q in enumerate(m.latents):
            info[k]["lat"][g] = nnib
            a = q.reshape(-1).astype(np.uint8)
            pad = (-len(a)) % 8
            a = np.concatenate([a, np.zeros(pad, np.uint8)])
            nibs.append(a)
            nnib += len(a)
        info[k]["w"][0] = k * WN
        wv = np.zeros(WN, np.float16)
        wv[W1:W1 + H * IN] = m.w["W1"].ravel()
        wv[W2:W2 + H * H] = m.w["W2"].ravel()
        wv[W3:W3 + OUT * H] = m.w["W3"].ravel()
        wv[B1:B1 + H] = m.w["b1"]
        wv[B2:B2 + H] = m.w["b2"]
        wv[B3:B3 + OUT] = m.w["b3"]
        ws.append(wv)
    if nibs:
        a = np.concatenate(nibs).reshape(-1, 8).astype(np.uint32)
        words = np.zeros(len(a), np.uint32)
        for j in range(8):
            words |= a[:, j] << np.uint32(4 * j)
    else:
        words = np.zeros(1, np.uint32)
    return {"g_ntc": info, "g_ntc_lat": words, "g_ntc_w": np.concatenate(ws) if ws else np.zeros(WN, np.float16)}


def mode_for(dev) -> int:
    """NTC_MODE for programs on ``dev``: 2 with cooperative vectors (tensor cores), else 1 (plain loops).
    ``ORRUN_NTC_COOPVEC=0`` forces plain loops."""
    import slangpy as spy

    if os.environ.get("ORRUN_NTC_COOPVEC", "1") == "0":
        return 1
    try:
        return 2 if dev.has_feature(spy.Feature.cooperative_vector) else 1
    except Exception:  # noqa: BLE001  (an older SlangPy without the feature enum)
        return 1
