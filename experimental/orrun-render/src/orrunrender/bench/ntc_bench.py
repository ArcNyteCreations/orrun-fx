# SPDX-License-Identifier: GPL-3.0-or-later
"""Neural texture tier bench (slang/ntc.py) for the 4090 gate (tools/slang/bench.py ``ntc``).

Two test stores, both a rounded box with a dome (about 5,000 level-0 bricks at r = 8 tiles):

- ``helmet``: the Khronos SciFi Helmet's maps (CC0, glTF-Sample-Assets; test input only, fetched into a cache and
  never committed: docs/UNIFIED_FIELD.md "Props") laid on it triplanar, one map texel a tile texel: real texture
  content (panel lines, decals, wear), the content of the 2026-12-15 tuning pass.
- ``analytic``: field_materials' stripes, gradients and engraved normals, plus a smooth occlusion: no download.

For each it bakes the full schedule (ntc.TrainSettings) and measures, against the store's own texels:

- quality: PSNR per channel and the normal's angle error, neural against half-resolution tiles (each tile 2 x 2
  averaged, read back bilinear: the tier the neural one replaces, 3.5 bytes a texel in VRAM);
- memory: the renderer's scene bytes, full against neural;
- speed: ms/spp at 1920 x 1080 (sun, glossy, 3 bounces), full against neural with cooperative vectors and with
  plain loops;
- look: FLIP of the neural render against the full-tile one at the same seed (FR1 core and film mode), and the
  pictures for review.
"""

from __future__ import annotations

import os
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

from .. import field as F
from .. import field_tiles as FT

HELMET = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/SciFiHelmet/glTF/"
MAPS = {"base": "SciFiHelmet_BaseColor.png", "mr": "SciFiHelmet_MetallicRoughness.png",
        "normal": "SciFiHelmet_Normal.png", "ao": "SciFiHelmet_AmbientOcclusion.png"}
CELL = 0.006
LO, HI = np.array([-1.0, -0.7, -0.6]), np.array([1.0, 0.7, 0.9])


def shape(p: np.ndarray) -> np.ndarray:
    b = np.array([0.8, 0.5, 0.35])
    q = np.abs(p) - b + 0.1
    box = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - 0.1
    dome = np.linalg.norm(p - np.array([0.3, 0.0, 0.45]), axis=1) - 0.3
    return np.minimum(box, dome)


def helmet_maps(cache: Path | None = None) -> dict:
    """The four maps as float arrays (h, w, c) 0..255, downloaded once."""
    from PIL import Image

    d = cache or Path(os.environ.get("ORRUN_BENCH_ASSETS", Path.home() / ".cache" / "orrun-bench")) / "scifi"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, f in MAPS.items():
        p = d / f
        if not p.exists() or p.stat().st_size == 0:
            urllib.request.urlretrieve(HELMET + f, p)
        out[k] = np.asarray(Image.open(p).convert("RGB"), np.float32)
    return out


def _triplanar(img: np.ndarray, p: np.ndarray, n: np.ndarray, cell: float) -> np.ndarray:
    """Bilinear map reads at each point's main-axis plane, one map texel a cell (the tile texel size at r = 8)."""
    a = np.abs(n).argmax(1)
    ax = np.array(FT.AXES)[a]
    rr = np.arange(len(p))
    h, w = img.shape[:2]
    x = p[rr, ax[:, 0]] / cell - 0.5
    y = p[rr, ax[:, 1]] / cell - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def at(i, j):
        return img[np.mod(j, h), np.mod(i, w)]

    return (at(x0, y0) * (1 - fx) * (1 - fy) + at(x0 + 1, y0) * fx * (1 - fy) + at(x0, y0 + 1) * (1 - fx) * fy
            + at(x0 + 1, y0 + 1) * fx * fy)


def make_store(kind: str, per_cell: int = 2) -> F.BrickSet:
    bs = F.from_sdf(shape, LO, HI, CELL)
    p, n = FT.surface_samples(bs, per_cell)
    if kind == "analytic":
        from .field_materials import CHANNELS

        def occ(p, n):
            return (200.0 + 55.0 * np.sin(7 * p[:, 0]) * np.cos(5 * p[:, 1]))[:, None]

        chans = {k: v for k, v in CHANNELS.items()}
        chans["occlusion"] = (FT.TileChannel("occlusion", "raw", 8, "linear", (255.0, 0.0, 0.0), 1), occ)
    else:
        m = helmet_maps()

        def normal(p, n):
            t = _triplanar(m["normal"], p, n, CELL) / 127.5 - 1.0
            a = np.abs(n).argmax(1)
            ax = np.array(FT.AXES)[a]
            rr = np.arange(len(p))
            eu, ev = np.zeros_like(n), np.zeros_like(n)
            eu[rr, ax[:, 0]] = 1.0
            ev[rr, ax[:, 1]] = 1.0
            eu -= (eu * n).sum(1, keepdims=True) * n
            ev -= (ev * n).sum(1, keepdims=True) * n
            v = n * np.clip(t[:, 2:3], 0.05, 1.0) + eu * t[:, 0:1] + ev * t[:, 1:2]
            return v / np.linalg.norm(v, axis=1, keepdims=True)

        chans = {
            "colour": (FT.TileChannel("colour", "raw", 8, "srgb"), lambda p, n: _triplanar(m["base"], p, n, CELL)),
            "roughmetal": (FT.TileChannel("roughmetal", "raw", 8, "linear", (128.0, 0.0, 0.0), 2),
                           lambda p, n: _triplanar(m["mr"], p, n, CELL)[:, 1:3]),
            "occlusion": (FT.TileChannel("occlusion", "raw", 8, "linear", (255.0, 0.0, 0.0), 1),
                          lambda p, n: _triplanar(m["ao"], p, n, CELL)[:, 0:1]),
            "normal": (FT.TileChannel("normal", "raw", 8, "normal", (128.0, 128.0, 255.0), 2), normal),
        }
    for name in ("colour", "roughmetal", "occlusion", "normal"):
        ch, fn = chans[name]
        FT.bake(bs, FT.TileChannel(**ch.__dict__), fn, p, n)
    return bs


def half_res(tgt: np.ndarray, r: int) -> np.ndarray:
    """Each tile's texels 2 x 2 averaged, then read back bilinear inside the tile (clamped): the half-resolution
    texel tier at its texel centres."""
    t = tgt.reshape(-1, r, r, tgt.shape[-1])
    h = r // 2
    lo = t.reshape(-1, h, 2, h, 2, t.shape[-1]).mean((2, 4))
    c = (np.arange(r) + 0.5) / 2 - 0.5
    i0 = np.clip(np.floor(c).astype(int), 0, h - 1)
    i1 = np.clip(i0 + 1, 0, h - 1)
    f = np.clip(c - np.floor(c), 0, 1)
    f = np.where(np.floor(c) < 0, 0.0, f)
    rows = lo[:, i0] * (1 - f)[None, :, None, None] + lo[:, i1] * f[None, :, None, None]
    out = rows[:, :, i0] * (1 - f)[None, None, :, None] + rows[:, :, i1] * f[None, None, :, None]
    return out.reshape(tgt.shape)


def scene(bs, w: int, h: int):
    from .field_materials import shot_scene

    s = shot_scene([("prop", bs, None)], w, (1.6, -1.5, 1.2), (0.0, 0.0, 0.1))
    s.camera.width, s.camera.height = w, h
    return s


def _best(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def run(kind: str, out: Path, settings=None, spp: int = 256, res: int = 768, log=print, speed=(1920, 1080),
        per_cell: int = 2) -> dict:
    from .. import metrics as M
    from ..slang import FilmRenderer, SlangRenderer
    from ..slang import ntc as N
    from ..slang.renderer import make_device

    row: dict = {"store": kind}
    t0 = time.perf_counter()
    bs = make_store(kind, per_cell)
    row["bricks"], row["tiles"] = len(bs.levels[0]), int(bs.levels[0].ntiles)
    row["store_s"] = round(time.perf_counter() - t0, 1)
    settings = settings or N.TrainSettings()
    tgt, chw, r = N.targets(bs)
    nbt = N.neighbour_table(bs)
    dev = make_device("vulkan")
    try:
        t0 = time.perf_counter()
        model = N.model_for(bs, dev, settings, log=log)  # the renderers below read it from the cache
        row["bake_s"] = round(time.perf_counter() - t0, 1)
        dec = N.decode_gpu(dev, model, nbt)
    finally:
        dev.close()
    row["neural"] = N.score(dec, tgt, chw)
    row["half_res"] = N.score(half_res(tgt, r), tgt, chw)
    row["bytes_per_texel"] = {"full": N.TEXEL_BYTES, "half_res": N.TEXEL_BYTES / 4,
                              "neural": round(model.nbytes() / (model.ntiles * r * r), 4)}
    row["model"] = {k: v for k, v in model.info.items() if k != "losses"}
    # look: FR1 core and film, full vs neural, same seed
    sc = scene(bs, res, res)
    imgs = {}
    for label, cls, kw in (("fr1_full", SlangRenderer, {}), ("fr1_neural", SlangRenderer, {"textures": "neural"}),
                           ("film_full", FilmRenderer, {}), ("film_neural", FilmRenderer, {"textures": "neural"})):
        try:
            with cls(sc, "vulkan", ntc_settings=settings, **kw) as rr:
                imgs[label] = rr.render(spp, seed=3)
                row[f"{label}_scene_mb"] = round(rr.nbytes / 2**20, 2)
                row[f"{label}_ntc_mode"] = rr.ntc_mode
            M.write_png(out / f"ntc_{kind}_{label}.png", M.to_srgb8(imgs[label]))
        except Exception as e:  # noqa: BLE001
            row[f"{label}_error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
    for mode in ("fr1", "film"):
        a, b = imgs.get(f"{mode}_full"), imgs.get(f"{mode}_neural")
        if a is not None and b is not None:
            row[f"{mode}_flip"] = M.flip(b, a)
            row[f"{mode}_mean_abs"] = float(np.abs(a - b).mean())
    # speed at 1080p
    big = scene(bs, *speed)
    npix = speed[0] * speed[1]
    for label, kw, env in (("full", {}, "1"), ("neural_coopvec", {"textures": "neural"}, "1"),
                           ("neural_plain", {"textures": "neural"}, "0")):
        old = os.environ.get("ORRUN_NTC_COOPVEC")
        os.environ["ORRUN_NTC_COOPVEC"] = env
        try:
            with SlangRenderer(big, "vulkan", ntc_settings=settings, **kw) as rr:
                rr.render(16, seed=1, _image=False)
                t = _best(lambda rr=rr: rr.render(16, seed=1, _image=False))
                row[f"speed_{label}_ms_per_spp"] = round(t / 16 * 1e3, 3)
                row[f"speed_{label}_mpaths_s"] = round(npix * 16 / t / 1e6, 1)
                row[f"speed_{label}_ntc_mode"] = rr.ntc_mode
        except Exception as e:  # noqa: BLE001
            row[f"speed_{label}_error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            if old is None:
                os.environ.pop("ORRUN_NTC_COOPVEC", None)
            else:
                os.environ["ORRUN_NTC_COOPVEC"] = old
    return row


def main(argv=None) -> None:
    import argparse
    import json

    from ..slang import ntc as N

    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--stores", default="helmet,analytic")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--spp", type=int, default=256)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ORRUN_NTC_CACHE", str(a.out / "ntc-cache"))  # a fresh bake, not a cached one
    s = N.TrainSettings()
    if a.steps:
        s.steps = a.steps
    if a.batch:
        s.batch = a.batch
    rows = [run(k, a.out, s, a.spp, a.res) for k in a.stores.split(",")]
    print("REPORT_JSON " + json.dumps(rows, default=str))


if __name__ == "__main__":
    main()
