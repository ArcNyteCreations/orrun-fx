"""FR2 bench: surface tiles on the unified field, measured against exact values, and the first material renders.

``seams`` bakes an analytic material (colour with sharp stripes and smooth gradients, roughness/metal, an engraved
normal map) into the U0 objects' bricks with the stand-in bake (:func:`field_tiles.bake`), traces probe rays with
the Warp kernel, and compares what the renderer reads at each hit with the analytic value there. It measures:

- **Seams**: a hard facing pick against blending the second facing's tile near 45 degrees (``seam``), each with a
  bake that writes every sample into one facing or, past ``overlap``, into both;
- **Colour filtering**: the bilinear read in sRGB (as the tiles are fitted) against the read in linear light (what
  per-texel spectra blend, and what a GPU's sRGB sampler does).

``shots`` renders the U0 objects with those materials (film: path traced, RGB and spectral; real-time: the cache
path), and any brick sets given as ``.npz`` (``field.from_arrays`` layout, e.g. a prop exported from the U1 store).

    python -m orrunrender.bench.field_materials seams out_dir
    python -m orrunrender.bench.field_materials shots out_dir --res 512 --spp 256 [--npz prop.npz ...]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .. import field as F
from .. import field_tiles as FT
from .field import u0_bricks

# -- the analytic test material (functions of local position; values 0..255 as tiles store them) ------------------
FREQ = 5.0  # stripes a unit (about 11 texels a period at the U0 cell)


def colour(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """sRGB 0..255: sharp diagonal paint stripes over a smooth two-tone gradient (texture-like content)."""
    s = np.sin(2 * np.pi * FREQ * (p[:, 0] + 0.6 * p[:, 1] - 0.4 * p[:, 2]))
    stripe = np.clip(s * 2.5, -1, 1) * 0.5 + 0.5  # edges about two texels wide
    base = np.stack([0.75 - 0.25 * p[:, 2], 0.45 + 0.2 * np.sin(5 * p[:, 0]), 0.25 + 0.2 * p[:, 1]], 1)
    paint = np.array([0.08, 0.12, 0.16])
    return np.clip(base * (1 - stripe[:, None]) + paint * stripe[:, None], 0, 1) * 255.0


def roughmetal(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """(roughness, metal) 0..255: the paint stripes rough dielectric, the rest worn metal."""
    s = np.sin(2 * np.pi * FREQ * (p[:, 0] + 0.6 * p[:, 1] - 0.4 * p[:, 2]))
    stripe = np.clip(s * 2.5, -1, 1) * 0.5 + 0.5
    rough = 0.22 + 0.1 * np.sin(13 * p[:, 1]) ** 2
    return np.stack([rough * (1 - stripe) + 0.65 * stripe, (1 - stripe)], 1) * 255.0


def engraved(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Unit perturbed normals: fine engraved rings (a height field's gradient, projected on the surface)."""
    k = 2 * np.pi * 14.0
    r = np.linalg.norm(p[:, :2] - 0.1, axis=1)
    g = np.zeros_like(p)
    g[:, :2] = (np.cos(k * r) * k * 0.004)[:, None] * (p[:, :2] - 0.1) / np.maximum(r, 1e-9)[:, None]
    g -= (g * n).sum(1, keepdims=True) * n
    m = n - g
    return m / np.linalg.norm(m, axis=1, keepdims=True)


CHANNELS = {
    "colour": (FT.TileChannel("colour", "raw", 8, "srgb"), colour),
    "roughmetal": (FT.TileChannel("roughmetal", "raw", 8, "linear", (128.0, 0.0, 0.0), 2), roughmetal),
    "normal": (FT.TileChannel("normal", "raw", 8, "normal", (128.0, 128.0, 255.0), 2), engraved),
}


def bake_all(bs: F.BrickSet, overlap: float = 1.0, per_cell: int = 3, channels=("colour", "roughmetal", "normal")):
    p, n = FT.surface_samples(bs, per_cell)
    for name in channels:
        ch, fn = CHANNELS[name]
        FT.bake(bs, FT.TileChannel(**ch.__dict__), fn, p, n, overlap=overlap)
    return bs


def probe_rays(bs: F.BrickSet, n: int = 40_000, seed: int = 0):
    """Rays from a sphere around the object toward random points inside its box."""
    lo, hi = bs.brick_box(0)
    lo, hi = lo.min(0), hi.max(0)
    c, rad = (lo + hi) / 2, np.linalg.norm(hi - lo)
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 3))
    o = c + rad * u / np.linalg.norm(u, axis=1, keepdims=True)
    t = lo + rng.random((n, 3)) * (hi - lo)
    d = t - o
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


def _psnr(a, b):
    m = float(np.mean((np.asarray(a, np.float64) - b) ** 2))
    return 10 * math.log10(255.0**2 / max(m, 1e-12))


def _enc(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055) * 255.0


def seams(out: Path, names=("hard", "smooth"), overlaps=(1.0, 0.85, 0.7), seam_values=(1.0, 0.9, 0.8, 0.7),
          device: str | None = None) -> dict:
    import warp as wp

    from .. import field_gpu as G
    from ..scene import FieldInstance

    wp.config.quiet = True
    rows = []
    for name in names:
        for ov in overlaps:
            bs = bake_all(u0_bricks(name), overlap=ov, channels=("colour", "normal"))
            up = G.FieldUpload([FieldInstance(name, bs, np.eye(3, 4))], wp.get_device(device))
            o, d = probe_rays(bs)
            t, _, _ = G.trace_rays(up, o, d, device=device)
            hit = np.isfinite(t)
            x = o[hit] + d[hit] * t[hit, None]
            g = bs.gradient(x)
            nl = g / np.linalg.norm(g, axis=1, keepdims=True)
            want = colour(x, nl)
            want_n = engraved(x, nl)
            _, q = FT.second_facing(nl)
            band = q > 0.8
            for sv in seam_values:
                got = FT.read(bs, "colour", x, nl, sv)
                ok = ~np.isnan(got[:, 0])
                gs = _enc(got)
                nn = FT.read(bs, "normal", x, nl, sv)
                ang = np.degrees(np.arccos(np.clip((nn * want_n).sum(1), -1, 1)))
                row = {"object": name, "overlap": ov, "seam": sv, "hits": int(hit.sum()), "no_tile": int((~ok).sum()),
                       "colour_psnr": _psnr(gs[ok], want[ok]),
                       "colour_psnr_seam_band": _psnr(gs[ok & band], want[ok & band]),
                       "normal_deg_mean": float(np.nanmean(ang)), "normal_deg_p99": float(np.nanpercentile(ang, 99)),
                       "normal_deg_p99_seam_band": float(np.nanpercentile(ang[band], 99)),
                       "seam_band_share": float(band.mean())}
                if sv == 1.0:  # colour filtering: bilinear in sRGB (the fit's assumption) vs in linear light
                    f0 = FT.facing_of(nl)
                    v, _ = FT.read_facing(bs, "colour", x, f0)
                    row["colour_psnr_srgb_filter"] = _psnr(v[ok], want[ok])
                    lin = _linear_filtered(bs, x, f0)
                    row["colour_psnr_linear_filter"] = _psnr(_enc(lin[ok]), want[ok])
                rows.append(row)
                print(json.dumps(row))
    res = {"rows": rows, "note": "U0 objects, stand-in bake (r = 8, texel = cell), analytic material"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "seams.json").write_text(json.dumps(res, indent=1))
    return res


def _linear_filtered(bs, x, f):
    """Colour read with the four texels decoded to linear light before the bilinear blend."""
    ch = bs.channels["colour"]
    ti, local = FT.locate(bs, x, f)
    a = f // 2
    rows = np.arange(len(x))
    ua = np.array([u for u, _ in FT.AXES])[a]
    va = np.array([v for _, v in FT.AXES])[a]
    idx, w = FT.bilinear(local[rows, ua] * ch.r, local[rows, va] * ch.r, ch.r)
    tex = FT.srgb_to_linear(FT.texels(bs, "colour") / 255.0)
    return np.einsum("nk,nkc->nc", w, tex[np.maximum(ti, 0)[:, None], idx])


# -- renders ----------------------------------------------------------------------------------------------------
def shot_scene(bricks, res: int, eye, target, fov: float = 34.0, sun=(1.0, 0.6, 0.0), sun_deg: float = 40.0):
    from ..principled import Principled
    from ..scene import Camera, Scene, quat_from_axis_angle

    s = Scene(camera=Camera(position=tuple(eye), target=tuple(target), fov_deg=fov, width=res, height=res),
              environment=(0.18, 0.2, 0.24), max_bounces=6)
    s.add_lamp("sun", power=3.5, rotation=tuple(quat_from_axis_angle(list(sun), math.radians(sun_deg))),
               angle=math.radians(1.5))
    m = s.add_material((0.7, 0.7, 0.7), bsdf=Principled(roughness=0.4))
    for k, (name, bs, mat) in enumerate(bricks):
        s.add_field(name, bs, m, None if mat is None else mat)
    return s


def shots(out: Path, res: int, spp: int, npz: list[str], device: str | None = None, views=None) -> dict:
    from PIL import Image

    from ..render import Renderer

    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in ("hard", "smooth"):
        eye, target = {"hard": ([1.3, -1.1, 0.9], [0.0, 0.0, 0.0]), "smooth": ([0.9, -1.2, 0.8], [0.05, 0.0, 0.0])}[name]
        jobs.append((name, bake_all(u0_bricks(name)), eye, target))
    for path in npz:
        z = np.load(path)
        bs = F.from_arrays(z)
        lo, hi = bs.brick_box(0)
        lo, hi = lo.min(0), hi.max(0)
        c = (lo + hi) / 2
        rad = float(np.linalg.norm(hi - lo))
        eye = (views or {}).get(Path(path).stem, (c + np.array([0.75, -1.0, 0.35]) * rad).tolist())
        jobs.append((Path(path).stem, bs, eye, c.tolist()))
    info = {}
    for name, bs, eye, target in jobs:
        s = shot_scene([(name, bs, None)], res, eye, target)
        for mode, kw in (("film", {}), ("spectral", {"spectral": True}), ("realtime", {"cache": True})):
            r = Renderer(s, device=device, **kw)
            if mode == "realtime":
                for _ in range(8):
                    r.update_cache()
                img = r.render(max(spp // 16, 4), seed=1)
            else:
                img = r.render(spp, seed=1)
            Image.fromarray(np.clip(_enc(img), 0, 255).astype(np.uint8)).save(out / f"{name}-{mode}.png")
            info[f"{name}-{mode}"] = {"spp": spp if mode != "realtime" else max(spp // 16, 4), "bricks": len(bs.levels[0]),
                                      "tiles": bs.levels[0].ntiles, "tile_bytes": r.fields.tile_bytes}
            print(name, mode, info[f"{name}-{mode}"])
    (out / "shots.json").write_text(json.dumps(info, indent=1))
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["seams", "shots"])
    ap.add_argument("out")
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--spp", type=int, default=128)
    ap.add_argument("--npz", nargs="*", default=[])
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    if a.what == "seams":
        seams(Path(a.out), device=a.device)
    else:
        shots(Path(a.out), a.res, a.spp, a.npz, device=a.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
