"""FR3 reference test: a field prop against Cycles rendering the prop's original mesh and textures.

The judges' ask after FR2 (``judges/2026-12-14/field-renders``): the same prop, camera and lights in Orrastra Render
from the U1 brick store and in Cycles from the source glTF (its mesh and 2048^2 textures), at three distances,
compared with a perceptual metric (FLIP) over the whole frame and over an edge-only mask, plus a pass/fail check
for isolated dark pixels on edges (the FR2 "edge specks"). PSNR is not used: it can't see a periodic weave.

    python -m orrunrender.bench.field_reference STORE PROP.gltf OUT [--res 512] [--spp 256] [--views wide,mid,close]

``STORE`` is a U1 brick store folder (``orrunfx.unified.materials.import_parts`` + ``bricks.save``) of
``PROP.gltf``. Writes per view ``<view>-orrun.png``, ``<view>-cycles.png``, ``<view>-flip.png``,
``<view>-edges.png`` and ``report.json``. The noise floor is Cycles against itself with another seed (two
images of the same scene differ by their noise alone); a field render can't score better than that.

The studio is the FR2 one (big soft key, cool rim, dim fill, dark floor, dim grey sky). glTF is Y-up; both
renderers stand the prop up the same way (Blender's glTF importer turns (x, y, z) into (x, -z, y)).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .. import field_store as FS
from ..principled import Principled
from ..scene import Camera, Scene

Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0]])  # glTF (Y up) -> Z up, as Blender imports it
# camera eye and target in units of the prop's radius from its centre, and the horizontal field of view
VIEWS = {"wide": ((1.1, -2.3, 0.65), (0.0, 0.0, 0.02), 34.0),
         "mid": ((0.8, -1.6, 0.5), (0.06, -0.15, 0.06), 32.0),
         "close": ((0.55, -1.05, 0.35), (0.12, -0.35, 0.12), 30.0)}
SPECK_RATIO = 0.5  # a speck: luminance under this share of the median of its 8 neighbours ...
SPECK_FLOOR = 0.05  # ... where that median is above this (not in shadow)
SPECK_SLACK = 0.5  # pass: the field's specks per 1000 edge pixels at most the reference's + this


def _aim(pos, target):
    """Quaternion (w, x, y, z) turning a lamp at pos so its local -Z points at target."""
    z = np.asarray(pos, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    y = np.cross(z, x)
    m = np.stack([x, y, z], 1)
    w = math.sqrt(max(1.0 + m[0, 0] + m[1, 1] + m[2, 2], 1e-12)) / 2
    return (w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w))


def prop_box(store: FS.Store, matrix=Y_UP) -> tuple[np.ndarray, np.ndarray]:
    """World box of a store placed by ``matrix``."""
    lo, hi = store.bounds()
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = box @ np.asarray(matrix)[:, :3].T + np.asarray(matrix)[:, 3]
    return w.min(0), w.max(0)


def studio(lo, hi, view: str, res: int, max_bounces: int = 8) -> tuple[Scene, int]:
    """The FR2 studio around a prop in the world box ``lo``..``hi`` (lamps, floor, camera), and the material
    a field prop shades with (grey Principled; its tiles replace colour, roughness and metal)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ctr = (lo + hi) / 2
    rad = float(np.linalg.norm(hi - lo)) / 2
    eye, tgt, fov = VIEWS[view]
    cam = Camera(position=tuple(ctr + np.array(eye) * rad), target=tuple(ctr + np.array(tgt) * rad), fov_deg=fov,
                 width=res, height=res)
    s = Scene(camera=cam, environment=(0.05, 0.055, 0.065), max_bounces=max_bounces)
    for pos, power, size, colour in (((-1.6, -2.2, 2.0), 900.0, (2.2, 2.2), (1.0, 0.96, 0.9)),
                                     ((2.4, 1.6, 1.4), 500.0, (0.6, 2.4), (0.75, 0.85, 1.0)),
                                     ((2.6, -1.8, -0.2), 120.0, (2.5, 2.5), (1.0, 1.0, 1.0))):
        p = ctr + np.array(pos) * rad
        s.add_lamp("area", power=power * rad * rad, position=tuple(p), rotation=_aim(p, ctr),
                   size=(size[0] * rad, size[1] * rad), color=colour)
    floor = s.add_material((0.06, 0.06, 0.065), bsdf=Principled(roughness=0.35))
    e = 20 * rad
    z = float(lo[2])
    s.add_mesh("floor", np.array([[ctr[0] - e, ctr[1] - e, z], [ctr[0] + e, ctr[1] - e, z], [ctr[0] + e, ctr[1] + e, z],
                                  [ctr[0] - e, ctr[1] + e, z]]), np.array([[0, 1, 2], [0, 2, 3]]), floor)
    mat = s.add_material((0.7, 0.7, 0.7), bsdf=Principled(roughness=0.5))
    return s, mat


def add_store(s: Scene, store: FS.Store, material: int, matrix=Y_UP) -> None:
    for k, (name, bs, m) in enumerate(store.field_instances(matrix)):
        s.add_field(f"{name}-{k}", bs, material, m)


def gltf_import(path: str):
    """A ``bench.cycles`` ``extra`` hook importing the source glTF (Blender converts it to Z up)."""
    def hook(bpy, _sc):
        bpy.ops.import_scene.gltf(filepath=str(path))
    return hook


# -- metrics ------------------------------------------------------------------------------------------------
def to_srgb(img: np.ndarray) -> np.ndarray:
    """Scene-linear Rec.709 -> display sRGB in [0, 1] (clipped: Blender's Standard view)."""
    x = np.clip(np.asarray(img, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def edge_mask(normal: np.ndarray, depth: np.ndarray, angle_deg: float = 25.0, jump: float = 0.02) -> np.ndarray:
    """Pixels on a crease or silhouette: a 4-neighbour whose normal turns by more than ``angle_deg`` or whose
    depth jumps by more than ``jump`` of its own; dilated by one pixel."""
    n = np.asarray(normal, np.float64)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    z = np.asarray(depth, np.float64).reshape(n.shape[:2])
    m = np.zeros(z.shape, bool)
    cos = math.cos(math.radians(angle_deg))
    for ax in (0, 1):
        a = [slice(None)] * 2
        b = [slice(None)] * 2
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        e = ((n[tuple(a)] * n[tuple(b)]).sum(-1) < cos) | (np.abs(z[tuple(a)] - z[tuple(b)])
                                                         > jump * np.minimum(np.abs(z[tuple(a)]), np.abs(z[tuple(b)])))
        m[tuple(a)] |= e
        m[tuple(b)] |= e
    out = m.copy()
    out[1:] |= m[:-1]
    out[:-1] |= m[1:]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    return out


def specks(srgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Isolated dark pixels: luminance under ``SPECK_RATIO`` of the median of the 8 neighbours (which is above
    ``SPECK_FLOOR``), on ``mask``."""
    lum = np.asarray(srgb, np.float64) @ np.array([0.2126, 0.7152, 0.0722])
    p = np.pad(lum, 1, mode="edge")
    h, w = lum.shape
    nb = np.stack([p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx], -1)
    med = np.median(nb, -1)
    return mask & (med > SPECK_FLOOR) & (lum < SPECK_RATIO * med)


def flip(ref_srgb: np.ndarray, test_srgb: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Mean FLIP (LDR, sRGB inputs; 0 = identical) over the frame or ``mask``, and the error map."""
    import flip_evaluator as fe  # noqa: PLC0415

    err, _mean, _p = fe.evaluate(np.ascontiguousarray(ref_srgb, np.float32), np.ascontiguousarray(test_srgb, np.float32),
                                 "LDR", applyMagma=False)
    err = np.asarray(err, np.float64).reshape(ref_srgb.shape[:2])
    return float(err[mask].mean() if mask is not None and mask.any() else err.mean()), err


def compare(ref: np.ndarray, test: np.ndarray, noise: np.ndarray | None, mask: np.ndarray) -> tuple[dict, np.ndarray]:
    """The report row of one view: FLIP over the frame and the edge mask, the noise floor, and the speck check."""
    r, t = to_srgb(ref), to_srgb(test)
    fall, err = flip(r, t)
    fedge = float(err[mask].mean()) if mask.any() else 0.0
    edges = int(mask.sum())
    sp_t = int(specks(t, mask).sum())
    sp_r = int(specks(r, mask).sum())
    rate_t, rate_r = 1000 * sp_t / max(edges, 1), 1000 * sp_r / max(edges, 1)
    row = {"flip_mean": fall, "flip_edges": fedge, "edge_pixels": edges, "specks": sp_t, "specks_reference": sp_r,
           "specks_per_1000_edge_px": rate_t, "specks_reference_per_1000": rate_r,
           "specks_pass": bool(rate_t <= rate_r + SPECK_SLACK)}
    if noise is not None:
        n_all, n_err = flip(r, to_srgb(noise))
        row["noise_flip_mean"] = n_all
        row["noise_flip_edges"] = float(n_err[mask].mean()) if mask.any() else 0.0
    return row, err


def _png(path: Path, img: np.ndarray) -> None:
    from PIL import Image  # noqa: PLC0415

    Image.fromarray(np.clip(np.rint(np.asarray(img) * 255), 0, 255).astype(np.uint8)).save(path)


def run(store_path: str, gltf: str, out: str, res: int = 512, spp: int = 256, cycles_spp: int | None = None,
        views=("wide", "mid", "close"), device: str | None = None, cycles_device: str = "CPU",
        noise_floor: bool = True, seed: int = 1) -> dict:
    from ..slang.aov import render_layers  # noqa: PLC0415
    from . import cycles  # noqa: PLC0415
    from . import ref_cache as RC  # noqa: PLC0415

    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    store = FS.open_store(store_path)
    lo, hi = prop_box(store)
    report = {"store": str(store_path), "gltf": str(gltf), "res": res, "spp": spp,
              "cycles_spp": cycles_spp or spp, "views": {}}
    for view in views:
        s, mat = studio(lo, hi, view, res)
        t0 = time.perf_counter()
        # the same scene and glTF give the same reference: rendered once, then read back (bench.ref_cache)
        gkey = (RC.file_digest(gltf), RC.source(gltf_import))
        ref = cycles.render_cached(s, cycles_spp or spp, cycles_device, seed=seed, extra=gltf_import(gltf),
                                   extra_key=gkey)
        noise = cycles.render_cached(s, cycles_spp or spp, cycles_device, seed=seed + 1, extra=gltf_import(gltf),
                                     extra_key=gkey).image if noise_floor else None
        t_cy = time.perf_counter() - t0
        add_store(s, store, mat)
        t0 = time.perf_counter()
        lay = render_layers(s, spp, seed=seed)
        t_or = time.perf_counter() - t0
        test = lay["Combined"][..., :3]
        mask = edge_mask(lay["Normal"], lay["Depth"][..., 0] if lay["Depth"].ndim == 3 else lay["Depth"])
        row, err = compare(ref.image, test, noise, mask)
        row.update({"seconds_orrun": round(t_or, 1), "seconds_cycles": round(t_cy, 1)})
        report["views"][view] = row
        _png(outp / f"{view}-orrun.png", to_srgb(test))
        _png(outp / f"{view}-cycles.png", to_srgb(ref.image))
        _png(outp / f"{view}-flip.png", err)
        _png(outp / f"{view}-edges.png", mask.astype(float))
        np.save(outp / f"{view}-orrun-albedo.npy", lay["DiffCol"].astype(np.float32))
        print(view, json.dumps(row), flush=True)
        (outp / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m orrunrender.bench.field_reference", description=__doc__.split("\n\n")[0])
    ap.add_argument("store")
    ap.add_argument("gltf")
    ap.add_argument("out")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--cycles-spp", type=int, default=None)
    ap.add_argument("--views", default="wide,mid,close")
    ap.add_argument("--device", default=None)
    ap.add_argument("--cycles-device", default="CPU")
    ap.add_argument("--no-noise-floor", action="store_true")
    a = ap.parse_args(argv)
    run(a.store, a.gltf, a.out, a.res, a.spp, a.cycles_spp, a.views.split(","), a.device, a.cycles_device,
        not a.no_noise_floor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
