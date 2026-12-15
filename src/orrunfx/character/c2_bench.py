# SPDX-License-Identifier: GPL-3.0-or-later
"""C2 exit numbers: ``python -m orrunfx.character.c2_bench [--px 384] [--out DIR]``.

Writes ``c2.json`` (default ``docs/characters/c2/``) and pictures, for a family founder's left index fingertip:

* ``procedural_vs_baked``: the fingertip at the hero cell (0.25 mm) with its detail recipe, traced by Orrun Render's
  GPU march (Warp, here on the CPU) with relief made at hit time, against the same surface baked into a 0.05 mm
  store (the plan's reference: the procedural store's distance minus the recipe height, sampled finely), both
  shaded the same way: mean FLIP, per view;
* ``continuity``: the height along lines crossing brick faces (largest step between samples 0.01 mm apart, against
  the relief's own slope there);
* ``bounds``: the deepest height and steepest slope found at dense skin samples against each brick's bounds;
* ``pattern``: the fingertip patterns picked, minutiae and creases per store;
* ``bytes``: recipe bytes per brick of the hand store.
"""

from __future__ import annotations

import argparse
import importlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from ..unified import bricks as B
from . import recipe_maps as RM
from . import stores as S

OUT = Path("docs/characters/c2")


def _render(name: str):
    """An Orrun Render module (experimental/orrun-render, installed for the renderer; not a core dependency)."""
    return importlib.import_module(f"orrunrender.{name}")
REF_CELL = 0.00005  # the baked reference's cell (0.05 mm)


def founder(seed: int = 0):
    from .c1_bench import founder as f

    src = f()
    src.seed = seed
    return src


def fingertip_box(src, side: str = "l", finger: str = "index"):
    """The hand frame and a local box around a fingertip's distal segment (2 mm past the skin)."""
    xf, _box = S.hero_regions(src)[f"hand_{side}"]
    a = S._inverse(xf, src.joint(f"{side}_{finger}3")[None])[0]
    b = S._inverse(xf, src.joint(f"{side}_{finger}_null")[None])[0]
    r = 0.012
    return xf, (np.minimum(a, b) - r, np.maximum(a, b) + r)


def fingertip_store(src, rs, xf, box, cell: float = S.CELLS["hero"]) -> B.BrickStore:
    nl, vl = S.nails(src), S.veins(src, int(src.seed))
    return S.skin_store(src, "hand_l", cell, S.TILE_R["hero"], xf, box, nail_list=nl, vein_list=vl, codec="f16", rs=rs)


def to_render(st: B.BrickStore, folder: Path):
    """The U1 store as Orrun Render reads it (saved, then opened by its reader)."""
    field_store = _render("field_store")

    B.save(st, folder)
    return field_store.open_store(folder).bricks


def baked_reference(bs, cell: float = REF_CELL, box=None, mm_unit: float = 1e-3) -> B.BrickStore:
    """The procedural surface baked: a store at ``cell`` whose distance is the procedural store's own (trilinear)
    distance minus the recipe height there (``orrunrender.recipe.height``, the reference the GPU is tested
    against), so only how the relief is made differs."""
    R = _render("recipe")

    lo = bs.origin + bs.levels[0].coord.min(0) * 8 * bs.cell if box is None else np.asarray(box[0])
    hi = bs.origin + (bs.levels[0].coord.max(0) + 1) * 8 * bs.cell if box is None else np.asarray(box[1])
    def dist(q):
        q = np.asarray(q, np.float64)
        d = bs.sample(q)
        near = np.abs(d) < 0.6e-3  # the relief is under 0.6 mm everywhere; further out the distance stands
        out = d.copy()
        if near.any():
            qn = q[near]
            g = bs.gradient(qn)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-20)
            h = R.height(bs, qn, g, mm_unit)
            out[near] = d[near] - h * mm_unit
        return out

    return B.BrickStore.from_distance(dist, (lo, hi), cell, edges=None, name="reference")


def views(src, side: str = "l", finger: str = "index"):
    """Camera rays (origin, direction, frame size) for macro views of the fingertip: the pad straight on, the pad
    at 40 degrees, the nail fold from above."""
    j3, tip = src.joint(f"{side}_{finger}3"), src.joint(f"{side}_{finger}_null")
    nl = next(n for n in S.nails(src) if n.side == side and n.finger == finger)
    u = RM._unit(tip - j3)
    w = nl.axes[2]
    v = np.cross(w, u)
    c = j3 + 0.55 * (tip - j3)
    pad = c - w * 0.004
    out = {"pad": (pad - w * 0.03, w, u, v, 0.008), "pad_oblique": None, "nail_fold": None}
    d = RM._unit(w * np.cos(np.radians(40)) + v * np.sin(np.radians(40)))
    out["pad_oblique"] = (pad - d * 0.03, d, u, np.cross(d, u), 0.008)
    fold = nl.centre - nl.axes[0] * nl.half[0]
    out["nail_fold"] = (fold + w * 0.03, -w, u, np.cross(-w, u), 0.006)
    return out


def rays(view, px: int):
    o, d, up, right, size = view
    g = (np.arange(px) + 0.5) / px - 0.5
    X, Y = np.meshgrid(g * size, -g * size)
    org = o + X.ravel()[:, None] * right + Y.ravel()[:, None] * up
    return org, np.tile(d, (len(org), 1))


def shade(t, nrm, view, px: int) -> np.ndarray:
    """A plain macro look for comparing shapes: a key light from above the camera and a dim fill from its side,
    Lambert plus a Blinn lobe (linear RGB)."""
    _o, d, up, right, _size = view
    lights = [(RM._unit(d - 0.6 * up - 0.3 * right), 1.0), (RM._unit(d + 0.7 * right), 0.35)]
    img = np.zeros((len(t), 3))
    ok = np.isfinite(t)
    n = nrm[ok]
    for L, k in lights:  # L: the way the light travels
        ndl = np.clip(n @ -L, 0, None)
        hv = RM._unit(-L - d)
        spec = np.clip(n @ hv, 0, None) ** 60
        img[ok] += k * (np.array([0.8, 0.55, 0.45]) * ndl[:, None] + 0.25 * spec[:, None])
    img[~ok] = 0.02
    return img.reshape(px, px, 3).astype(np.float32)


def trace(bs, xf, org, d, device="cpu"):
    G = _render("field_gpu")
    FieldInstance = _render("scene").FieldInstance

    up = G.FieldUpload([FieldInstance("f", bs, np.asarray(xf, np.float64), 0)], device)
    t, _k, n = G.trace_rays(up, org, d, device=device)
    return t, n


def view_box(view, xf, depth: float = 0.003, pad: float = 0.0005):
    """The local box (store frame) a view's frame sees, ``depth`` either side of the surface centre."""
    o, d, up, right, size = view
    c = o + d * 0.03
    h = size / 2 + pad
    corners = np.array([c + sx * h * right + sy * h * up + sz * depth * d
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    loc = S._inverse(xf, corners)
    return loc.min(0), loc.max(0)


def procedural_vs_baked(src, rs, px: int, out: Path, ref_cell: float = REF_CELL,
                        only: tuple[str, ...] | None = None) -> tuple[dict, B.BrickStore, object]:
    metrics = _render("metrics")

    xf, box = fingertip_box(src)
    t0 = time.perf_counter()
    st = fingertip_store(src, rs, xf, box)
    res = {"store_bricks": int(len(st.levels[0])), "store_seconds": round(time.perf_counter() - t0, 1),
           "views": {}}
    with tempfile.TemporaryDirectory() as tmp:
        bs = to_render(st, Path(tmp) / "proc")
        plain = to_render(_without_recipe(st), Path(tmp) / "plain")
        for name, view in views(src).items():
            if only and name not in only:
                continue
            vb = view_box(view, xf)
            t0 = time.perf_counter()
            ref = to_render(baked_reference(bs, ref_cell, box=vb), Path(tmp) / f"ref_{name}")
            r: dict[str, object] = {"reference_bricks": int(len(ref.levels[0])),
                                    "reference_seconds": round(time.perf_counter() - t0, 1)}
            res["views"][name] = r
            org, d = rays(view, px)
            imgs, hits = {}, {}
            for kind, b in (("procedural", bs), ("baked", ref), ("plain", plain)):
                t0 = time.perf_counter()
                t, n = trace(b, xf, org, d)
                imgs[kind] = shade(t, n, view, px)
                hits[kind] = t
                r[f"{kind}_seconds"] = round(time.perf_counter() - t0, 1)
            # compare where both hit inside the reference's box (shrunk by its margin): elsewhere copy the
            # procedural pixel, so the frame's edge and the background cost nothing
            x = S._inverse(xf, org + d * np.where(np.isfinite(hits["procedural"]), hits["procedural"], 0)[:, None])
            inside = np.isfinite(hits["procedural"]) & np.isfinite(hits["baked"]) & \
                ((x > vb[0] + 0.0005) & (x < vb[1] - 0.0005)).all(1)
            m = inside.reshape(px, px)
            for kind in ("baked", "plain"):
                imgs[kind] = np.where(m[..., None], imgs[kind], imgs["procedural"])
            fl = metrics.flip(imgs["procedural"], imgs["baked"])
            fl_plain = metrics.flip(imgs["plain"], imgs["baked"])
            dt = np.abs(hits["procedural"] - hits["baked"])[inside] * 1e3
            r.update({"compared_pixels": int(inside.sum()),
                      "flip": None if fl is None else round(fl, 4),
                      "flip_without_recipe": None if fl_plain is None else round(fl_plain, 4),
                      "hit_depth_mm": {"p50": round(float(np.percentile(dt, 50)), 4),
                                       "p99": round(float(np.percentile(dt, 99)), 4)} if len(dt) else None})
            _save_png(out / f"{name}.png", np.concatenate([imgs["procedural"], imgs["baked"], imgs["plain"]], 1))
    return res, st, bs


def _without_recipe(st: B.BrickStore) -> B.BrickStore:
    import copy

    plain = copy.copy(st)
    plain.tile_channels = {k: v for k, v in st.tile_channels.items() if k not in RM.RECIPE}
    plain.levels = [copy.copy(L) for L in st.levels]
    for L in plain.levels:
        L.tiles = {k: v for k, v in L.tiles.items() if k not in RM.RECIPE}
        L._decoded = {}
    plain.recipe = {}
    return plain


def _save_png(path: Path, img: np.ndarray) -> None:
    Image = importlib.import_module("PIL.Image")

    metrics = _render("metrics")

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(metrics.to_srgb8(img)).save(path)


def _inside(bs, box) -> np.ndarray:
    """Level-0 bricks wholly inside ``box`` (store-local): the part of a hero store the renderer shows (its cover;
    the bricks around it carry surface the bake leaves to the body store, so their tiles are not filled)."""
    lv = bs.levels[0]
    lo = bs.origin + lv.coord * (8 * bs.cell)
    return ((lo >= box[0]) & (lo + 8 * bs.cell <= box[1])).all(1)


def continuity(bs, box, mm_unit: float = 1e-3, n_lines: int = 200, seed: int = 0) -> dict:
    """Height along short lines across level-0 brick faces on the skin inside ``box``: the largest jump between
    neighbouring samples (0.01 mm apart), in mm and against the slope bound times the step (a seam would jump by
    more)."""
    R = _render("recipe")

    rng = np.random.default_rng(seed)
    lv = bs.levels[0]
    side = 8 * bs.cell
    H, L = R.bounds(bs, mm_unit)
    cand = np.nonzero((H > 0.02) & _inside(bs, box))[0]
    pick = rng.choice(cand, size=min(n_lines, len(cand)), replace=False)
    worst, ratio = 0.0, 0.0
    step = 0.00001
    for b in pick:
        k = int(rng.integers(3))
        lo = bs.origin + lv.coord[b] * side
        p0 = lo + rng.random(3) * side
        p0[k] = lo[k]  # on the brick's lower face along axis k
        g = bs.gradient(p0[None])[0]
        if not np.linalg.norm(g) > 0:
            continue
        g /= np.linalg.norm(g)
        p0 = p0 - g * bs.sample(p0[None])[0]  # onto the surface
        e = np.zeros(3)
        e[k] = 1.0
        e = e - g * (e @ g)
        if np.linalg.norm(e) < 0.3:
            continue
        e /= np.linalg.norm(e)
        s = np.arange(-20, 21) * step
        q = p0 + s[:, None] * e
        n = np.tile(g, (len(q), 1))
        h = R.height(bs, q, n, mm_unit)
        jump = float(np.abs(np.diff(h)).max())
        worst = max(worst, jump)
        ratio = max(ratio, jump / (max(L[b], 1e-6) * step / mm_unit))
    return {"lines": int(len(pick)), "largest_jump_mm": round(worst, 5), "jump_over_slope_bound": round(ratio, 3)}


def bounds_check(bs, box, mm_unit: float = 1e-3, m: int = 200_000, seed: int = 1) -> dict:
    """The deepest relief and steepest slope at dense skin samples inside ``box`` against their brick's bounds."""
    FT = _render("field_tiles")
    R = _render("recipe")

    p, n = FT.surface_samples(bs, 4)
    if len(p) > m:
        sel = np.random.default_rng(seed).choice(len(p), m, replace=False)
        p, n = p[sel], n[sel]
    H, L = R.bounds(bs, mm_unit)
    row = bs.levels[0].find(np.floor((p - bs.origin) / (8 * bs.cell)).astype(np.int64))
    ok = row >= 0
    ok[ok] = _inside(bs, box)[row[ok]]
    p, n, row = p[ok], n[ok], row[ok]
    h = R.height(bs, p, n, mm_unit)
    e = 0.002 * mm_unit  # slope by central differences along two tangents (0.002 mm)
    t1 = np.cross(n, [0.0, 0.0, 1.0])
    t1[np.linalg.norm(t1, axis=1) < 1e-3] = [1.0, 0.0, 0.0]
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    sl = np.zeros(len(p))
    for t in (t1, t2):
        sl = np.maximum(sl, np.abs(R.height(bs, p + t * e, n, mm_unit) - R.height(bs, p - t * e, n, mm_unit)) / 0.004)
    return {"samples": int(len(p)), "deepest_over_bound": round(float((-h / np.maximum(H[row], 1e-9)).max()), 4),
            "steepest_over_bound": round(float((sl / np.maximum(L[row], 1e-9)).max()), 4),
            "outside_depth_bound": int((-h > H[row] + 1e-9).sum()), "outside_slope_bound": int((sl > L[row]).sum())}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--px", type=int, default=384)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--ref-cell-mm", type=float, default=REF_CELL * 1e3, help="the baked reference's cell")
    ap.add_argument("--views", nargs="*", default=None, help="only these views (pad, pad_oblique, nail_fold)")
    a = ap.parse_args(argv)
    src = founder()
    t0 = time.perf_counter()
    rs = RM.recipe_source(src)
    res = {"recipe_source_seconds": round(time.perf_counter() - t0, 1),
           "pattern": {f"{s}_{f}": fg.pattern for (s, f), fg in sorted(rs.fingers.items())},
           "minutiae": int(len(rs.minutiae)), "creases": int(len(rs.creases)), "ridge_breadth_mm": rs.breadth_mm}
    pvb, st, bs = procedural_vs_baked(src, rs, a.px, a.out, a.ref_cell_mm * 1e-3, a.views)
    pvb["reference_cell_mm"] = a.ref_cell_mm
    res["procedural_vs_baked"] = pvb
    _xf, box = fingertip_box(src)
    res["continuity"] = continuity(bs, box)
    res["bounds"] = bounds_check(bs, box)
    nb = st.nbytes()
    nbr = len(st.levels[0])
    res["bytes_per_brick"] = {"all": round(sum(nb.values()) / nbr, 1),
                              "recipe": round(sum(v for k, v in nb.items() if any(c in k for c in RM.RECIPE)) / nbr, 1)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "c2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
