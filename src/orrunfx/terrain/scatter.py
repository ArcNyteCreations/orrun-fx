# SPDX-License-Identifier: GPL-3.0-or-later
"""Scatter on a terrain: rocks, trees, scree as instance points (docs/plans/terrain.md, decision 6).

A pure function of world position, like every fine layer: candidate points sit one per world cell of
``spacing`` metres (cell (i, j) hashes to a jittered spot, a keep value, a scale, a yaw and an asset), so any
region or tile split gives the same points. Density comes from a material weight and/or a mask, read at the
point from a five-sample stencil (slope from its own neighbours), never from a tile raster.

Output (dict of arrays): ``position`` (n, 3), ``normal`` (n, 3), ``orient`` (n, 4: w, x, y, z), ``pscale`` (n,),
``id`` (n,), ``asset`` (n,), ``layer`` (n,) (index of the scatter stage), as point-instancer attributes.
"""

from __future__ import annotations

import numpy as np

from .core import HIDDEN_LAYERS, MATERIALS, Terrain, _sun, _surface
from .fmath import fcos, fsin, hash2, rehash, unit
from .shapes import eval_mask


def point_layers(t: Terrain, x, y, step: float) -> dict:
    """Every layer at scattered points (slope and normal from samples ``step`` metres away)."""
    x = np.asarray(x, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    X = np.stack([x, x + step, x - step, x, x])
    Y = np.stack([y, y, y, y + step, y - step])
    h, layers = t._eval(X, Y, step=step)
    dzdx = (h[1] - h[2]) / (2 * step)
    dzdy = (h[3] - h[4]) / (2 * step)
    g = np.sqrt(dzdx * dzdx + dzdy * dzdy)
    from .fmath import fatan2

    out = {k: v[0] for k, v in layers.items() if k not in ("gx", "gy")}
    out["bent"] = out["curvature"]
    out["sun"] = _sun(dzdx, dzdy)
    out["height"] = h[0]
    out["slope"] = np.degrees(fatan2(g, 1.0))
    out["curvature"] = (h[1] + h[2] + h[3] + h[4] - 4 * h[0]) / (step * step)
    nz = 1.0 / np.sqrt(1.0 + g * g)
    out["normal"] = np.stack([-dzdx * nz, -dzdy * nz, nz], -1)
    out["x"], out["y"] = x, y
    _surface(t, out)
    if any(s["kind"] == "snow" for s in t.stages):  # the height stays the ground's own: what grows is rooted under the snow
        from . import snow

        snow.add(t, out, out["height"], step)
    for k in HIDDEN_LAYERS:
        out.pop(k, None)
    return out


def scatter(t: Terrain, box, stage_index: int | None = None) -> dict:
    """The scatter points of every scatter stage (or just ``stage_index``) inside ``box`` (x0, y0, x1, y1)."""
    parts = []
    for si, s in enumerate(t.stages):
        if s["kind"] != "scatter" or (stage_index is not None and si != stage_index):
            continue
        sp = max(float(s.get("spacing", 8.0)), 0.05)
        x0, y0, x1, y1 = box
        i = np.arange(int(np.floor(x0 / sp)), int(np.ceil(x1 / sp)) + 1)
        j = np.arange(int(np.floor(y0 / sp)), int(np.ceil(y1 / sp)) + 1)
        I, J = (a.ravel() for a in np.meshgrid(i, j))
        salt = 9000 + 17 * si
        h0 = hash2(I, J, t.seed, salt)
        h1, h2, h3, h4, h5 = (rehash(h0, k) for k in (1, 2, 3, 4, 5))
        x = (I + unit(h1)) * sp
        y = (J + unit(h2)) * sp
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        x, y, I, J, h3, h4, h5 = (a[inside] for a in (x, y, I, J, h3, h4, h5))
        if not len(x):
            continue
        L = point_layers(t, x, y, sp * 0.25)
        dens = np.full(len(x), float(s.get("density", 1.0)))
        mat = s.get("material", "")
        if mat:
            if mat not in MATERIALS:
                raise ValueError(f"scatter material must be one of {', '.join(MATERIALS)}")
            dens = dens * L["materials"][:, MATERIALS.index(mat)]
        if s.get("mask"):
            dens = dens * eval_mask(s["mask"], x, y, L, t.extent())
        dens = dens * (L["slope"] <= float(s.get("slope_max", 90.0)))
        dens = dens * ~np.isfinite(L["water"])  # nothing under a lake
        keep = unit(h3) < dens
        if not keep.any():
            continue
        lo, hi = s.get("scale", (0.6, 1.4))[:2]
        u4 = unit(h4)[keep]
        pscale = lo + (hi - lo) * u4
        yaw = unit(h5)[keep] * 2.0 * np.pi
        nrm = L["normal"][keep]
        align = float(s.get("align", 0.5))
        up = np.array([0.0, 0.0, 1.0])
        n = (1 - align) * up + align * nrm
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        # orientation = tilt to the normal, then yaw about it
        axis = np.cross(np.broadcast_to(up, n.shape), n)
        sn = np.linalg.norm(axis, axis=1)
        cs = n[:, 2]
        ang = np.arctan2(sn, cs)
        axis = np.where(sn[:, None] > 1e-9, axis / np.where(sn > 1e-9, sn, 1.0)[:, None], [1.0, 0.0, 0.0])
        qt = np.concatenate([np.cos(ang / 2)[:, None], axis * np.sin(ang / 2)[:, None]], 1)
        qy = np.stack([fcos(yaw / 2), 0 * yaw, 0 * yaw, fsin(yaw / 2)], 1)
        q = _qmul(qt, qy)
        assets = max(1, int(s.get("assets", 1)))
        asset = (rehash(h0[inside][keep], 6) % np.uint64(assets)).astype(np.int64)
        z = L["height"][keep] - float(s.get("sink", 0.1)) * pscale
        parts.append({"position": np.stack([x[keep], y[keep], z], 1), "normal": nrm, "orient": q,
                      "pscale": pscale, "id": (I[keep].astype(np.int64) * 1_000_003 + J[keep]) * 64 + si,
                      "asset": asset, "layer": np.full(int(keep.sum()), si)})
    keys = ("position", "normal", "orient", "pscale", "id", "asset", "layer")
    if not parts:
        return {"position": np.zeros((0, 3)), "normal": np.zeros((0, 3)), "orient": np.zeros((0, 4)),
                "pscale": np.zeros(0), "id": np.zeros(0, np.int64), "asset": np.zeros(0, np.int64),
                "layer": np.zeros(0, np.int64)}
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def _qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


