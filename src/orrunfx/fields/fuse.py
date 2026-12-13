# SPDX-License-Identifier: GPL-3.0-or-later
"""Morphing and fusing (FS3, docs/FIELD_MODELING.md): parts that weld, liquid that hardens into a part, ice that
coats a part, and in-betweens of two parts that keep their volume.

**Welds.** Two hot parts that touch join by a round seam (an exact circular fillet, ``round`` union) whose radius
is how far the heat has soaked from the contact into the metal, ``2 sqrt(alpha t)`` (alpha = k / (rho c), the
thermal diffusivity), scaled by how close the contact is to melting: nothing below 0.6 of the melting point
(where forge welding starts), the full reach at the melting point. The contact temperature of two bodies
touching is their effusivity-weighted mean, ``(e_a T_a + e_b T_b) / (e_a + e_b)`` with ``e = sqrt(k rho c)``.
The seam never grows past half the thinner part's thickness (there is no more metal to flow). This is the
heat-conduction length of the joint, not a weld-pool simulation: the parts are taken to stay at their
temperatures while they touch.

**Hardening.** Liquid that froze (the fluid solver pins a particle once it has given up half its latent heat;
solvers/sph_fluid.py) becomes a solid part of the same mass at the solid's density, so metal shrinks as it
hardens: the particles are spread on a grid, and the surface is placed where the solid holds exactly that
volume. The shape lives in the same thin band tiles as melting (8 x 8 x 8 vertex tiles, only where the solid is).

**Ice.** Water freezing on a part colder than 0 C grows an ice layer whose thickness follows the one-phase
Stefan solution, ``s = 2 lambda sqrt(alpha_ice t)`` with ``lambda e^(lambda^2) erf(lambda) = Ste / sqrt(pi)``,
``Ste = c_ice (273.15 K - T_surface) / L`` (water at 0 C, the part holding its temperature), capped where only a
little water landed (its mass over the area it wets, as ice). The coat is the part's own distance moved out by
the thickness at each surface point, kept in band tiles over an offset of the part, so it follows every
curve and hollow exactly; its faces belong to a shape of their own tagged ``ice``.

**Morphs.** The in-between of two fields is ``(1 - t) a + t b`` (as smooth as its ends); keeping the volume
shifts it out or in until it holds the volume asked for, ``(1 - t) V_a + t V_b`` (just V_a when both ends
hold the same).
"""

from __future__ import annotations

import math

import numpy as np

from .model import FieldError, FieldModel

WELD_START = 0.6  # contact temperature (share of the melting point) where parts start to weld
BAND_CELLS = 3.0
SIGMA = 5.670374419e-8  # Stefan-Boltzmann [W/(m^2 K^4)]
FREEZE = 273.15  # K: water freezes


def _exact(f: FieldModel, p: np.ndarray) -> np.ndarray:
    """Exact distances (chunks of 200 points skip value culling, which far from the surface gives only a bound)."""
    r = f.recipe()
    return np.concatenate([r.distance(p[i:i + 200]) for i in range(0, len(p), 200)]) if len(p) else np.zeros(0)


def _grid(lo, hi, cells: int):
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    h = float(np.max(hi - lo)) / cells
    n = np.maximum(np.ceil((hi - lo) / h).astype(int) + 1, 2)
    axes = [lo[k] + h * np.arange(n[k]) for k in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3), h, n


def _need_heat(m) -> None:
    if m.melting_point <= 0 or m.specific_heat <= 0 or m.conductivity <= 0:
        raise FieldError(f"{m.name} has no melting point or heat values; only metals and ice weld or freeze")


# -- welds --------------------------------------------------------------------------------------------------
def effusivity(m) -> float:
    return math.sqrt(m.conductivity * m.density * m.specific_heat)


def contact_temperature(ta: float, ma, tb: float, mb) -> float:
    """Temperature at the contact of two bodies at ta and tb [K]."""
    ea, eb = effusivity(ma), effusivity(mb)
    return (ea * ta + eb * tb) / (ea + eb)


def weld_radius(ta: float, ma, tb: float, mb, seconds: float, cap: float = math.inf) -> float:
    """Radius of the weld seam [m] after ``seconds`` of contact."""
    for m in (ma, mb):
        _need_heat(m)
    if seconds <= 0:
        return 0.0
    melt = min(ma.melting_point, mb.melting_point)
    s = (contact_temperature(ta, ma, tb, mb) / melt - WELD_START) / (1.0 - WELD_START)
    s = min(max(s, 0.0), 1.0)
    s = s * s * (3.0 - 2.0 * s)  # smoothstep: no seam below the start, the full reach from the melting point
    soft = ma if ma.melting_point <= mb.melting_point else mb  # the softer metal flows
    alpha = soft.conductivity / (soft.density * soft.specific_heat)
    return float(s * min(2.0 * math.sqrt(alpha * seconds), cap))


def half_thickness(f: FieldModel, cells: int = 40) -> float:
    """The deepest point inside the part [m]: half the thickness of a plate, the radius of a rod."""
    lo, hi = f.bounds()
    p, h, _ = _grid(lo, hi, cells)
    d = _exact(f, p)
    best = p[np.argmin(d)]
    k = np.arange(-3, 4)
    off = np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3).astype(np.float64)
    for _ in range(8):  # zoom in on the deepest point (a coarse grid can miss the middle of a thin plate)
        q = best + off * (h / 3.0)
        dq = _exact(f, q)
        best, h = q[np.argmin(dq)], h / 3.0
        d = np.append(d, dq)
    return float(max(-d.min(), 0.0))


def weld(a: FieldModel, b: FieldModel, name: str, ta: float, ma, tb: float, mb, seconds: float,
         cap: float | None = None) -> tuple[FieldModel, float]:
    """``a`` and ``b`` joined by the seam their heat makes in ``seconds``. Returns the field and the radius."""
    if cap is None:
        cap = min(half_thickness(a), half_thickness(b))  # half the thinner part's thickness
    r = weld_radius(ta, ma, tb, mb, seconds, cap)
    node = {"kind": "union", "children": [a.root, b.root], "blend": "sharp"}
    if r > 0:
        node.update(blend="round", radius=r)
    return FieldModel.build(name, node, [a, b]), r


# -- morphs -------------------------------------------------------------------------------------------------
def solid_volume(d: np.ndarray, h: float) -> float:
    """Volume [m^3] inside the zero level of distances on a grid of spacing h (a one-cell linear ramp)."""
    return float(np.clip(0.5 - d / h, 0.0, 1.0).sum() * h ** 3)


_MORPH_GRIDS: dict = {}


def morph_shift(a: FieldModel, b: FieldModel, amount: float, cells: int = 72, target: float | None = None) -> float:
    """How far to move the in-between out (positive) so it holds ``target`` (default (1 - t) V_a + t V_b)."""
    key = (a.key(), b.key(), cells)
    hit = _MORPH_GRIDS.get(key)
    if hit is None:
        la, ha = a.bounds()
        lb, hb = b.bounds()
        lo, hi = np.minimum(la, lb), np.maximum(ha, hb)
        pad = 0.08 * float(np.max(hi - lo))
        p, h, _ = _grid(lo - pad, hi + pad, cells)
        hit = (_exact(a, p), _exact(b, p), h)
        if len(_MORPH_GRIDS) >= 8:
            _MORPH_GRIDS.pop(next(iter(_MORPH_GRIDS)))
        _MORPH_GRIDS[key] = hit
    da, db, h = hit
    t = float(amount)
    if target is None:
        target = (1.0 - t) * solid_volume(da, h) + t * solid_volume(db, h)
    m = (1.0 - t) * da + t * db
    lo_s, hi_s = -float(np.ptp(m)), float(np.ptp(m))
    for _ in range(60):  # volume grows with the shift: bisection
        s = 0.5 * (lo_s + hi_s)
        if solid_volume(m - s, h) < target:
            lo_s = s
        else:
            hi_s = s
        if hi_s - lo_s < 1e-4 * h:
            break
    return 0.5 * (lo_s + hi_s)


def morph(a: FieldModel, b: FieldModel, amount: float, name: str, keep_volume: bool = True,
          cells: int = 72) -> FieldModel:
    if not 0.0 <= amount <= 1.0:
        raise FieldError("amount must be 0 to 1")
    shift = morph_shift(a, b, amount, cells) if keep_volume and 0.0 < amount < 1.0 else 0.0
    return FieldModel.build(name, {"kind": "morph", "children": [a.root, b.root], "amount": float(amount),
                                   "shift": float(shift)}, [a, b])


# -- ice ----------------------------------------------------------------------------------------------------
def stefan_lambda(ste: float) -> float:
    """The root of lambda exp(lambda^2) erf(lambda) = Ste / sqrt(pi)."""
    if ste <= 0:
        return 0.0
    rhs = ste / math.sqrt(math.pi)
    lo, hi = 0.0, 3.0
    for _ in range(80):
        x = 0.5 * (lo + hi)
        if x * math.exp(x * x) * math.erf(x) < rhs:
            lo = x
        else:
            hi = x
    return 0.5 * (lo + hi)


def ice_thickness(surface_temperature: float, seconds: float) -> float:
    """Ice grown on a surface held at ``surface_temperature`` [K] under water at 0 C after ``seconds`` [m]."""
    from ..destruction.materials import structural

    ice = structural("ice")
    if seconds <= 0 or surface_temperature >= FREEZE:
        return 0.0
    ste = ice.specific_heat * (FREEZE - surface_temperature) / ice.latent_heat
    alpha = ice.conductivity / (ice.density * ice.specific_heat)
    return 2.0 * stefan_lambda(ste) * math.sqrt(alpha * seconds)


def _surface_tiles(f: FieldModel, st, lo_d: float, hi_d: float) -> list:
    """Band tiles that hold any point whose distance to ``f`` is within [lo_d, hi_d] (tested at tile centres,
    so whole tiles are skipped cheaply)."""
    from splatchar.model.band import SPAN

    lo, hi = f.bounds()
    keys = st.tiles_near(lo - hi_d - SPAN * st.cell, hi + hi_d + SPAN * st.cell)
    if not keys:
        return []
    k = np.asarray(keys, np.float64)
    c = (k * SPAN + 0.5 * SPAN) * st.cell
    half = 0.5 * math.sqrt(3.0) * SPAN * st.cell
    d = f.distance(c)  # a bound far away (right sign, never too far): skipping on it is safe
    keep = (d - half <= hi_d) & (d + half >= lo_d)
    return [keys[i] for i in np.flatnonzero(keep)]


def ice_coat(f: FieldModel, name: str, thickness: float, cell: float = 0.002, water=None,
             spread: float | None = None) -> tuple[FieldModel, dict]:
    """``f`` coated in ice ``thickness`` thick [m] (where water reached it: ``water`` = (points (N, 3), masses
    (N,)) caps it at the ice that water makes, spread over ``spread`` metres of surface). Returns the field and
    stats (tiles, band bytes, thickest)."""
    from splatchar.model.band import BandStore

    from ..destruction.materials import structural

    if thickness < 0 or cell <= 0:
        raise FieldError("thickness must be 0 or more and the cell positive")
    if thickness == 0:
        return f, {"tiles": 0, "band_bytes": 0, "thickest": 0.0}
    rho = structural("ice").density
    st = BandStore(cell)
    band = BAND_CELLS * cell
    sig = spread if spread is not None else 2.0 * cell
    if water is not None:
        wp, wm = np.asarray(water[0], np.float64).reshape(-1, 3), np.asarray(water[1], np.float64).reshape(-1)
        near = np.abs(_exact(f, wp)) < thickness + 3.0 * sig if len(wp) else np.zeros(0, bool)
        wp, wm = wp[near], wm[near]
    thickest = 0.0
    for k in _surface_tiles(f, st, -band, thickness + band):
        v = st.vertices(k).reshape(-1, 3)
        d = _exact(f, v)
        h = np.full(len(v), thickness)
        if water is not None:
            g = f.gradient(v)
            g /= np.maximum(np.linalg.norm(g, axis=1), 1e-12)[:, None]
            q = v - g * d[:, None]  # the surface point under each vertex
            areal = np.zeros(len(v))
            for s in range(0, len(wp), 512):
                r2 = ((q[:, None, :] - wp[None, s:s + 512]) ** 2).sum(-1)
                areal += (wm[None, s:s + 512] * np.exp(-0.5 * r2 / sig ** 2)).sum(1)
            h = np.minimum(h, areal / (2.0 * math.pi * sig ** 2) / rho)
        st.tile(k)[...] = (thickness - h).reshape(8, 8, 8).astype(np.float32)
        thickest = max(thickest, float(h.max()))
    st.tiles = {k: t for k, t in st.tiles.items()}
    sid = st.register()
    lo, hi = f.bounds()
    parts = {
        f"{name}:ice": {"kind": "sphere", "radius": 1e-6, "transform": {"translate": list(0.5 * (lo + hi))}},
        f"{name}:grow": {"kind": "offset", "child": f.root, "amount": float(thickness)},
        f"{name}:band": {"kind": "band", "child": f"{name}:grow", "band": sid, "reach": 0.0, "owner": f"{name}:ice"},
        f"{name}:shell": {"kind": "subtract", "children": [f"{name}:band", f.root]},
    }
    out = FieldModel.build(name, {"kind": "union", "children": [f.root, f"{name}:shell"]}, [f], parts)
    out = out.tagged(name, {"material": "ice", "form": "solid", "thickness": 0.0, "grain": [0.0, 0.0, 0.0]})
    # the ice tag covers only the coat's own shape (its smallest subtree), never the part it coats
    tags = out.tags
    tags[name]["root"] = f"{name}:ice"
    return FieldModel(out.nodes, out.root, tags), {"tiles": len(st.tiles), "band_bytes": st.nbytes(),
                                                   "thickest": thickest, "band": sid}


# -- hardening ----------------------------------------------------------------------------------------------
def solid_from_points(points: np.ndarray, masses: np.ndarray, density: float, name: str, cell: float = 0.002,
                      spacing: float | None = None) -> tuple[FieldModel, dict]:
    """A solid part from frozen liquid particles: the mass ``masses.sum()`` at ``density`` (the solid's), the
    surface where the spread-out particles hold exactly that volume. Returns the field and stats."""
    from splatchar.model.band import SPAN, BandStore

    x = np.asarray(points, np.float64).reshape(-1, 3)
    m = np.asarray(masses, np.float64).reshape(-1)
    if len(x) == 0 or m.sum() <= 0:
        raise FieldError("no frozen liquid yet")
    vol = m / density
    target = float(vol.sum())
    s = spacing if spacing is not None else float(np.median(vol) ** (1.0 / 3.0))
    R = max(2.0 * s, 2.5 * cell)  # each particle spreads over this radius (cubic spline)
    band = BAND_CELLS * cell
    o = (np.floor((x.min(0) - R - 2 * band) / cell)).astype(int)
    e = (np.ceil((x.max(0) + R + 2 * band) / cell)).astype(int)
    shape = e - o + 1
    if int(np.prod(shape)) > 8_000_000:  # seven float64 grids of this size are made below
        raise FieldError("the frozen liquid spans too many cells; use a bigger cell")
    phi = np.zeros(shape)
    r = math.ceil(R / cell)
    base = np.floor(x / cell).astype(int) - o
    frac = x / cell - np.floor(x / cell)
    norm = 8.0 / (math.pi * R ** 3)  # 3D cubic spline (support R)
    for dx in range(-r, r + 2):
        for dy in range(-r, r + 2):
            for dz in range(-r, r + 2):
                off = np.array([dx, dy, dz])
                q = (off - frac) * cell
                u = np.linalg.norm(q, axis=1) / R
                w = np.where(u < 0.5, 1 - 6 * u ** 2 + 6 * u ** 3, np.where(u < 1, 2 * (1 - u) ** 3, 0.0)) * norm
                sel = w > 0
                if sel.any():
                    idx = base[sel] + off
                    np.add.at(phi, (idx[:, 0], idx[:, 1], idx[:, 2]), w[sel] * vol[sel])
    gx, gy, gz = np.gradient(phi, cell)
    gn = np.sqrt(gx * gx + gy * gy + gz * gz)
    gmin = 0.5 / R  # phi rises from 0 to 1 over about 2 R
    lo_t, hi_t = 0.02, 0.98
    for _ in range(50):  # the solid's volume falls as the level rises
        tau = 0.5 * (lo_t + hi_t)
        d = np.clip((tau - phi) / np.maximum(gn, gmin), -band, band)
        if solid_volume(d, cell) > target:
            lo_t = tau
        else:
            hi_t = tau
    tau = 0.5 * (lo_t + hi_t)
    d = np.clip((tau - phi) / np.maximum(gn, gmin), -band, band)
    lo_w, hi_w = o * cell, e * cell
    st = BandStore(cell)
    centre, size = 0.5 * (lo_w + hi_w), hi_w - lo_w
    for k in st.tiles_near(lo_w, hi_w):
        v = st.vertices(k).reshape(-1, 3)
        ijk = np.rint(v / cell).astype(int) - o
        inside = np.all((ijk >= 0) & (ijk < shape), axis=1)
        dv = np.full(len(v), band)
        c = np.clip(ijk, 0, shape - 1)
        dv[inside] = d[c[inside, 0], c[inside, 1], c[inside, 2]]
        q = np.abs(v - centre) - 0.5 * size  # the box under the band
        bd = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
        corr = np.maximum(dv, bd) - bd
        st.tile(k)[...] = corr.reshape(8, 8, 8).astype(np.float32)
    st.sync()
    sid = st.register()
    reach = 0.0  # the solid never reaches past the box under it
    parts = {f"{name}:box": {"kind": "box", "size": list(size), "transform": {"translate": list(centre)}}}
    f = FieldModel.build(name, {"kind": "band", "child": f"{name}:box", "band": sid, "reach": reach}, [], parts)
    return f, {"tiles": len(st.tiles), "band_bytes": st.nbytes(), "volume": target, "level": tau, "span": SPAN}
