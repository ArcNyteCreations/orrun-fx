# SPDX-License-Identifier: GPL-3.0-or-later
"""A grown plant as triangles with their colours: what every renderer, view and export can take."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import foliage as fo
from .leaf import leaf_colour
from .match import PLAIN, WOODY, Fit
from .bark import around
from .looks import ROUND, bark_look, flower_look, leaf_look
from ..terrain.fmath import hash2, unit
from .plant import Plant

THIN = 4.0  # times the radius of a twig's end: wood thinner than this may be left out from far away
ROUND_FROM = 0.05  # radius, m, of wood whose sides would show


@dataclass
class Piece:
    name: str  # leaf, flower, wood
    P: np.ndarray  # (n, 3)
    T: np.ndarray  # (m, 3)
    attrs: dict = field(default_factory=dict)  # a row a point
    look: str = ""
    seen: tuple = (0.1, 0.2, 0.05)  # its mean colour, for views that draw plain colours


def round_normals(P: np.ndarray, T: np.ndarray, on: np.ndarray | None = None) -> np.ndarray:
    """Which way a smooth surface through these points faces at each (n, 3); 0 where not ``on``."""
    A = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.stack([np.bincount(T.ravel(), np.repeat(A[:, k], 3), len(P)) for k in range(3)], 1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    if on is not None:
        N[~on] = 0.0
    return N.astype(np.float32)


def leaf_colours(p: Plant, o: fo.Organs) -> tuple[np.ndarray, np.ndarray]:
    """(reflected, let through) of each leaf, (n, 3) linear RGB: green by its pigments, turned where autumn has reached it."""
    L, st = p.species.leaf, p.state
    r2 = np.modf(o.rand * 97.31)[0]
    chl = L.chlorophyll * (0.78 + 0.44 * o.rand) * (0.92 + 0.16 * o.sun) * (0.35 + 0.65 * st.health) * (0.45 + 0.55 * st.open)
    car = L.carotenoid * (0.85 + 0.3 * r2)
    ant = np.full(len(o), float(L.anthocyanin)) + 2.0 * (1.0 - st.open)
    brown = np.full(len(o), float(L.brown)) + 0.25 * (1.0 - st.health) * (r2 > 0.4)
    # the sunny outside of the crown turns first
    t = np.clip((st.turned * 1.6 - 0.6 * (0.6 * o.rand + 0.4 * (1.0 - o.sun))) / 1.0, 0.0, 1.0)
    late = np.clip(st.turned * 2.0 - 1.0 + 0.5 * (r2 - 0.5), 0.0, 1.0)
    A = L.autumn
    chl, car = chl + (A[0] - chl) * t, car + (A[1] * (0.7 + 0.6 * r2) - car) * t
    ant, brown = ant + (A[2] * (0.35 + 1.3 * o.sun) - ant) * t, brown + (A[3] - brown) * t + 0.5 * late * t
    dry = np.clip(st.dry * 1.5 - 0.5 * r2, 0.0, 1.0)
    chl, brown = chl * (1.0 - 0.96 * dry), brown + (0.16 - brown * 0.3) * dry
    if o.dry is not None:  # single blades that dried early: pale straw
        chl, brown = chl * (1.0 - 0.95 * o.dry), brown + (0.06 - brown * 0.3) * o.dry
    return leaf_colour(chl, car, ant, brown, L.thick, L.tint)


def _organ(p: Plant, name: str, o: fo.Organs, fit: Fit = PLAIN) -> Piece:
    kind = name.rstrip("0123456789")
    if fit.wide != 1.0 and (kind == "leaf" or p.species.form not in WOODY):
        o = replace(o, sheet=replace(o.sheet, P=o.sheet.P * [1.0, fit.wide, 1.0]))
    P, T, at, part, _own = fo.sheets(o)
    k, F = len(o.sheet.P), p.species.flower
    if kind == "leaf":
        R, Q = (c * np.asarray(fit.tint) for c in leaf_colours(p, o))
        refl, thr = np.repeat(R, k, 0), np.repeat(Q, k, 0)
        look = leaf_look(p.species)
    else:
        col, inner, fruit = (np.asarray(c, float) for c in (F.colour, F.inner, F.fruit_colour))
        tone = np.repeat(0.88 + 0.24 * o.rand, k)[:, None]
        g = np.clip(1.0 - at[:, :1] * 2.2, 0.0, 1.0) ** 2
        refl = (col * (1 - g) + (0.5 * col + 0.5 * inner) * g) * tone * 0.75
        thr = col * tone * 0.35
        for v, c, q in ((1, np.array([0.09, 0.15, 0.04]), 0.15), (2, inner, 0.05), (3, fruit, 0.0), (5, 0.55 * inner + 0.2 * col, 0.03)):
            m = part == v
            refl[m], thr[m] = (c * tone)[m], (c * q * tone)[m]
        if kind == "cap":
            m = part == 1
            refl[m], thr[m] = (inner * tone)[m], 0.02
            m = part == 6
            refl[m], thr[m] = (np.minimum(1.1 * inner, 0.9) * tone)[m], 0.02
            m = part == 4
            refl[m], thr[m] = (col * tone * (0.75 + 0.35 * at[:, :1] ** 2))[m], 0.02
        if p.species.form not in WOODY:  # (a tree's far look is its leaves')
            refl, thr = refl * np.asarray(fit.tint), thr * np.asarray(fit.tint)
        look = flower_look(p.species, kind)
    attrs = {"at": at.astype(np.float32), "part": part.astype(np.float32), "reflect": refl.astype(np.float32), "through": thr.astype(np.float32)}
    if kind in ROUND:
        attrs["round"] = round_normals(P, T, np.isin(part, (1, 3, 4)))
    return Piece(name, P, T, attrs, look, tuple(float(x) for x in (refl + 0.5 * thr).mean(0)))


def wood_mesh(p: Plant, sides: int = 6, thinner: float = np.inf, twigs: bool = True, least: float = 0.0, budget: int = 0, twig: float = 1.0) -> Piece | None:
    """The wood thinner than ``thinner`` (radius, m) and the leafy twigs, as tubes. Thicker joints have more sides. ``least``:
    leave out wood thinner than this. ``budget``: how many joints of thin wood are drawn at most, for plants seen from far away; the ones
    that are stand for the others, so they are thicker, and ``twig`` times that (match.py)."""
    parts = []
    W = p.species.wood
    both = [sk for sk, use in ((p.wood, True), (p.leafy.twigs, twigs)) if sk is not None and use and len(sk)]
    many = sum(int(np.sum((sk.parent >= 0) & (sk.R < THIN * W.tip))) for sk in both)
    share = min(1.0, budget / max(many, 1)) if budget else 1.0
    for sk, use in ((p.wood, True), (p.leafy.twigs, twigs)):
        if sk is None or not use or not len(sk):
            continue
        path = sk.path_length()
        radius, drawn = None, np.ones(len(sk), bool)
        if budget:
            thin = sk.R < THIN * W.tip
            drawn = ~thin | (unit(hash2(np.arange(len(sk)), len(parts), 5, 63)) < share)
            radius = np.where(thin, sk.R * twig / share, sk.R)
        thick = sk.R >= max(6.0 * W.tip, 0.012)
        trunk = thick & (sk.R >= ROUND_FROM) & (sides > 3)  # (you may stand next to it)
        for k, keep in ((max(3, sides // 2), ~thick), (sides * 2, thick & ~trunk), (sides * 6, trunk)):
            keep = keep & (sk.R < thinner) & (sk.R >= least) & drawn
            if not keep.any():
                continue
            P, T, who, turn, begins = fo.tubes(sk, k, keep, radius)
            if not len(T):
                continue
            parts.append((P, T, around(np.where(begins, path[sk.parent[who]], path[who]), turn, sk.R[who])))
    if not parts:
        return None
    base = np.cumsum([0] + [len(a) for a, _, _ in parts[:-1]])
    P = np.concatenate([a for a, _, _ in parts])
    wood = np.concatenate([w for _, _, w in parts]).astype(np.float32)
    T = np.concatenate([t + b for (_, t, _), b in zip(parts, base, strict=True)])
    herb = p.species.form not in ("tree", "palm", "vine")
    if herb:  # green stems
        green = np.tile(np.array([0.07, 0.12, 0.03], np.float32), (len(P), 1))
        z = np.zeros((len(P), 3), np.float32)
        return Piece("wood", P, T, {"at": z, "part": np.ones(len(P), np.float32), "reflect": green, "through": green * 0.1, "round": round_normals(P, T)}, flower_look(p.species, "stem"), (0.07, 0.12, 0.03))
    return Piece("wood", P, T, {"wood": wood, "round": round_normals(P, T)}, bark_look(p.species), tuple(0.5 * a + 0.5 * b for a, b in zip(W.young, W.old, strict=True)))


def pieces(p: Plant, sides: int = 6, thinner: float = np.inf, twigs: bool = True, least: float = 0.0, organs: bool = True, budget: int = 0, fit: Fit = PLAIN) -> list[Piece]:
    """The whole plant as meshes, one for each look. ``organs`` off: only the wood. ``fit``: what makes a simple plant look like the
    full one (match.py)."""
    out = []
    w = wood_mesh(p, sides, thinner, twigs, least, budget, fit.twig)
    if w is not None:
        out.append(w)
    by: dict[str, list[Piece]] = {}
    for name, o in p.leafy.parts.items():
        if len(o) and organs:
            q = _organ(p, name, o, fit)
            by.setdefault(q.look, []).append(q)
    for look, qs in by.items():
        base = np.cumsum([0] + [len(q.P) for q in qs[:-1]])
        out.append(Piece(qs[0].name.rstrip("0123456789"), np.concatenate([q.P for q in qs]), np.concatenate([q.T + b for q, b in zip(qs, base, strict=True)]),
                         {k: np.concatenate([q.attrs[k] for q in qs]) for k in qs[0].attrs}, look, tuple(np.mean([q.seen for q in qs], 0))))
    return out
