# SPDX-License-Identifier: GPL-3.0-or-later
"""Visible stitching and fasteners: thread, twine, leather cord, sinew, wire and chain along seams, and
rivets, grommets, studs and spikes on panels.

A seam's ``stitch`` (``Seam.stitch``) picks a style from ``STITCH_STYLES`` and may override its colour,
diameter, stitch length (``spacing``), ``pattern``, how far in from the edge the holes sit (``inset``) and
the gap a lacing leaves between the edges. ``stitch_layout`` places the holes once, on the flat pattern,
as points on the cloth's triangles; ``stitch_curves`` then reads them off the simulated cloth each frame,
so the stitches ride on it: each stitch passes over the cloth's outer face, down through its hole and
along the inner face, as real thread does. Cord is a curve with a width; a renderer sweeps it.

Fasteners (``Garment.fasteners``) are placed the same way, at a pattern point, and ``fastener_meshes``
builds each as a small mesh on the cloth's surface, facing out. A grommet punches its own hole (see
``fastener_holes``); a rivet with ``to`` joins two layers (``fastener_pairs``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from .pattern import check_open, in_open

PATTERNS = ("running", "saddle", "backstitch", "whip", "cross", "blanket", "zigzag", "lace")
KINDS = ("thread", "twine", "cord", "sinew", "wire", "chain")


@dataclass(frozen=True)
class StitchStyle:
    name: str
    label: str
    kind: str  # thread | twine | cord | sinew | wire | chain (a renderer may instance links for chain)
    diameter: float  # m
    color: tuple[float, float, float]  # linear RGB, 0..1
    spacing: float  # stitch length: distance between holes along the seam [m]
    pattern: str
    inset: float  # holes this far in from each edge [m]
    gap: float = 0.0  # edges left this far apart (lacing) [m]
    emission: float = 0.0  # glow strength for a renderer (sci-fi thread); 0 = none
    stiffness: float = 2.0e3  # seam spring while sewing [N/m] (VBD)


STITCH_STYLES: dict[str, StitchStyle] = {s.name: s for s in (
    StitchStyle("thread", "Thread", "thread", 0.0004, (0.85, 0.83, 0.78), 0.003, "saddle", 0.004),
    StitchStyle("heavy_thread", "Heavy thread", "thread", 0.0009, (0.80, 0.62, 0.30), 0.005, "saddle", 0.005),
    StitchStyle("twine", "Twine", "twine", 0.0016, (0.62, 0.50, 0.33), 0.008, "whip", 0.006),
    StitchStyle("leather_cord", "Leather cord", "cord", 0.003, (0.30, 0.17, 0.08), 0.018, "lace", 0.010, gap=0.006),
    StitchStyle("sinew", "Sinew", "sinew", 0.0011, (0.82, 0.74, 0.55), 0.006, "saddle", 0.005),
    StitchStyle("wire", "Wire", "wire", 0.0010, (0.70, 0.70, 0.72), 0.010, "whip", 0.006, stiffness=6.0e3),
    StitchStyle("chain", "Chain", "chain", 0.004, (0.55, 0.55, 0.57), 0.020, "lace", 0.012, gap=0.008),
    StitchStyle("glow_thread", "Glow thread", "thread", 0.0006, (0.2, 0.9, 1.0), 0.004, "zigzag", 0.004, emission=4.0),
)}  # fmt: skip


@dataclass(frozen=True)
class FastenerStyle:
    name: str
    label: str
    kind: str  # rivet | grommet | stud | spike
    diameter: float  # m (a grommet's outer diameter)
    height: float  # m: how far it stands off the cloth
    color: tuple[float, float, float]
    metal: str  # a renderer's look name (brass, steel, copper, ...)
    shape: str  # dome | flat | pyramid | cone | ring


FASTENER_KINDS = ("rivet", "grommet", "stud", "spike", "button")
FASTENER_STYLES: dict[str, FastenerStyle] = {s.name: s for s in (
    FastenerStyle("brass_rivet", "Brass rivet", "rivet", 0.008, 0.002, (0.78, 0.60, 0.25), "brass", "dome"),
    FastenerStyle("copper_rivet", "Copper rivet", "rivet", 0.009, 0.0025, (0.72, 0.40, 0.25), "copper", "dome"),
    FastenerStyle("steel_rivet", "Steel rivet", "rivet", 0.007, 0.0015, (0.62, 0.63, 0.65), "steel", "flat"),
    FastenerStyle("steel_grommet", "Steel grommet", "grommet", 0.012, 0.0015, (0.62, 0.63, 0.65), "steel", "ring"),
    FastenerStyle("brass_grommet", "Brass grommet", "grommet", 0.012, 0.0015, (0.78, 0.60, 0.25), "brass", "ring"),
    FastenerStyle("copper_stud", "Copper stud", "stud", 0.010, 0.004, (0.72, 0.40, 0.25), "copper", "dome"),
    FastenerStyle("pyramid_stud", "Pyramid stud", "stud", 0.010, 0.005, (0.62, 0.63, 0.65), "steel", "pyramid"),
    FastenerStyle("black_spike", "Black spike", "spike", 0.010, 0.018, (0.06, 0.06, 0.07), "black_steel", "cone"),
    FastenerStyle("horn_button", "Horn button", "button", 0.018, 0.0035, (0.16, 0.09, 0.05), "horn", "button"),
    FastenerStyle("wood_button", "Wooden button", "button", 0.020, 0.004, (0.33, 0.19, 0.09), "wood", "button"),
    FastenerStyle("bone_button", "Bone button", "button", 0.016, 0.003, (0.78, 0.71, 0.58), "bone", "button"),
    FastenerStyle("brass_button", "Brass button", "button", 0.016, 0.006, (0.78, 0.60, 0.25), "brass", "dome"),
    FastenerStyle("pewter_button", "Pewter button", "button", 0.016, 0.006, (0.45, 0.45, 0.46), "steel", "dome"),
    FastenerStyle("wood_toggle", "Wooden toggle", "button", 0.038, 0.010, (0.33, 0.19, 0.09), "wood", "toggle"),
    FastenerStyle("brass_clasp", "Brass clasp", "stud", 0.034, 0.005, (0.78, 0.60, 0.25), "brass", "dome"),
    FastenerStyle("steel_clasp", "Steel clasp", "stud", 0.034, 0.005, (0.62, 0.63, 0.65), "steel", "dome"),
)}  # fmt: skip
DEFAULT_FASTENER = {"rivet": "brass_rivet", "grommet": "steel_grommet", "stud": "copper_stud", "spike": "black_spike", "button": "horn_button"}


def list_stitch_styles() -> list[dict]:
    return [asdict(s) for s in STITCH_STYLES.values()]


def list_fastener_styles() -> list[dict]:
    return [asdict(s) for s in FASTENER_STYLES.values()]


def _color(c, what: str) -> tuple[float, float, float]:
    try:
        rgb = tuple(float(x) for x in c)
    except TypeError:
        raise ValueError(f"{what}: color is three numbers 0..1") from None
    if len(rgb) != 3 or not all(0.0 <= x <= 1.0 for x in rgb):
        raise ValueError(f"{what}: color is three numbers 0..1, not {c!r}")
    return rgb  # type: ignore[return-value]


def resolve_stitch(stitch: dict | None) -> StitchStyle | None:
    """The style a seam's ``stitch`` names, with its overrides applied (checked). None: a plain seam."""
    if stitch is None:
        return None
    if not isinstance(stitch, dict):
        raise ValueError("a seam's stitch is a dict like {'style': 'thread'}")
    d = dict(stitch)
    name = d.pop("style", "thread")
    if name not in STITCH_STYLES:
        raise ValueError(f"unknown stitch style {name!r}; choose from {', '.join(STITCH_STYLES)}")
    st = STITCH_STYLES[name]
    known = {"color", "diameter", "spacing", "pattern", "inset", "gap", "emission", "label", "kind"}
    if set(d) - known:
        raise ValueError(f"unknown stitch setting {sorted(set(d) - known)}; settable: {', '.join(sorted(known))}")
    if "color" in d:
        d["color"] = _color(d["color"], f"stitch {name!r}")
    for k in ("diameter", "spacing", "inset", "gap", "emission"):
        if k in d:
            d[k] = float(d[k])
    st = replace(st, **d)
    if st.pattern not in PATTERNS:
        raise ValueError(f"unknown stitch pattern {st.pattern!r}; choose from {', '.join(PATTERNS)}")
    if st.kind not in KINDS:
        raise ValueError(f"unknown stitch kind {st.kind!r}; choose from {', '.join(KINDS)}")
    if not 0 < st.diameter <= 0.02 or not 0 < st.spacing <= 0.2 or not 0 < st.inset <= 0.05:
        raise ValueError(f"stitch {name!r}: diameter (0, 2 cm], spacing (0, 20 cm] and inset (0, 5 cm]")
    if not 0 <= st.gap <= 0.05 or st.emission < 0:
        raise ValueError(f"stitch {name!r}: gap is 0 to 5 cm and emission is not negative")
    return st


def fastener_style(f) -> FastenerStyle:
    """A fastener's style with its own diameter and colour applied (checked)."""
    if f.kind not in FASTENER_KINDS:
        raise ValueError(f"fastener {f.name!r}: kind must be one of {', '.join(FASTENER_KINDS)}")
    name = f.style or DEFAULT_FASTENER[f.kind]
    if name not in FASTENER_STYLES:
        raise ValueError(f"fastener {f.name!r}: unknown style {name!r}; choose from {', '.join(FASTENER_STYLES)}")
    st = FASTENER_STYLES[name]
    if f.diameter:
        if not 0.001 <= f.diameter <= 0.08:
            raise ValueError(f"fastener {f.name!r}: diameter is 1 mm to 8 cm")
        st = replace(st, diameter=float(f.diameter), height=st.height * f.diameter / st.diameter)
    if f.color is not None:
        st = replace(st, color=_color(f.color, f"fastener {f.name!r}"))
    return st


def check_fastener(f, panels) -> FastenerStyle:
    names = {p.name for p in panels}
    st = fastener_style(f)
    if f.panel not in names:
        raise ValueError(f"fastener {f.name!r}: no panel {f.panel!r}")
    if f.to is not None:
        if f.kind not in ("rivet", "button") or len(f.to) != 3 or f.to[0] not in names or f.to[0] == f.panel:
            raise ValueError(f"fastener {f.name!r}: only a rivet or a button joins a second layer, given as (panel, u, v) of another panel")
    return st


def fastener_holes(fasteners, panel_name: str) -> list[tuple[float, float, float]]:
    """Square holes a panel's grommets punch (their inner opening), as ``Panel.holes`` rows."""
    out = []
    for f in fasteners or ():
        if f.kind == "grommet" and f.panel == panel_name:
            out.append((float(f.u), float(f.v), 0.45 * fastener_style(f).diameter))
    return out


# -- placing points on the pattern ------------------------------------------------------------
def locate(uv: np.ndarray, rest: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangle and barycentric weights of each uv point among ``tris`` (rows of ``rest``); points just
    outside the cloth (an edge, a hole) take the nearest triangle, clamped onto it."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    a, b, c = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
    v0, v1 = b - a, c - a
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    den = np.where(np.abs(den) < 1e-18, 1e-18, den)
    out_t = np.zeros(len(uv), np.int64)
    out_w = np.zeros((len(uv), 3))
    for i, p in enumerate(uv):
        d = p - a
        w1 = (d[:, 0] * v1[:, 1] - d[:, 1] * v1[:, 0]) / den
        w2 = (v0[:, 0] * d[:, 1] - v0[:, 1] * d[:, 0]) / den
        w0 = 1.0 - w1 - w2
        worst = np.minimum(np.minimum(w0, w1), w2)
        k = int(np.argmax(worst))
        w = np.clip(np.array([w0[k], w1[k], w2[k]]), 0.0, None)
        out_t[i], out_w[i] = k, w / w.sum()
    return out_t, out_w


@dataclass
class Anchors:
    """Points on the cloth: triangle (global vertex ids), barycentric weights, side (+1 outer face)."""

    tri: np.ndarray  # (n, 3) vertex ids
    w: np.ndarray  # (n, 3)
    side: np.ndarray  # (n,) +1 or -1: which way the cloth's outer face points against the triangle normal

    def frame(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions, outward unit normals and a unit tangent at each point on cloth positions ``x``."""
        a, b, c = x[self.tri[:, 0]], x[self.tri[:, 1]], x[self.tri[:, 2]]
        p = a * self.w[:, :1] + b * self.w[:, 1:2] + c * self.w[:, 2:3]
        n = np.cross(b - a, c - a)
        n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None] * self.side[:, None]
        t = b - a
        t = t - n * np.sum(t * n, axis=1)[:, None]
        t = t / np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
        return p, n, t


def _anchors(gm, panel: int, uv: np.ndarray) -> Anchors:
    sel = np.flatnonzero(gm.tri_panel == panel)
    tris = gm.triangles[sel]
    k, w = locate(uv, gm.rest, tris)
    tri = tris[k]
    # outer face: the side facing away from the garment's middle at its start pose
    x = gm.positions
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    n = np.cross(b - a, c - a)
    p = a * w[:, :1] + b * w[:, 1:2] + c * w[:, 2:3]
    away = np.sum(n * (p - x.mean(axis=0)), axis=1)
    side = np.where(away < 0, -1.0, 1.0)
    return Anchors(tri=tri, w=w, side=side)


def _edge_at(uv_edge: np.ndarray, shares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points at the given shares of arc length along an edge polyline, and the unit tangent there."""
    seg = np.diff(uv_edge, axis=0)
    ln = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(ln)])
    s = np.clip(shares, 0, 1) * cum[-1]
    k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    f = ((s - cum[k]) / np.maximum(ln[k], 1e-12))[:, None]
    return uv_edge[k] + f * seg[k], seg[k] / np.maximum(ln[k], 1e-12)[:, None]


def _inset(gm, panel: int, pts: np.ndarray, tangent: np.ndarray, inset: float) -> np.ndarray:
    """Points ``inset`` in from the edge, square to it, on the panel's inside."""
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    sel = gm.triangles[gm.tri_panel == panel]
    probe = pts + normal * inset
    k, _ = locate(probe, gm.rest, sel)
    inside = np.array([_in_tri(gm.rest[sel[i]], q) for i, q in zip(k, probe, strict=True)])
    return np.where(inside[:, None], probe, pts - normal * inset)


def _in_tri(t: np.ndarray, q: np.ndarray, tol: float = 1e-9) -> bool:
    a, b, c = t
    v0, v1, d = b - a, c - a, q - a
    den = v0[0] * v1[1] - v0[1] * v1[0]
    if abs(den) < 1e-18:
        return False
    w1 = (d[0] * v1[1] - d[1] * v1[0]) / den
    w2 = (v0[0] * d[1] - v0[1] * d[0]) / den
    return w1 >= -tol and w2 >= -tol and 1 - w1 - w2 >= -tol


# -- stitches ---------------------------------------------------------------------------------
@dataclass
class StitchRun:
    """One continuous thread of a seam: its points on the cloth in order, each over (+1) or under (-1)."""

    seam: int
    style: StitchStyle
    anchors: Anchors
    over: np.ndarray  # (n,) +1 on the outer face, -1 on the inner


def _threads(pattern: str, n: int) -> list[list[tuple[str, int, int]]]:
    """Each thread of a pattern as (side "A"/"B", hole k, +1 over / -1 under) in order.

    A-holes sit on panel a, B-holes on panel b at the same shares along the seam; the "B half" holes
    used by slanted patterns sit half a stitch on (they are B-holes k of a second set, written "H")."""
    out: list[list[tuple[str, int, int]]] = []
    if pattern == "running":
        t, s = [], 1
        for k in range(n):
            t += [("A", k, s), ("A", k, -s)]
            s = -s
        out.append(t[1:-1] if len(t) > 2 else t)
    elif pattern in ("saddle", "backstitch"):
        out.append([("A", k, 1) for k in range(n)])
        out.append([("A", k, -1) for k in range(n)])
    elif pattern in ("whip", "blanket"):
        t = []
        for k in range(n):
            t += [("A", k, -1), ("A", k, 1), ("H", k, 1), ("H", k, -1)]
        out.append(t)
    elif pattern == "cross":
        t1, t2 = [], []
        for k in range(n - 1):
            t1 += [("A", k, -1), ("A", k, 1), ("B", k + 1, 1), ("B", k + 1, -1)]
            t2 += [("B", k, -1), ("B", k, 1), ("A", k + 1, 1), ("A", k + 1, -1)]
        out += [t1, t2]
    elif pattern == "zigzag":
        t = []
        for k in range(n):
            t += [("A", k, 1), ("H", k, 1)]
        out.append(t)
        out.append([("A", k, -1) for k in range(n)])
    elif pattern == "lace":
        for first, other in (("A", "B"), ("B", "A")):
            t, side = [], first
            for k in range(n):
                cross_to = other if side == first else first
                t += [(side, k, -1), (side, k, 1)]
                if k + 1 < n:
                    t += [(cross_to, k + 1, 1), (cross_to, k + 1, -1)]
                side = cross_to
            # every other row: the thread crosses over, then runs underneath to the next hole on its side
            out.append(t)
    return out


def stitch_layout(gm, panels, seams) -> list[StitchRun]:
    """Place every stitched seam's holes on a built garment (``pattern.build_garment``)."""
    index = {p.name: i for i, p in enumerate(panels)}
    runs: list[StitchRun] = []
    for si, s in enumerate(seams):
        st = resolve_stitch(getattr(s, "stitch", None))
        if st is None:
            continue
        pa, pb = index[s.a], index[s.b]
        ea = np.asarray(gm.panel_edges[pa][s.a_edge])
        eb = np.asarray(gm.panel_edges[pb][s.b_edge])
        eb = eb[::-1] if s.reverse else eb
        ua, ub = gm.rest[ea], gm.rest[eb]
        length = float(np.linalg.norm(np.diff(ua, axis=0), axis=1).sum())
        n = max(2, int(round(length / st.spacing)))
        shares = (np.arange(n) + 0.5) / n
        half = np.minimum(shares + 0.5 / n, 1.0 - 0.25 / n)
        pts_a, tan_a = _edge_at(ua, shares)
        pts_b, tan_b = _edge_at(ub, shares)
        pts_h, tan_h = _edge_at(ub, half)
        holes = {
            "A": (pa, _inset(gm, pa, pts_a, tan_a, st.inset)),
            "B": (pb, _inset(gm, pb, pts_b, tan_b, st.inset)),
            "H": (pb, _inset(gm, pb, pts_h, tan_h, st.inset)),
        }
        placed = {key: _anchors(gm, p, uv) for key, (p, uv) in holes.items()}
        ripped = check_open(getattr(s, "open", None), f"seam {si}")
        at = {"A": shares, "B": shares, "H": half}
        for whole in _threads(st.pattern, n):
            # a ripped stretch has no stitches: the thread breaks into the pieces either side of it
            keep = [not (ripped and in_open([at[h][k]], ripped)[0]) for h, k, _ in whole]
            pieces, cur = [], []
            for item, k in zip(whole, keep, strict=True):
                if k:
                    cur.append(item)
                elif cur:
                    pieces.append(cur)
                    cur = []
            pieces.append(cur)
            for thread in pieces:
                if len(thread) < 2:
                    continue
                runs.append(_run(si, st, placed, thread))
    return runs


def _run(si: int, st: StitchStyle, placed: dict, thread) -> StitchRun:
    tri = np.array([placed[h].tri[k] for h, k, _ in thread])
    w = np.array([placed[h].w[k] for h, k, _ in thread])
    side = np.array([placed[h].side[k] for h, k, _ in thread])
    over = np.array([o for _, _, o in thread], float)
    return StitchRun(si, st, Anchors(tri, w, side), over)


def stitch_curves(runs: list[StitchRun], x: np.ndarray, thickness: float = 0.001) -> list[np.ndarray]:
    """Each thread's points on cloth positions ``x`` (one garment's), lifted half the cloth's
    ``thickness`` plus the thread's radius off the outer or inner face."""
    out = []
    for r in runs:
        p, n, _ = r.anchors.frame(x)
        lift = 0.5 * thickness + 0.5 * r.style.diameter
        out.append(p + n * (r.over * lift)[:, None])
    return out


# -- fasteners --------------------------------------------------------------------------------
@dataclass
class FastenerPlace:
    fastener: object
    style: FastenerStyle
    anchors: Anchors  # one point


def fastener_layout(gm, panels, fasteners) -> list[FastenerPlace]:
    index = {p.name: i for i, p in enumerate(panels)}
    out = []
    for f in fasteners or ():
        st = check_fastener(f, panels)
        uv = np.array([[f.u, f.v]], float)
        out.append(FastenerPlace(f, st, _anchors(gm, index[f.panel], uv)))
    return out


def fastener_pairs(gm, panels, fasteners) -> list[tuple[int, int]]:
    """Vertex pairs a rivet through two layers joins (nearest mesh points to each end)."""
    index = {p.name: i for i, p in enumerate(panels)}
    out = []
    for f in fasteners or ():
        if f.to is None:
            continue
        check_fastener(f, panels)
        ends = []
        for pn, u, v in ((f.panel, f.u, f.v), f.to):
            ids = np.flatnonzero(gm.vertex_panel == index[pn])
            d = np.linalg.norm(gm.rest[ids] - np.array([u, v], float), axis=1)
            ends.append(int(ids[int(np.argmin(d))]))
        out.append((ends[0], ends[1]))
    return out


def _ring(n: int) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.column_stack([np.cos(a), np.sin(a)])


def _lathe(profile: list[tuple[float, float]], seg: int) -> tuple[np.ndarray, np.ndarray]:
    """A closed turned shape: (radius, z) from the top of its axis to the bottom."""
    ring = _ring(seg)
    rows = [np.column_stack([ring * r, np.full(seg, z)]) for r, z in profile[1:-1]]
    v = np.concatenate([*rows, [[0.0, 0.0, profile[0][1]], [0.0, 0.0, profile[-1][1]]]])
    n, top = len(rows), len(rows) * seg
    i = np.arange(seg)
    j = (i + 1) % seg
    f = [np.column_stack([np.full(seg, top), i, j])]
    for k in range(n - 1):
        a, b, c, d = k * seg + i, k * seg + j, (k + 1) * seg + j, (k + 1) * seg + i
        f += [np.column_stack([a, d, c]), np.column_stack([a, c, b])]
    f.append(np.column_stack([np.full(seg, top + 1), (n - 1) * seg + j, (n - 1) * seg + i]))
    return v, np.concatenate(f)


def fastener_shape(st: FastenerStyle, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """A fastener's mesh in its own frame: (x, y) on the cloth, z out of it (z = 0 the cloth face)."""
    r, h = 0.5 * st.diameter, st.height
    seg = 12
    ring = _ring(seg)
    if st.shape == "ring":  # grommet: a flat washer standing h off the face, open in the middle
        inner, outer = 0.45 * r, r
        v = np.concatenate([np.column_stack([ring * outer, np.zeros(seg)]), np.column_stack([ring * outer, np.full(seg, h)]),
                            np.column_stack([ring * inner, np.full(seg, h)]), np.column_stack([ring * inner, np.zeros(seg)])])  # fmt: skip
        f = []
        for k in range(4):
            for i in range(seg):
                j = (i + 1) % seg
                a, b = k * seg + i, k * seg + j
                c, d = ((k + 1) % 4) * seg + j, ((k + 1) % 4) * seg + i
                f += [(a, b, c), (a, c, d)]
        return v, np.array(f)
    if st.shape in ("cone", "pyramid"):
        m = 4 if st.shape == "pyramid" else seg
        base = _ring(m) * r
        v = np.concatenate([np.column_stack([base, np.zeros(m)]), [[0.0, 0.0, h]], [[0.0, 0.0, 0.0]]])
        f = [(i, (i + 1) % m, m) for i in range(m)] + [((i + 1) % m, i, m + 1) for i in range(m)]
        return v, np.array(f)
    if st.shape == "button":  # turned: a raised rim round a dished middle with four holes (dark dimples hold the thread)
        return _lathe([(0.0, 0.35 * h), (0.62 * r, 0.35 * h), (0.74 * r, 0.95 * h), (0.88 * r, h), (r, 0.7 * h), (r, 0.3 * h), (0.85 * r, 0.0), (0.0, 0.0)], 24)
    if st.shape == "toggle":  # a peg lying on the cloth
        v, f = _lathe([(0.0, r), (0.5 * h, 0.94 * r), (0.62 * h, 0.7 * r), (0.5 * h, 0.12 * r), (0.5 * h, -0.12 * r), (0.62 * h, -0.7 * r), (0.5 * h, -0.94 * r), (0.0, -r)], 16)
        return v[:, [2, 0, 1]] + [0.0, 0.0, 0.62 * h], f
    # dome or flat cap: rings rising to a top point
    rows = 3 if st.shape == "dome" else 1
    v = [np.column_stack([ring * r, np.zeros(seg)])]
    for k in range(1, rows + 1):
        a = 0.5 * math.pi * k / (rows + 1)
        v.append(np.column_stack([ring * r * math.cos(a), np.full(seg, h * math.sin(a) if rows > 1 else h)]))
    top = len(v) * seg
    v = np.concatenate([*v, [[0.0, 0.0, h]], [[0.0, 0.0, 0.0]]])
    f = []
    for k in range(rows):
        for i in range(seg):
            j = (i + 1) % seg
            a, b, c, d = k * seg + i, k * seg + j, (k + 1) * seg + j, (k + 1) * seg + i
            f += [(a, b, c), (a, c, d)]
    f += [(rows * seg + i, rows * seg + (i + 1) % seg, top) for i in range(seg)]
    f += [((i + 1) % seg, i, top + 1) for i in range(seg)]
    return v, np.array(f)


def fastener_meshes(places: list[FastenerPlace], x: np.ndarray, thickness: float = 0.001):
    """Each fastener as (points, triangles) on cloth positions ``x``: on the outer face (a rivet also
    gets its back washer on the inner face)."""
    out = []
    for fp in places:
        p, n, t = fp.anchors.frame(x)
        p, n, t = p[0], n[0], t[0]
        b = np.cross(n, t)
        v, f = fastener_shape(fp.style, fp.fastener.kind)
        frame = np.stack([t, b, n])
        top = p + n * 0.5 * thickness + v @ frame
        if fp.fastener.kind in ("rivet", "grommet"):  # the back: a flat washer on the inner face
            back = replace(fp.style, shape="ring" if fp.fastener.kind == "grommet" else "flat", height=0.4 * fp.style.height)
            vb, fb = fastener_shape(back, fp.fastener.kind)
            vb = vb * np.array([1.0, 1.0, -1.0])
            bottom = p - n * 0.5 * thickness + vb @ frame
            f = np.concatenate([f, fb[:, ::-1] + len(top)])
            top = np.concatenate([top, bottom])
        out.append((top, f))
    return out


# -- frays (loose threads where a seam was ripped) --------------------------------------------
@dataclass
class FrayPlace:
    """Threads hanging off a ripped edge: each from its old hole (``hole``) over the edge (``edge``)."""

    style: StitchStyle
    hole: Anchors
    edge: Anchors
    length: np.ndarray  # (n,) m past the edge, varied a little thread by thread
    over: np.ndarray  # (n,) +1 / -1: the face the thread was on


def fray_layout(gm, panels, frays) -> list[FrayPlace]:
    """Place each ``scene.Fray``'s threads on a built garment: one per old stitch hole along its part of the edge."""
    index = {p.name: i for i, p in enumerate(panels)}
    out = []
    for f in frays or ():
        if f.panel not in index:
            raise ValueError(f"fray names unknown panel {f.panel!r}")
        pi = index[f.panel]
        edges = gm.panel_edges[pi]
        if not 0 <= f.edge < len(edges):
            raise ValueError(f"fray: panel {f.panel!r} has no edge {f.edge}")
        lo, hi = sorted((float(f.start), float(f.end)))
        lo, hi = max(0.0, lo), min(1.0, hi)
        if hi - lo < 1e-6:
            continue
        st = resolve_stitch(f.stitch) or STITCH_STYLES["thread"]
        uv = gm.rest[np.asarray(edges[f.edge])]
        length = float(np.linalg.norm(np.diff(uv, axis=0), axis=1).sum()) * (hi - lo)
        n = max(1, int(round(length / st.spacing)))
        shares = lo + (hi - lo) * (np.arange(n) + 0.5) / n
        pts, tan = _edge_at(uv, shares)
        holes = _inset(gm, pi, pts, tan, st.inset)
        rim = _inset(gm, pi, pts, tan, min(st.inset, 0.0005) * 0.5)
        k = np.arange(n)
        wobble = 0.55 + 0.45 * np.abs(np.sin(k * 12.9898 + f.edge * 78.233))  # a ragged, repeatable spread
        out.append(FrayPlace(st, _anchors(gm, pi, holes), _anchors(gm, pi, rim), float(f.length) * wobble,
                             np.where(k % 2 == 0, 1.0, -1.0)))  # fmt: skip
    return out


def fray_curves(places: list[FrayPlace], x: np.ndarray, thickness: float = 0.001) -> list[np.ndarray]:
    """Each loose thread as 4 points: its hole, the edge, then curling off past the edge and drooping."""
    out = []
    for f in places:
        h, n, _ = f.hole.frame(x)
        e, _, _ = f.edge.frame(x)
        lift = (0.5 * thickness + 0.5 * f.style.diameter) * f.over[:, None]
        away = e - h
        away /= np.maximum(np.linalg.norm(away, axis=1), 1e-12)[:, None]
        L = f.length[:, None]
        p0, p1 = h + n * lift, e + n * lift
        p2 = e + away * (0.5 * L) + n * (lift + 0.15 * L * f.over[:, None])
        p3 = e + away * L - n * (0.25 * L)  # the free end droops
        out += list(np.stack([p0, p1, p2, p3], 1))
    return out


@dataclass
class Trims:
    """A garment's stitches and fasteners, placed once; ``curves``/``meshes`` read them off any frame."""

    runs: list[StitchRun]
    fasteners: list[FastenerPlace]
    thickness: float
    frays: list[FrayPlace] = ()  # type: ignore[assignment]

    def curves(self, x: np.ndarray) -> list[np.ndarray]:
        """Each stitch thread (one per ``runs`` entry)."""
        return stitch_curves(self.runs, x, self.thickness)

    def loose(self, x: np.ndarray) -> list[np.ndarray]:
        """Each frayed edge's loose threads, (n, 4, 3) per ``frays`` entry."""
        out, curves = [], fray_curves(list(self.frays), x, self.thickness)
        k = 0
        for f in self.frays:
            n = len(f.length)
            out.append(np.asarray(curves[k:k + n]).reshape(n, 4, 3))
            k += n
        return out

    def meshes(self, x: np.ndarray):
        return fastener_meshes(self.fasteners, x, self.thickness)


def garment_trims(g, gm=None) -> Trims:
    """Stitches and fasteners of a ``scene.Garment`` on its mesh (built here unless given): the
    vertex order matches the cloth solvers' ``positions(g.name)``."""
    from . import materials as mats
    from .pattern import build_garment

    fasteners = getattr(g, "fasteners", ()) or ()
    gm = gm if gm is not None else build_garment(g.panels, g.seams, g.resolution, g.tacks, fasteners)
    thick = max(mats.sheet(p.material).thickness for p in g.panels)
    return Trims(stitch_layout(gm, g.panels, g.seams), fastener_layout(gm, g.panels, fasteners), thick,
                 fray_layout(gm, g.panels, getattr(g, "frays", ()) or ()))  # fmt: skip


def has_trims(g) -> bool:
    return (bool(getattr(g, "fasteners", None)) or bool(getattr(g, "frays", None))
            or any(getattr(s, "stitch", None) for s in g.seams))  # fmt: skip


def seam_rest(g, gm, contact_gap: float) -> np.ndarray | None:
    """Rest length of each seam pair of ``gm`` (``seam_pairs`` order): a laced seam's edges stay its
    stitch's ``gap`` apart, every other join closes to ``contact_gap``. None when nothing is laced."""
    gaps = []
    for s in g.seams:
        st = resolve_stitch(getattr(s, "stitch", None))
        gaps.append(st.gap if st is not None else 0.0)
    if not any(gaps):
        return None
    owner = np.asarray(gm.seam_of_pair)
    per = np.array([gaps[i] if i < len(gaps) else 0.0 for i in owner], float)
    return np.maximum(per, contact_gap)


def seam_stiffness(seam) -> float:
    """Spring stiffness of a seam while sewing (VBD): the seam's own when set, else its stitch style's."""
    st = resolve_stitch(getattr(seam, "stitch", None))
    own = float(seam.stiffness)
    return st.stiffness if st is not None and own == 2.0e3 else own
