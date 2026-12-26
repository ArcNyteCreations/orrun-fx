# SPDX-License-Identifier: GPL-3.0-or-later
"""Feathers with real barbs (docs/FEATHERS.md, docs/plans/feathers.md).

On a wire a feather is one shaft curve (points, and ``N``: the way its face looks), so every hair tool works on it. What it looks
like up close is its *type*: the shaft, and the barbs on both sides in **sheet coordinates** (``u``: how far along the shaft, ``x``:
how far to the side, both as shares of the feather's length). The sheet is the shaft swept sideways, so a barb lies on it however
the shaft bends or twists, and what keeps two sheets apart (feather_layers.py) keeps their barbs apart. Barbs are made at the end
from the types and never stored, as fur is.

A type lies flat: root at 0, shaft along +y, face up (+z), its right side at +x.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core.geometry import Geometry

EPS = 1e-12
STATIONS = 33  # of a type's shaft
PARTS = ("shaft", "left", "right")


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), EPS)


def smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# -- a type -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatherType:
    name: str
    length: float  # m, along the shaft
    shaft: np.ndarray  # (STATIONS, 3) at even steps along it, as shares of the length
    shaft_radius: np.ndarray  # (STATIONS,) m
    shaft_cd: np.ndarray  # (STATIONS, 3)
    barbs: np.ndarray  # (2, B, M, 2): side (left, right), barb from the root up, point from the shaft out, (u, x)
    cd: np.ndarray  # (2, B, M, 3)
    loose: np.ndarray  # (2, B): 0 hooked to its neighbours, 1 down
    cup: float = 0.0  # how far the vane curves down to its edges: z = -cup x^2 (shares of the length)
    picture: str = ""  # a file with its colours and alpha, laid out as feather_card.frame says (a traced feather's photo)

    @property
    def count(self) -> int:
        return self.barbs.shape[1]

    def resampled(self, count: int, points: int) -> FeatherType:
        """The same feather with other numbers of barbs and points on each."""
        if (count, points) == self.barbs.shape[1:3]:
            return self
        return replace(self, barbs=_grid(self.barbs, count, points), cd=_grid(self.cd, count, points),
                       loose=_grid(self.loose[..., None, None], count, 1)[..., 0, 0])

    def edges(self, u: np.ndarray) -> np.ndarray:
        """(2, len(u)) how far the vane reaches to the left and right at ``u`` (positive shares of the length)."""
        out = np.zeros((2, len(u)))
        for s in range(2):
            b = np.abs(self.barbs[s, :, :, 1])
            at = np.concatenate([self.barbs[s, 0, :, 0], self.barbs[s, 1:, -1, 0]])
            w = np.concatenate([b[0], b[1:, -1]])
            at = np.maximum.accumulate(at)
            out[s] = np.interp(u, at, w, left=0.0, right=0.0)
        return out


def _grid(a: np.ndarray, count: int, points: int) -> np.ndarray:
    """(2, B, M, k) read at ``count`` x ``points`` even places."""
    for axis, n in ((1, count), (2, points)):
        m = a.shape[axis]
        if m == n:
            continue
        x = np.linspace(0.0, m - 1.0, n) if n > 1 else np.zeros(1)
        i = np.minimum(x.astype(int), max(m - 2, 0))
        f = (x - i).reshape([-1 if k == axis else 1 for k in range(a.ndim)])
        a = np.take(a, i, axis) * (1 - f) + np.take(a, np.minimum(i + 1, m - 1), axis) * f
    return a


# -- making a type ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Barbs:
    """How barbs grow between a shaft and two edges."""

    per_cm: float = 14.0  # barbs a centimetre of shaft, each side
    points: int = 7
    angle: float = 45.0  # degrees between barb and shaft where they part
    curve: float = 0.35  # how far barbs bend towards the tip (0 straight)
    begin: float = 0.12  # share of the shaft that is bare quill
    down: float = 0.0  # share of the vane, from its base, that is down


def edge_shape(v: np.ndarray, widest: float, tip: float, base: float) -> np.ndarray:
    """0..1: how wide a vane is from its base (v = 0) to its tip (1). ``tip``: 0 pointed, 1 blunt. ``base``: 0 narrow, 1 full."""
    a = float(np.clip(widest, 0.02, 0.98))
    up = np.clip(v / a, 0.0, 1.0)
    rise = np.sin(0.5 * np.pi * up) ** (1.4 - 1.1 * np.clip(base, 0.0, 1.0))
    t = np.clip((v - a) / (1.0 - a), 0.0, 1.0)
    e = 1.5 + 4.5 * float(np.clip(tip, 0.0, 1.0))
    return rise * (1.0 - t**e) ** (1.0 - 0.45 * float(np.clip(tip, 0.0, 1.0)))


def settings_edges(width: float, balance: float, widest: float, tip: float, base: float, begin: float) -> np.ndarray:
    """(2, 129, 2) the two edges as (u, x) lines, from settings. ``width`` as a share of the length."""
    v = np.linspace(0.0, 1.0, 129)
    w = width * edge_shape(v, widest, tip, base)
    u = begin + (1.0 - begin) * v
    return np.stack([np.column_stack([u, -w * balance]), np.column_stack([u, w * (1.0 - balance)])])


def grow_barbs(edge: np.ndarray, B: int, spec: Barbs, along: np.ndarray | None = None) -> np.ndarray:
    """(B, M, 2) barbs of one side, from the shaft (x = 0) to ``edge``, a (k, 2) line of (u, x) from the vane's base to its tip.
    Barbs leave at ``spec.angle``, end evenly along the edge and close over the tip. ``along`` (k, 2): drawn barb angles, rows of
    (u, degrees)."""
    v = np.linspace(0.0, 1.0, B)
    begin = float(edge[0, 0])
    u0 = begin + (max(float(edge[-1, 0]), begin + 1e-6) - begin) * v * 0.985
    ang = np.full(B, float(spec.angle)) if along is None or not len(along) else np.interp(u0, along[:, 0], along[:, 1])
    cot = 1.0 / np.tan(np.radians(np.clip(ang, 8.0, 90.0)))
    seg = np.linalg.norm(np.diff(edge, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s = s / max(s[-1], EPS)
    # where each barb meets the edge: the first place at or past its slanted line (u - u0 = |x| cot)
    past = edge[None, :, 0] - u0[:, None] - np.abs(edge[None, :, 1]) * cot[:, None]
    hit = np.argmax(past >= 0.0, axis=1)
    none = ~(past >= 0.0).any(1)
    hit[none] = len(edge) - 1
    lo = np.maximum(hit - 1, 0)
    a, b = past[np.arange(B), lo], past[np.arange(B), hit]
    f = np.where(b - a > EPS, np.clip(-a / np.where(b - a > EPS, b - a, 1.0), 0.0, 1.0), 1.0)
    end = s[lo] + (s[hit] - s[lo]) * f
    end = np.maximum.accumulate(end)
    # barbs near the tip all want its very end; spread them out so the vane closes evenly
    k = int(np.argmax(end >= 0.999)) if (end >= 0.999).any() else B - 1
    turn = max(1, min(k, int(0.8 * B)))
    if turn < B - 1:
        rest = np.linspace(0.0, 1.0, B - turn)
        end[turn:] = end[turn] + (1.0 - end[turn]) * rest if end[turn] < 0.999 else end[turn:]
    end = _spread(end)
    tip = np.column_stack([np.interp(end, s, edge[:, 0]), np.interp(end, s, edge[:, 1])])
    root = np.column_stack([u0, np.zeros(B)])
    t = np.linspace(0.0, 1.0, spec.points)[None, :, None]
    d = tip - root
    # a bow towards the tip: leaves the shaft wider than its chord and turns up along the way
    mid = root + 0.5 * d + np.column_stack([-np.abs(d[:, 1]), np.zeros(B)]) * 0.5 * spec.curve * np.minimum(cot, 1.5)[:, None]
    mid[:, 0] = np.maximum(mid[:, 0], root[:, 0])
    return (1 - t) ** 2 * root[:, None] + 2 * t * (1 - t) * mid[:, None] + t**2 * tip[:, None]


def _spread(end: np.ndarray) -> np.ndarray:
    """Rising numbers with no two alike and no big jump: evened out a little, ends kept."""
    out = end.copy()
    for _ in range(max(4, len(end) // 6)):
        out[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
    out = out + np.linspace(0.0, 1e-6, len(out))
    return np.clip((out - out[0]) / max(out[-1] - out[0], EPS) * (1.0 - end[0]) + end[0], 0.0, 1.0)


@dataclass(frozen=True)
class Paint:
    """A feather's colours from settings (screen values, as Cd)."""

    colour: tuple = (0.36, 0.27, 0.2)
    tip_colour: tuple = (0.2, 0.14, 0.1)
    tip_share: float = 0.15
    bar_colour: tuple = (0.75, 0.66, 0.52)
    bars: float = 0.0
    bar_width: float = 0.3
    edge_colour: tuple = (0.6, 0.5, 0.38)
    edge_share: float = 0.0
    shaft_colour: tuple = (0.8, 0.72, 0.58)
    down_colour: tuple = (0.62, 0.58, 0.54)

    def on(self, uv: np.ndarray, edge: np.ndarray, begin: float, loose: np.ndarray) -> np.ndarray:
        """Colours at sheet places ``uv`` (..., 2); ``edge``: how near the vane's rim each is (0 shaft .. 1 rim)."""
        v = np.clip((uv[..., 0] - begin) / max(1.0 - begin, EPS), 0.0, 1.0)
        c = np.broadcast_to(np.asarray(self.colour, float), (*v.shape, 3)).copy()

        def over(w, colour):
            c[:] = c + np.clip(w, 0.0, 1.0)[..., None] * (np.asarray(colour, float) - c)

        if self.bars > 0:
            wave = np.abs(np.mod(v * self.bars, 1.0) - 0.5) * 2.0  # 1 in the middle of the gap, 0 in a bar's middle
            over(smooth01((self.bar_width - wave) / 0.12 + 0.5), self.bar_colour)
        if self.edge_share > 0:
            over(smooth01((edge - (1.0 - self.edge_share)) / 0.1 + 0.5), self.edge_colour)
        if self.tip_share > 0:
            over(smooth01((v - (1.0 - self.tip_share)) / 0.06 + 0.5), self.tip_colour)
        over(loose, self.down_colour)
        return c


def make_type(name: str, length: float, edges, spec: Barbs, paint=None, shaft: np.ndarray | None = None,
              radius: tuple[float, float] = (1.2e-3, 0.15e-3), cup: float = 0.0, along=None, shaft_cd=None) -> FeatherType:
    """A type from its two edges ((k, 2) lines of (u, x), left and right). ``paint``: a :class:`Paint` or a function of
    sheet places giving colours. ``shaft`` (k, 3): its line as shares of the length (straight when left out)."""
    begin = float(min(edges[0][0, 0], edges[1][0, 0]))
    B = max(4, round(spec.per_cm * 100.0 * length * (1.0 - begin)))
    along = along or (None, None)
    barbs = np.stack([grow_barbs(np.asarray(edges[s], float), B, spec, along[s]) for s in range(2)])
    v = np.linspace(0.0, 1.0, B)
    loose = np.tile(1.0 - smooth01((v - spec.down) / 0.08 + 0.5) if spec.down > 0 else np.zeros(B), (2, 1))
    paint = paint or Paint()
    if isinstance(paint, Paint):
        t = np.broadcast_to(np.linspace(0.0, 1.0, spec.points), barbs.shape[:3])
        cd = paint.on(barbs, t, begin, np.broadcast_to(loose[..., None], barbs.shape[:3]))
        shaft_cd = np.tile(np.asarray(paint.shaft_colour, float), (STATIONS, 1)) if shaft_cd is None else shaft_cd
    else:
        cd = np.asarray(paint(barbs.reshape(-1, 2)), float).reshape(*barbs.shape[:3], 3)
        if shaft_cd is None:
            shaft_cd = paint(np.column_stack([np.linspace(0.0, 1.0, STATIONS), np.zeros(STATIONS)]))
    u = np.linspace(0.0, 1.0, STATIONS)
    line = np.column_stack([np.zeros(STATIONS), u, np.zeros(STATIONS)]) if shaft is None else even_line(shaft, STATIONS)
    r = radius[0] + (radius[1] - radius[0]) * u**0.8
    return FeatherType(name, float(length), line, r, np.asarray(shaft_cd, float), barbs, cd, loose, float(cup))


def even_line(P: np.ndarray, n: int) -> np.ndarray:
    """A (k, 3) line at ``n`` even steps, scaled to length 1."""
    P = np.asarray(P, float)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if s[-1] <= EPS:
        raise ValueError("the shaft has no length")
    at = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(at, s, P[:, k]) for k in range(P.shape[1])]) / s[-1]


# -- a type on a wire --------------------------------------------------------------------------------------------------------
def to_geometry(types: list[FeatherType]) -> Geometry:
    """Types as curves you can look at: the shaft, then every barb. Several lie side by side."""
    pts, size, cols, wid, sheet, part, name, length, cup, loose, picture = ([] for _ in range(11))
    left = 0.0
    for k, t in enumerate(types):
        B, M = t.barbs.shape[1:3]
        reach = np.abs(t.barbs[..., 1]).max(axis=(1, 2)) * t.length
        x0 = 0.0 if k == 0 else left + reach[0] + 0.1 * t.length
        left = x0 + reach[1]
        u = np.linspace(0.0, 1.0, STATIONS)
        lay = np.column_stack([u, np.zeros(STATIONS)])
        flat = t.barbs.reshape(-1, 2)
        place = np.concatenate([lay, flat])
        P = on_shaft(t.shaft[None], np.tile([0.0, 0.0, 1.0], (1, STATIONS, 1)), place[None], np.array([t.cup]))[0] * t.length
        pts.append(P + [x0, 0.0, 0.0])
        size.append(np.concatenate([[STATIONS], np.full(2 * B, M)]))
        cols.append(np.concatenate([t.shaft_cd, t.cd.reshape(-1, 3)]))
        gap = 0.5 * (1.0 - t.barbs[0, 0, 0, 0]) * t.length / B
        wid.append(np.concatenate([t.shaft_radius, np.full(len(flat), 0.7 * gap)]))
        sheet.append(place)
        part.append(np.concatenate([[0], np.full(B, 1), np.full(B, 2)]))
        name.append(np.full(1 + 2 * B, t.name, object))
        length.append(np.full(1 + 2 * B, t.length))
        cup.append(np.full(1 + 2 * B, t.cup))
        picture.append(np.full(1 + 2 * B, t.picture, object))
        loose.append(np.concatenate([[0.0], t.loose.ravel()]))
    g = Geometry.from_points(np.concatenate(pts))
    size = np.concatenate(size)
    g.vertex_point = np.arange(int(size.sum()), dtype=np.int64)
    g.prim_start = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
    g.prim_closed = np.zeros(len(size), bool)
    g.set_attrib("point", "Cd", np.concatenate(cols))
    g.set_attrib("point", "width", np.concatenate(wid))
    g.set_attrib("point", "sheet", np.concatenate(sheet))
    g.set_attrib("prim", "feather_type", np.concatenate(name), type="string")
    if any(t.picture for t in types):
        g.set_attrib("prim", "picture", np.concatenate(picture), type="string")
    g.set_attrib("prim", "part", np.concatenate(part), type="int")
    for k, a in (("feather_length", length), ("cup", cup), ("loose", loose)):
        g.set_attrib("prim", k, np.concatenate(a))
    return g


def from_geometry(g: Geometry) -> list[FeatherType]:
    """The types a wire carries. Raises ValueError when it carries none."""
    need = [("prim", k) for k in ("feather_type", "part", "feather_length", "cup", "loose")] + [("point", "sheet")]
    if not g.count("prim") or not all(g.has_attrib(c, k) for c, k in need):
        raise ValueError("these are not feather types (Feather Shape and Trace Feather make them)")
    names = np.asarray(g.read("prim", "feather_type")).astype(str)
    part = np.asarray(g.read("prim", "part"))
    size = np.diff(g.prim_start)
    out: list[FeatherType] = []
    for name in dict.fromkeys(names.tolist()):
        if not name:
            continue
        me = np.flatnonzero(names == name)
        shaft, L, R = (me[part[me] == k] for k in range(3))
        if len(shaft) != 1:
            raise ValueError(f"two feather types are called {name!r}; give each its own name")
        if not len(L) or len(L) != len(R) or len(np.unique(size[np.r_[L, R]])) != 1:
            raise ValueError(f"feather type {name!r} has lost some of its barbs; wire it straight from its Feather Shape")

        def rows(prims):
            return g.vertex_point[g.prim_start[prims][:, None] + np.arange(size[prims[0]])]

        sh, both = rows(shaft)[0], np.stack([rows(L), rows(R)])
        length = float(g.read("prim", "feather_length")[shaft[0]])
        P = np.asarray(g.P)[sh]
        line = even_line(P - P[0], STATIONS)
        cd = np.asarray(g.read("point", "Cd"), float) if g.has_attrib("point", "Cd") else np.full((g.count("point"), 3), 0.5)
        width = np.asarray(g.read("point", "width"), float) if g.has_attrib("point", "width") else np.full(g.count("point"), 5e-4)
        out.append(FeatherType(name, length, line, width[sh], cd[sh], np.asarray(g.read("point", "sheet"), float)[both],
                               cd[both], np.stack([np.asarray(g.read("prim", "loose"), float)[L],
                                                   np.asarray(g.read("prim", "loose"), float)[R]]),
                               float(g.read("prim", "cup")[shaft[0]]),
                               str(np.asarray(g.read("prim", "picture"), object)[shaft[0]]) if g.has_attrib("prim", "picture") else ""))
    return out


# -- feathers as sheets --------------------------------------------------------------------------------------------------------
def tangents(P: np.ndarray) -> np.ndarray:
    """(S, n, 3) direction along each shaft."""
    t = np.empty_like(P)
    t[:, 1:-1] = P[:, 2:] - P[:, :-2]
    t[:, 0], t[:, -1] = P[:, 1] - P[:, 0], P[:, -1] - P[:, -2]
    return unit(t)


def squared(N: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Normals made square to the shaft."""
    n = N - np.sum(N * T, -1, keepdims=True) * T
    weak = np.linalg.norm(n, axis=-1) < 1e-6
    if weak.any():
        t = T[weak]
        n[weak] = np.cross(t, np.where(np.abs(t[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]))
    return unit(n)


def even_shafts(P: np.ndarray, N: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shafts (S, k, 3) and their normals at ``n`` even steps along a smooth curve through the points: (P, N, lengths)."""
    from scipy.interpolate import CubicSpline

    S, k = P.shape[:2]
    if not S:
        return np.zeros((0, n, 3)), np.zeros((0, n, 3)), np.zeros(0)
    P = np.asarray(P, float)
    N = squared(np.asarray(N, float), tangents(P))
    if k == 2:
        fine_P, fine_N = P, N
    else:
        x = np.linspace(0.0, 1.0, k)
        f = np.linspace(0.0, 1.0, max(4 * (k - 1), 3 * (n - 1)) + 1)
        fine_P = CubicSpline(x, P, axis=1)(f)
        i = np.minimum((f * (k - 1)).astype(int), k - 2)
        w = (f * (k - 1) - i)[None, :, None]
        fine_N = N[:, i] * (1 - w) + N[:, i + 1] * w
    d = np.linalg.norm(np.diff(fine_P, axis=1), axis=2)
    s = np.concatenate([np.zeros((S, 1)), np.cumsum(d, 1)], 1)
    L = s[:, -1]
    at = np.linspace(0.0, 1.0, n)[None] * L[:, None]
    F = s.shape[1]
    shift = np.arange(S)[:, None] * (float(L.max()) * 2.0 + 1.0)  # one search over all shafts
    i = np.searchsorted((s + shift).ravel(), (at + shift).ravel(), side="right").reshape(S, n) - 1 - np.arange(S)[:, None] * F
    i = np.clip(i, 0, F - 2)
    r = np.arange(S)[:, None]
    span = s[r, i + 1] - s[r, i]
    w = np.where(span > EPS, (at - s[r, i]) / np.where(span > EPS, span, 1.0), 0.0)[..., None]
    Q = fine_P[r, i] * (1 - w) + fine_P[r, i + 1] * w
    M = fine_N[r, i] * (1 - w) + fine_N[r, i + 1] * w
    return Q, squared(M, tangents(Q)), L


def on_shaft(P: np.ndarray, N: np.ndarray, uv: np.ndarray, cup: np.ndarray, off: np.ndarray | None = None) -> np.ndarray:
    """Sheet places to the world. ``P``, ``N`` (S, n, 3): shafts at even steps; ``uv`` (S, q, 2) shares of each length; ``cup`` (S,);
    ``off`` (S, q): how far off the sheet, a share too. Past its ends the shaft goes on straight."""
    S, n = P.shape[:2]
    L = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1)[:, None]
    T = tangents(P)
    N = squared(N, T)
    X = np.cross(T, N)
    a = uv[..., 0] * (n - 1)
    i = np.clip(a.astype(int), 0, n - 2)
    w = np.clip(a - i, 0.0, 1.0)[..., None]
    r = np.arange(S)[:, None]

    def at(A):
        return A[r, i] * (1 - w) + A[r, i + 1] * w

    x = uv[..., 1]
    z = -cup[:, None] * x * x + (0.0 if off is None else off)
    past = np.clip(uv[..., 0] - 1.0, 0.0, None) + np.clip(uv[..., 0], None, 0.0)
    return at(P) + (L * x)[..., None] * unit(at(X)) + (L * z)[..., None] * unit(at(N)) + (L * past)[..., None] * at(T)


# -- barbs --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Vane:
    """How barbs are made from types."""

    shown: float = 1.0  # share of the barbs made; the ones made are wider
    points: int = 0  # on each barb; 0: as the type has
    fill: float = 1.0  # 1: neighbours touch
    tilt: float = 0.25  # each barb turned a little, as roof tiles are
    splits: float = 0.0  # splits in each side of a vane, on average
    split_size: float = 0.35  # how far a split opens
    split_depth: float = 0.6  # how far it goes in from the edge
    ruffle: float = 0.0  # barbs out of line along the vane
    ruffle_up: float = 0.0  # and off it
    fluff: float = 1.0  # how much down stands off
    gaps: float = 0.5  # how far the side fibres (barbules) have let go of each other
    seed: int = 0


@dataclass
class Made:
    """Barbs of ``S`` feathers: lines ``uv`` (S, 2, B, M, 2) in sheet places, ``off`` how far off the sheet, ``half`` half widths
    (shares of the length), and colours."""

    uv: np.ndarray
    off: np.ndarray
    half: np.ndarray
    cd: np.ndarray
    loose: np.ndarray
    open: np.ndarray  # (S, 2, B, M) 0 barbules hooked into a closed vane .. 1 all apart, as in down
    tone: np.ndarray  # (S, 2, B, M) brightness, from barb to barb and along each


def _hash(seed: int, *parts) -> np.ndarray:
    """0..1 for each row of numbers, the same for the same feather whatever else is there."""
    with np.errstate(over="ignore"):
        h = np.uint64(int(seed) & 0xFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)
        for p in parts:
            h = h ^ (np.asarray(p).astype(np.int64).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2)))
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = h ^ (h >> np.uint64(31))
    return np.asarray(h >> np.uint64(11), np.float64) / float(1 << 53)


def _wave(seed: int, ids: np.ndarray, side: np.ndarray, v: np.ndarray, freq: float) -> np.ndarray:
    """(S, 2, B) smooth noise along a vane, -1..1."""
    x = v * freq
    i = np.floor(x).astype(np.int64)
    f = smooth01(x - i)
    I = ids[:, None, None]
    s = side[None, :, None]
    return 2.0 * (_hash(seed, I, s, i[None, None]) * (1 - f) + _hash(seed, I, s, i[None, None] + 1) * f) - 1.0


def make_barbs(types: list[FeatherType], weight: np.ndarray, flip: np.ndarray, ids: np.ndarray, how: Vane) -> Made:
    """Barbs for ``S`` feathers from their share of each type (S, T)."""
    many = max(t.count for t in types)
    B = max(4, round(many * float(np.clip(how.shown, 0.0, 1.0))))
    M = int(how.points) or max(t.barbs.shape[2] for t in types)
    ts = [t.resampled(B, M) for t in types]
    one = weight.max(1) > 0.999
    pick = weight.argmax(1)
    barbs, cd = np.stack([t.barbs for t in ts]), np.stack([t.cd for t in ts])
    loose = np.stack([t.loose for t in ts])
    uv, col, soft = barbs[pick], cd[pick], loose[pick]
    if not one.all():
        w = weight[~one] / np.maximum(weight[~one].sum(1, keepdims=True), EPS)
        uv[~one] = np.einsum("st,tabcd->sabcd", w, barbs)
        col[~one] = np.einsum("st,tabcd->sabcd", w, cd)
        soft[~one] = np.einsum("st,tab->sab", w, loose)
    if flip.any():
        uv[flip] = uv[flip][:, ::-1] * [1.0, -1.0]
        col[flip], soft[flip] = col[flip][:, ::-1], soft[flip][:, ::-1]
    # half the way to the neighbours, square to the barb: so that a whole vane has no gaps
    e = np.gradient(uv, axis=3)
    e = unit(e)
    d = np.gradient(uv, axis=2)
    half = 0.5 * np.abs(d[..., 0] * e[..., 1] - d[..., 1] * e[..., 0])
    base = 0.5 * np.abs(np.diff(uv[:, :, :, 0, 0], axis=2)).mean(-1)[:, :, None, None]
    half = np.minimum(np.maximum(half, 0.12 * base), 2.5 * base) * 1.08 * how.fill  # (a hair over: real barbs lap too)
    v = np.linspace(0.0, 1.0, B)
    t = np.linspace(0.0, 1.0, M)
    side = np.arange(2)
    off = np.zeros(uv.shape[:4])
    if how.gaps > 0:
        half = _worn(uv, half, ids, t, how)
    if how.splits > 0 and how.split_size > 0:
        _split(uv, ids, v, t, how)
    if how.ruffle > 0:
        uv[..., 0] += how.ruffle * 0.03 * _wave(how.seed + 1, ids, side, v, 9.0)[..., None] * t**1.5 * np.abs(uv[..., -1:, 1]) / 0.1
    if how.ruffle_up > 0:
        off += how.ruffle_up * 0.02 * _wave(how.seed + 2, ids, side, v, 13.0)[..., None] * t**1.5
    if soft.max(initial=0.0) > 0:
        b = np.arange(B)[None, None]
        I, s = ids[:, None, None], side[None, :, None]
        a, c = _hash(how.seed + 3, I, s, b), _hash(how.seed + 4, I, s, b)
        k = (soft * how.fluff)[..., None]
        turn = 2 * np.pi * (a[..., None] + (1.0 + c[..., None]) * t)
        reach = np.abs(uv[..., -1:, 1])
        uv[..., 0] += k * reach * 0.28 * t * np.sin(turn)
        uv[..., 1] *= 1.0 - k * 0.25 * a[..., None] * t
        off += k * reach * (0.45 * (c[..., None] - 0.35) * t**1.3 + 0.12 * t * np.cos(turn))
        half = half * (1.0 - 0.5 * soft[..., None] * (0.3 + 0.7 * t))
    return Made(uv, off, half, col, soft, _openness(ids, soft, t, how), _tones(ids, B, M, how.seed))


def _openness(ids: np.ndarray, soft: np.ndarray, t: np.ndarray, how: Vane) -> np.ndarray:
    """How far apart the barbules are: hooked together near the shaft, letting go at the rim and here and there along the vane."""
    B = soft.shape[2]
    I, s, b = ids[:, None, None], np.arange(2)[None, :, None], np.arange(B)[None, None]
    worn = smooth01((_wave(how.seed + 21, ids, np.arange(2), np.linspace(0.0, 1.0, B), 17.0) - 0.25) / 0.6)
    own = _hash(how.seed + 22, I, s, b) ** 3
    rim = smooth01((t - (0.92 - 0.3 * _hash(how.seed + 23, I, s, b)[..., None])) / 0.25)
    firm = how.gaps * (0.2 + 0.35 * worn[..., None] * t + 0.4 * own[..., None] * t + 0.8 * rim)
    return np.clip(np.maximum(firm, soft[..., None] * (0.75 + 0.25 * min(how.gaps, 1.0))), 0.0, 1.0)


def _tones(ids: np.ndarray, B: int, M: int, seed: int) -> np.ndarray:
    """Brightness round 1: each barb has its own, neighbours are alike in streaks, and it drifts along the barb."""
    I, s, b = ids[:, None, None], np.arange(2)[None, :, None], np.arange(B)[None, None]
    streak = _wave(seed + 24, ids, np.arange(2), np.linspace(0.0, 1.0, B), 23.0)
    ends = [_hash(seed + k, I, s, b) - 0.5 for k in (25, 26)]
    t = np.linspace(0.0, 1.0, M)
    return 1.0 + 0.07 * streak[..., None] + 0.22 * (ends[0][..., None] * (1.0 - t) + ends[1][..., None] * t)




def _worn(uv: np.ndarray, half: np.ndarray, ids: np.ndarray, t: np.ndarray, how: Vane) -> np.ndarray:
    """No barb is as long as the next, few lie quite beside it, and all end in a point: hairline gaps in the vane and a fine, uneven rim."""
    S, _, B = uv.shape[:3]
    I, s, b = ids[:, None, None], np.arange(2)[None, :, None], np.arange(B)[None, None]
    k = min(how.gaps, 1.0)
    space = np.abs(np.gradient(uv[..., 0, 0], axis=2))[..., None]
    root = uv[..., :1, :].copy()
    uv[:] = root + (uv - root) * (1.0 - k * 0.12 * _hash(how.seed + 31, I, s, b) ** 2)[..., None, None]
    # little groups cling together, and leave the next group with a gap
    pair = np.floor((b + 1.5 * _hash(how.seed + 32, I, s, b // 5)) / (2.0 + 3.0 * _hash(how.seed + 33, I, s, b // 13)))
    lean = (_hash(how.seed + 34, I, s, pair) - 0.5) * 1.6 + (_hash(how.seed + 35, I, s, b) - 0.5) * 0.7
    uv[..., 0] += k * space * lean[..., None] * t**1.6
    return half * (1.0 - k * smooth01((t - 0.72) / 0.28) * 1.4 * 0.6)


def _split(uv: np.ndarray, ids: np.ndarray, v: np.ndarray, t: np.ndarray, how: Vane) -> None:
    """Barbs draw together into clumps between random splits, from the edge inwards."""
    S, _, B = uv.shape[:3]
    cells = max(1, int(np.ceil(how.splits)))
    at = np.full((S, 2, cells), 2.0)  # split places along the vane; 2: none
    for c in range(cells):
        there = _hash(how.seed + 7, ids[:, None], np.arange(2)[None], c) < how.splits / cells
        where = (c + 0.1 + 0.8 * _hash(how.seed + 8, ids[:, None], np.arange(2)[None], c)) / cells
        at[..., c] = np.where(there, where, 2.0)
    at = np.sort(at, 2)
    group = (v[None, None, :, None] > at[:, :, None, :]).sum(-1)  # (S, 2, B)
    low = np.take_along_axis(np.concatenate([np.zeros((S, 2, 1)), at], 2), group, 2)
    high = np.take_along_axis(np.concatenate([at, np.full((S, 2, 1), 2.0)], 2), group, 2)
    wide = 0.05 + 0.08 * _hash(how.seed + 9, ids[:, None, None], np.arange(2)[None, :, None], group)
    a = how.split_size * 0.55 * wide * np.minimum((np.minimum(high, 1.0) - low) / (3.0 * wide), 1.0)  # (never past a neighbour)
    up = np.where(low > 0.0, np.exp(-np.maximum(v - low, 0.0) / wide), 0.0)
    down = np.where(high <= 1.0, np.exp(-np.maximum(high - v, 0.0) / wide), 0.0)
    deep = max(how.split_depth, 0.02)
    k = np.clip((t - (1.0 - deep)) / deep, 0.0, 1.0) ** 1.3
    uv[..., 0] += (a * (up - down))[..., None] * k


def ribbons(P: np.ndarray, N: np.ndarray, m: Made, cup: np.ndarray, tilt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each barb as a flat strip: points (S, 2, B, M, 2, 3), quads (one feather's, as point numbers), and a uv for pictures."""
    S, _, B, M = m.uv.shape[:4]
    e = unit(np.gradient(m.uv, axis=3))
    side = np.stack([e[..., 1], -e[..., 0]], -1)
    side = np.where(side[..., :1] < 0, -side, side)  # both sides of the vane: towards the tip
    half = m.half.copy()
    half[..., 0] /= np.maximum(np.abs(e[..., 0, 1]), 0.25)  # a barb is cut off along the shaft, so there is no gap beside it
    side[..., 0, :] = [1.0, 0.0]
    uv = np.stack([m.uv - half[..., None] * side, m.uv + half[..., None] * side], 4)  # (S, 2, B, M, 2, 2)
    uv[:, 0, ..., 1] = np.minimum(uv[:, 0, ..., 1], 0.0)  # no strip reaches over the shaft
    uv[:, 1, ..., 1] = np.maximum(uv[:, 1, ..., 1], 0.0)
    off = np.stack([m.off - tilt * m.half, m.off + tilt * m.half], 4)
    W = on_shaft(P, N, uv.reshape(S, -1, 2), cup, off.reshape(S, -1)).reshape(*uv.shape[:-1], 3)
    a = (np.arange(2 * B)[:, None] * M + np.arange(M - 1)[None]).ravel() * 2
    quads = np.stack([a, a + 2, a + 3, a + 1], 1)
    flip = np.repeat(np.arange(2 * B) < B, M - 1)  # the left side runs the other way: turn it so all faces look up
    quads[~flip] = quads[~flip][:, ::-1]
    return W, quads, uv


def shaft_tubes(P: np.ndarray, N: np.ndarray, radius: np.ndarray, sides: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Shafts as tubes, a little flat: points (S, n, sides, 3) and one feather's quads."""
    n = P.shape[1]
    T = tangents(P)
    N = squared(N, T)
    X = np.cross(T, N)
    a = 2 * np.pi * np.arange(sides) / sides
    W = P[:, :, None] + radius[:, :, None, None] * (np.cos(a)[None, None, :, None] * X[:, :, None] + 0.8 * np.sin(a)[None, None, :, None] * N[:, :, None])
    i, k = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij")
    j = (k + 1) % sides
    quads = np.stack([i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j, i * sides + j], -1).reshape(-1, 4)
    return W, quads
