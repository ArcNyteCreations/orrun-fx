# SPDX-License-Identifier: GPL-3.0-or-later
"""Editing sewing patterns: the operations behind the 2D pattern window and the pattern commands.

Each function takes a ``Garment`` (and the scene's attachments and snaps that point into it), changes
them in place and returns a list of warnings (plain sentences) for anything the edit could not carry
over exactly. Callers work on a copy and swap it in, so a refused edit changes nothing.

Edge numbers matter: seams, darts, curves, notches, attachments ("panel:edge", "panel:edge:k",
"panel:@s"), tacks and snaps all name outline edges by number. Inserting or deleting a corner renumbers
the edges after it, and every reference follows. A reference to a point "panel:edge:k" keeps its k (the
k-th meshed point along the edge from its start; negative k counts back from its end): after a split the
point stays on the part of the edge it counted from, so it may move along the cloth, and a warning says so.

Coordinates are pattern (u, v) metres. ``Panel.layout`` only moves a panel in the 2D window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import pattern as PT


# A segment of an old edge mapped onto a new one: old shares [lo, hi] go to new shares [new_lo, new_hi].
@dataclass(frozen=True)
class _Seg:
    edge: int
    lo: float
    hi: float
    new_lo: float
    new_hi: float

    def map(self, s: float) -> float:
        if self.hi - self.lo <= 0:
            return self.new_lo
        return self.new_lo + (s - self.lo) / (self.hi - self.lo) * (self.new_hi - self.new_lo)


class EditError(ValueError):
    """An edit that cannot be made; the message says why."""


# -- lookups ---------------------------------------------------------------------------
def panel_index(garment, name: str) -> int:
    for i, p in enumerate(garment.panels):
        if p.name == name:
            return i
    raise EditError(f"garment {garment.name!r} has no panel {name!r}; it has {[p.name for p in garment.panels]}")


def _curve_rows(panel) -> dict[int, tuple[float, float, float, float]]:
    return {int(r[0]): tuple(float(x) for x in r[1:5]) for r in (panel.curves or ())}


def _set_curves(panel, rows: dict[int, tuple]) -> None:
    panel.curves = [(e, *rows[e]) for e in sorted(rows)] or None


def _check_edge(panel, edge: int) -> None:
    if not isinstance(edge, int) or not 0 <= edge < len(panel.outline):
        raise EditError(f"panel {panel.name!r} has edges 0 to {len(panel.outline) - 1}, not {edge!r}")


def _check_point(panel, point: int) -> None:
    if not isinstance(point, int) or not 0 <= point < len(panel.outline):
        raise EditError(f"panel {panel.name!r} has points 0 to {len(panel.outline) - 1}, not {point!r}")


def _uv(value, what: str = "point") -> tuple[float, float]:
    try:
        u, v = (float(x) for x in value)
    except (TypeError, ValueError):
        raise EditError(f"{what} must be two numbers (u, v) in metres, got {value!r:.60}") from None
    if not (math.isfinite(u) and math.isfinite(v)):
        raise EditError(f"{what} must be finite")
    return u, v


def layouts(garment, gap: float = 0.1) -> dict[str, tuple[float, float]]:
    """Where each panel's (0, 0) sits in the 2D window: its own ``layout``, or else its place in a row of all
    the panels left to right, ``gap`` apart, bottoms level. A panel's row place never depends on which others
    were moved by hand, so moving one leaves the rest where they are."""
    out, cursor = {}, 0.0
    for p in garment.panels:
        poly = PT.outline_polygon(p.outline, p.curves)
        lo, hi = poly.min(0), poly.max(0)
        auto = (cursor - float(lo[0]), -float(lo[1]))
        cursor += float(hi[0] - lo[0]) + gap
        out[p.name] = tuple(float(x) for x in p.layout) if p.layout is not None else auto
    return out


def edge_lengths(panel) -> list[float]:
    return PT.edge_lengths(panel.outline, panel.curves)


# -- renumbering -----------------------------------------------------------------------
def _remap(garment, panel_name: str, seg_map: dict[int, list[_Seg]], attachments, snaps) -> list[str]:
    """Move every reference to the panel's edges onto the new edges. ``seg_map``: old edge -> segments."""
    warns: list[str] = []
    p = garment.panels[panel_index(garment, panel_name)]

    def first(e):
        return seg_map[e][0].edge

    def last(e):
        return seg_map[e][-1].edge

    def longest(e):
        return max(seg_map[e], key=lambda s: s.hi - s.lo).edge

    def at(e, s):
        for seg in seg_map[e]:
            if seg.lo - 1e-12 <= s <= seg.hi + 1e-12:
                return seg.edge, seg.map(s)
        return seg_map[e][-1].edge, seg_map[e][-1].map(s)

    # seams: an edge that was split keeps its seam on its longer part
    for s in garment.seams:
        for side in ("a", "b"):
            if getattr(s, side) == panel_name:
                old = getattr(s, f"{side}_edge")
                setattr(s, f"{side}_edge", longest(old))
                if len(seg_map[old]) > 1:
                    warns.append(f"the seam on {panel_name}:{old} now sews only the longer part of the split edge")
    for c in getattr(garment, "closures", None) or ():  # a zipper follows its seam, also while its teeth are held by snaps
        for d in (c, (c.get("held") or {}).get("seam") or {}):
            for side in ("a", "b"):
                if d.get(side) == panel_name and f"{side}_edge" in d:
                    d[f"{side}_edge"] = longest(int(d[f"{side}_edge"]))
    if getattr(garment, "bindings", None):  # a tape runs on along every part of its edge
        out, seen = [], set()
        for b in garment.bindings:
            for e in [seg.edge for seg in seg_map[int(b["edge"])]] if b["panel"] == panel_name else [b["edge"]]:
                if (b["panel"], e) not in seen:
                    seen.add((b["panel"], e))
                    out.append({**b, "edge": e})
        garment.bindings = out
    # notches (edge, share)
    if getattr(p, "notches", None):
        p.notches = [at(int(e), float(s)) for e, s in p.notches]
    # darts (edge, at, width, depth): both legs must land on one new edge
    if p.darts:
        out = []
        for e, s, w, d in p.darts:
            ne, ns = at(int(e), float(s))
            out.append((ne, ns, w, d))
        p.darts = out
    # point references "panel:edge:k" and edge references "panel:edge"
    def where(w: str) -> list[str]:
        parts = w.split(":")
        if parts[0] != panel_name or len(parts) < 2 or parts[1].startswith("@"):
            return [w]
        e = int(parts[1])
        if e not in seg_map:
            return [w]
        if len(parts) == 2:
            return [f"{panel_name}:{seg.edge}" for seg in seg_map[e]]
        k = int(parts[2])
        new = first(e) if k >= 0 else last(e)
        if len(seg_map[e]) > 1:
            warns.append(f"point {w} now counts along edge {new} only")
        return [f"{panel_name}:{new}:{k}"]

    new_att = []
    for a in attachments:
        if a.object == garment.name:
            for w in where(a.where):
                new_att.append(type(a)(**{**vars(a), "where": w}))
        else:
            new_att.append(a)
    attachments[:] = new_att
    for t in garment.tacks:
        t.a, t.b = where(t.a)[0], where(t.b)[0]
    for sn in snaps:
        if sn.a == garment.name:
            sn.a_where = where(sn.a_where)[0]
        if sn.b == garment.name and sn.b_where:
            sn.b_where = where(sn.b_where)[0]
    return warns


def _uniq(warns: list[str]) -> list[str]:
    return list(dict.fromkeys(warns))


# -- corners ---------------------------------------------------------------------------
def move_points(garment, panel: str, points: list[int], offset) -> list[str]:
    """Move outline corners by (du, dv); the Bézier handles next to a moved corner move with it."""
    p = garment.panels[panel_index(garment, panel)]
    du, dv = _uv(offset, "offset")
    if not points:
        raise EditError("name at least one point to move")
    pts = sorted(set(points))
    for i in pts:
        _check_point(p, i)
    outline = [tuple(q) for q in p.outline]
    n = len(outline)
    for i in pts:
        outline[i] = (outline[i][0] + du, outline[i][1] + dv)
    rows = _curve_rows(p)
    for e, (c1u, c1v, c2u, c2v) in list(rows.items()):
        if e in pts:
            c1u, c1v = c1u + du, c1v + dv
        if (e + 1) % n in pts:
            c2u, c2v = c2u + du, c2v + dv
        rows[e] = (c1u, c1v, c2u, c2v)
    p.outline = outline
    _set_curves(p, rows)
    return []


def set_edge_length(garment, panel: str, edge: int, length: float, anchor: str = "start") -> list[str]:
    """Make an edge ``length`` metres long by scaling it about its start corner, its end corner or its
    middle (``anchor``): the other corner (or both) slides along the edge's line and a curved edge keeps its
    shape. The edges next to it stretch to follow."""
    p = garment.panels[panel_index(garment, panel)]
    n = len(p.outline)
    if not isinstance(edge, int) or isinstance(edge, bool) or not 0 <= edge < n:
        raise EditError(f"{panel} has edges 0 to {n - 1}")
    if anchor not in ("start", "end", "middle"):
        raise EditError('anchor is "start", "end" or "middle"')
    if not (isinstance(length, int | float) and math.isfinite(length) and length > 1e-4):
        raise EditError("length must be a positive number of metres")
    old = edge_lengths(p)[edge]
    f = float(length) / max(old, 1e-12)
    a, b = np.asarray(p.outline[edge], float), np.asarray(p.outline[(edge + 1) % n], float)
    c = {"start": a, "end": b, "middle": (a + b) / 2}[anchor]
    rows = _curve_rows(p)
    handles = rows.get(edge)
    for i, q in ((edge, a), ((edge + 1) % n, b)):
        d = c + f * (q - c) - q
        if np.linalg.norm(d) > 1e-12:
            move_points(garment, panel, [i], (float(d[0]), float(d[1])))
    if handles is not None:
        h = np.asarray(handles, float).reshape(2, 2)
        h = c + f * (h - c)
        rows = _curve_rows(p)
        rows[edge] = (float(h[0, 0]), float(h[0, 1]), float(h[1, 0]), float(h[1, 1]))
        _set_curves(p, rows)
    return []


def set_point(garment, panel: str, point: int, uv) -> list[str]:
    """Put one corner at (u, v) exactly (numeric entry)."""
    p = garment.panels[panel_index(garment, panel)]
    _check_point(p, point)
    u, v = _uv(uv)
    return move_points(garment, panel, [point], (u - p.outline[point][0], v - p.outline[point][1]))


def _split_bezier(a, c1, c2, b, s: float):
    a, c1, c2, b = (np.asarray(x, float) for x in (a, c1, c2, b))
    q0, q1, q2 = a + (c1 - a) * s, c1 + (c2 - c1) * s, c2 + (b - c2) * s
    r0, r1 = q0 + (q1 - q0) * s, q1 + (q2 - q1) * s
    m = r0 + (r1 - r0) * s
    return (a, q0, r0, m), (m, r1, q2, b)


def _bezier_param(a, c1, c2, b, share: float) -> float:
    """The curve parameter at a share of the curve's arc length."""
    t = np.linspace(0.0, 1.0, 513)
    pts = PT._bezier(np.asarray(a, float), np.asarray(c1, float), np.asarray(c2, float), np.asarray(b, float), t)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return float(np.interp(share * arc[-1], arc, t))


def insert_point(garment, panel: str, edge: int, at: float = 0.5, attachments=(), snaps=()) -> list[str]:
    """Split an edge with a new corner at share ``at`` of its length. The new corner is point edge + 1."""
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    at = float(at)
    if not 0.0 < at < 1.0:
        raise EditError("at is a share of the edge, between 0 and 1 (not at either end)")
    n = len(p.outline)
    a, b = np.asarray(p.outline[edge], float), np.asarray(p.outline[(edge + 1) % n], float)
    rows = _curve_rows(p)
    new_rows = {}
    for e, c in rows.items():
        if e == edge:
            s = _bezier_param(a, c[0:2], c[2:4], b, at)
            first, second = _split_bezier(a, c[0:2], c[2:4], b, s)
            mid = first[3]
            new_rows[e] = (*first[1], *first[2])
            new_rows[e + 1] = (*second[1], *second[2])
        else:
            new_rows[e + 1 if e > edge else e] = c
    if edge in rows:
        point = tuple(float(x) for x in mid)
    else:
        point = tuple(float(x) for x in a + (b - a) * at)
    p.outline = [*map(tuple, p.outline[: edge + 1]), point, *map(tuple, p.outline[edge + 1 :])]
    _set_curves(p, new_rows)
    seg_map = {e: [_Seg(e if e < edge else e + 1, 0.0, 1.0, 0.0, 1.0)] for e in range(n)}
    seg_map[edge] = [_Seg(edge, 0.0, at, 0.0, 1.0), _Seg(edge + 1, at, 1.0, 0.0, 1.0)]
    # a dart keeps its place: its share is recomputed on the part of the edge it now lies on
    return _uniq(_remap(garment, panel, seg_map, attachments, snaps))


def delete_point(garment, panel: str, point: int, attachments=(), snaps=()) -> list[str]:
    """Remove a corner: its two edges become one straight edge (a curve on either is dropped)."""
    p = garment.panels[panel_index(garment, panel)]
    _check_point(p, point)
    n = len(p.outline)
    if n <= 3:
        raise EditError(f"panel {panel!r} has only three corners; a panel needs at least three")
    before, after = (point - 1) % n, point  # the edges ending and starting at the corner
    sewn = [s for s in garment.seams if (s.a == panel and s.a_edge in (before, after))
            or (s.b == panel and s.b_edge in (before, after))]  # fmt: skip
    if len({(s.a_edge if s.a == panel else s.b_edge) for s in sewn}) > 1:
        raise EditError(f"both edges at point {point} of {panel!r} are sewn; remove one seam first")
    warns = []
    rows = _curve_rows(p)
    if before in rows or after in rows:
        warns.append(f"the curve on an edge at point {point} was dropped: the joined edge is straight")
    L1, L2 = float(np.linalg.norm(np.subtract(p.outline[point], p.outline[before]))), \
        float(np.linalg.norm(np.subtract(p.outline[(point + 1) % n], p.outline[point])))  # fmt: skip

    def new_index(old_point: int) -> int:
        return old_point if old_point < point else old_point - 1

    merged = new_index(before) if before != point else None
    seg_map = {}
    for e in range(n):
        if e in (before, after):
            continue
        seg_map[e] = [_Seg(new_index(e), 0.0, 1.0, 0.0, 1.0)]
    share = L1 / max(L1 + L2, 1e-12)
    seg_map[before] = [_Seg(merged, 0.0, 1.0, 0.0, share)]
    seg_map[after] = [_Seg(merged, 0.0, 1.0, share, 1.0)]
    # darts on the joined edges: keep them where they are in metres along the new straight edge
    if p.darts:
        kept = []
        for e, s, w, d in p.darts:
            e = int(e)
            if e in (before, after):
                pos = (float(s) * L1) if e == before else (L1 + float(s) * L2)
                kept.append((e, pos / max(L1 + L2, 1e-12), w, d))
            else:
                kept.append((e, s, w, d))
        p.darts = kept
    new_rows = {new_index(e): c for e, c in rows.items() if e not in (before, after)}
    p.outline = [tuple(q) for i, q in enumerate(p.outline) if i != point]
    _set_curves(p, new_rows)
    # darts were already moved to "merged" shares above, so map their edge without touching the share
    darts = p.darts
    p.darts = None
    warns += _remap(garment, panel, seg_map, attachments, snaps)
    if darts:
        p.darts = [(seg_map[int(e)][0].edge, s, w, d) for e, s, w, d in darts]
    return _uniq(warns)


# -- edges -----------------------------------------------------------------------------
def set_curve(garment, panel: str, edge: int, c1=None, c2=None) -> list[str]:
    """Make an edge a cubic Bézier with control points c1 and c2, or straight again (both None)."""
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    rows = _curve_rows(p)
    if c1 is None and c2 is None:
        rows.pop(edge, None)
    else:
        if c1 is None or c2 is None:
            raise EditError("a curve needs both control points, c1 and c2 (or neither, to straighten the edge)")
        if any(int(d[0]) == edge for d in p.darts or ()):
            raise EditError(f"edge {edge} of {panel!r} has a dart; darts go on straight edges")
        rows[edge] = (*_uv(c1, "c1"), *_uv(c2, "c2"))
    _set_curves(p, rows)
    return []


def bend_edge(garment, panel: str, edge: int, amount: float) -> list[str]:
    """Bow an edge outward (positive) or inward (negative) by ``amount`` metres at its middle: a quick curve."""
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    n = len(p.outline)
    a, b = np.asarray(p.outline[edge], float), np.asarray(p.outline[(edge + 1) % n], float)
    t = b - a
    L = float(np.linalg.norm(t))
    if L <= 0:
        raise EditError("the edge has no length")
    sign = 1.0 if PT.polygon_area(p.outline) > 0 else -1.0
    out = -sign * np.array([-t[1], t[0]]) / L  # away from the panel's inside
    k = float(amount) * 4.0 / 3.0  # a cubic's middle sits 3/4 of the way to its handles' offset
    return set_curve(garment, panel, edge, tuple(a + t / 3 + out * k), tuple(a + 2 * t / 3 + out * k))


# -- inside the panel ------------------------------------------------------------------
def add_dart(garment, panel: str, edge: int, at: float, width: float, depth: float) -> list[str]:
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    if edge in _curve_rows(p):
        raise EditError(f"edge {edge} of {panel!r} is curved; darts go on straight edges")
    p.darts = [*(p.darts or ()), (edge, float(at), float(width), float(depth))]
    return []


def add_hole(garment, panel: str, at, size: float) -> list[str]:
    p = garment.panels[panel_index(garment, panel)]
    u, v = _uv(at, "at")
    p.holes = [*(p.holes or ()), (u, v, float(size))]
    return []


def add_fold(garment, panel: str, start, end, angle: float = 180.0, end_angle: float | None = None) -> list[str]:
    """An internal line the mesh follows, resting folded by ``angle`` degrees (0: a plain internal line);
    with ``end_angle`` the angle runs evenly from ``angle`` at the start to it at the end."""
    p = garment.panels[panel_index(garment, panel)]
    for a in (angle, end_angle):
        if a is not None and not -180.0 <= float(a) <= 180.0:
            raise EditError("a fold angle is from -180 to 180 degrees")
    row = (*_uv(start, "start"), *_uv(end, "end"), float(angle))
    if end_angle is not None and float(end_angle) != float(angle):
        row = (*row, float(end_angle))
    p.folds = [*(p.folds or ()), row]
    return []


def ref_panel(where: str) -> str:
    """The panel a garment point names: "panel:edge:k", "panel:edge" or "panel@u,v"."""
    return where.partition("@")[0] if "@" in where and ":" not in where else where.partition(":")[0]


def add_notch(garment, panel: str, edge: int, at: float) -> list[str]:
    """A notch: a mark on an edge to line seams up by (it does not change the cloth)."""
    p = garment.panels[panel_index(garment, panel)]
    _check_edge(p, edge)
    if not 0.0 <= float(at) <= 1.0:
        raise EditError("at is a share of the edge, 0 to 1")
    p.notches = [*(p.notches or ()), (edge, float(at))]
    return []


ITEMS = ("darts", "holes", "folds", "notches", "inner_darts")


def remove_item(garment, panel: str, what: str, index: int) -> list[str]:
    if what not in ITEMS:
        raise EditError(f"what is one of {list(ITEMS)}")
    p = garment.panels[panel_index(garment, panel)]
    rows = list(getattr(p, what, None) or ())
    if not isinstance(index, int) or not 0 <= index < len(rows):
        raise EditError(f"panel {panel!r} has {len(rows)} {what}; there is no number {index!r}")
    del rows[index]
    setattr(p, what, rows or None)
    return []


# -- panels ----------------------------------------------------------------------------
def shape_outline(shape: str, size, sides: int = 6) -> tuple[list[tuple[float, float]], list | None]:
    """A new panel's outline (centred on 0, 0) and its curves: rectangle, ellipse (four Bézier edges), polygon."""
    w, h = _uv(size, "size")
    if w <= 0 or h <= 0:
        raise EditError("size must be positive")
    if shape == "rectangle":
        return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], None
    if shape == "ellipse":
        k = 0.5522847498  # four cubics make a near-perfect circle with handles this far along each tangent
        rx, ry = w / 2, h / 2
        pts = [(rx, 0.0), (0.0, ry), (-rx, 0.0), (0.0, -ry)]
        curves = [(0, rx, k * ry, k * rx, ry), (1, -k * rx, ry, -rx, k * ry),
                  (2, -rx, -k * ry, -k * rx, -ry), (3, k * rx, -ry, rx, -k * ry)]  # fmt: skip
        return pts, curves
    if shape == "polygon":
        if not isinstance(sides, int) or not 3 <= sides <= 64:
            raise EditError("a polygon has 3 to 64 sides")
        return [(w / 2 * math.cos(2 * math.pi * i / sides - math.pi / 2),
                 h / 2 * math.sin(2 * math.pi * i / sides - math.pi / 2)) for i in range(sides)], None  # fmt: skip
    raise EditError("shape is rectangle, ellipse or polygon (or give the outline)")


def rename_panel(garment, panel: str, new: str, attachments=(), snaps=()) -> list[str]:
    p = garment.panels[panel_index(garment, panel)]
    if not new or ":" in new or new in [q.name for q in garment.panels]:
        raise EditError(f"{new!r} cannot name a panel: it is empty, has a ':' or is taken")
    p.name = new
    for s in garment.seams:
        s.a = new if s.a == panel else s.a
        s.b = new if s.b == panel else s.b

    def fix(w: str) -> str:
        if "@" in w and ":" not in w:
            head, sep, rest = w.partition("@")
        else:
            head, sep, rest = w.partition(":")
        return f"{new}{sep}{rest}" if head == panel and sep else w

    for a in attachments:
        if a.object == garment.name:
            a.where = fix(a.where)
    for t in garment.tacks:
        t.a, t.b = fix(t.a), fix(t.b)
    for sn in snaps:
        if sn.a == garment.name:
            sn.a_where = fix(sn.a_where)
        if sn.b == garment.name:
            sn.b_where = fix(sn.b_where)
    for q in garment.panels:
        if getattr(q, "mirror", "") == panel:
            q.mirror = new
    for f in getattr(garment, "fasteners", None) or ():
        if f.panel == panel:
            f.panel = new
        if f.to is not None and f.to[0] == panel:
            f.to = (new, f.to[1], f.to[2])
    for f in getattr(garment, "frays", None) or ():
        if f.panel == panel:
            f.panel = new
    for b in getattr(garment, "bindings", None) or ():
        if b["panel"] == panel:
            b["panel"] = new
    for c in getattr(garment, "closures", None) or ():
        held = c.get("held") or {}
        for d in (c, held.get("seam") or {}):
            for side in ("a", "b"):
                if d.get(side) == panel:
                    d[side] = new
        for to in (held.get("fasteners") or {}).values():
            if to[0] == panel:
                to[0] = new
    return []


def remove_panel(garment, panel: str, attachments, snaps) -> list[str]:
    i = panel_index(garment, panel)
    if len(garment.panels) == 1:
        raise EditError("a garment needs at least one panel; delete the garment instead")
    warns = []
    n_seams = len(garment.seams)
    garment.seams = [s for s in garment.seams if panel not in (s.a, s.b)]
    if len(garment.seams) != n_seams:
        warns.append(f"removed {n_seams - len(garment.seams)} seam(s) of {panel!r}")

    def on(w: str) -> bool:
        return ref_panel(w) == panel

    garment.tacks = [t for t in garment.tacks if not (on(t.a) or on(t.b))]
    attachments[:] = [a for a in attachments if not (a.object == garment.name and on(a.where))]
    snaps[:] = [sn for sn in snaps if not ((sn.a == garment.name and on(sn.a_where))
                                           or (sn.b == garment.name and on(sn.b_where)))]  # fmt: skip
    del garment.panels[i]
    for q in garment.panels:
        if getattr(q, "mirror", "") == panel:
            q.mirror = ""
    fs = getattr(garment, "fasteners", None) or []
    gone = [f.name for f in fs if f.panel == panel or (f.to is not None and f.to[0] == panel)]
    if gone:
        garment.fasteners = [f for f in fs if f.name not in gone]
        warns.append(f"removed fastener(s) {', '.join(gone)} of {panel!r}")
    if getattr(garment, "frays", None):
        garment.frays = [f for f in garment.frays if f.panel != panel]
    if getattr(garment, "bindings", None):
        garment.bindings = [b for b in garment.bindings if b["panel"] != panel]
    return warns


# -- seams -----------------------------------------------------------------------------
def add_seam(garment, a: str, a_edge: int, b: str, b_edge: int, reverse: bool = True, stiffness=None) -> list[str]:
    from ..scene.scene import Seam

    pa, pb = garment.panels[panel_index(garment, a)], garment.panels[panel_index(garment, b)]
    _check_edge(pa, a_edge)
    _check_edge(pb, b_edge)
    if (a, a_edge) == (b, b_edge):
        raise EditError("a seam cannot sew an edge to itself")
    for s in garment.seams:
        if {(s.a, s.a_edge), (s.b, s.b_edge)} == {(a, a_edge), (b, b_edge)}:
            raise EditError(f"{a}:{a_edge} and {b}:{b_edge} are already sewn together")
    kw = {} if stiffness is None else {"stiffness": float(stiffness)}
    garment.seams.append(Seam(a, int(a_edge), b, int(b_edge), bool(reverse), **kw))
    la, lb = edge_lengths(pa)[a_edge], edge_lengths(pb)[b_edge]
    if min(la, lb) > 0 and max(la, lb) / min(la, lb) > 1.05:
        return [f"the edges differ in length ({la * 100:.1f} cm and {lb * 100:.1f} cm): the longer one gathers"]
    return []


def seam_report(garment) -> list[dict]:
    """Each seam with its two edge lengths and a check: matched, gathered, or twisted (crossed)."""
    out = []
    for i, s in enumerate(garment.seams):
        try:
            pa, pb = garment.panels[panel_index(garment, s.a)], garment.panels[panel_index(garment, s.b)]
            la, lb = edge_lengths(pa)[s.a_edge], edge_lengths(pb)[s.b_edge]
        except (EditError, IndexError):
            out.append({"index": i, "a": s.a, "a_edge": s.a_edge, "b": s.b, "b_edge": s.b_edge, "status": "broken"})
            continue
        ratio = max(la, lb) / max(min(la, lb), 1e-9)
        status = "matched" if ratio <= 1.05 else "gathered"
        # two panels facing each other (same winding) sew start to end: reverse. Same-panel or mirrored
        # (opposite winding) pairs sew start to start. The other choice twists the seam.
        same_winding = (PT.polygon_area(pa.outline) > 0) == (PT.polygon_area(pb.outline) > 0)
        if s.reverse != same_winding:
            status = "twisted?"
        out.append({"index": i, "a": s.a, "a_edge": s.a_edge, "b": s.b, "b_edge": s.b_edge, "reverse": s.reverse,
                    "a_length": round(la, 5), "b_length": round(lb, 5), "status": status,
                    **({"open": [list(r) for r in s.open]} if getattr(s, "open", None) else {})})  # fmt: skip
    return out


def along(poly, shares) -> np.ndarray:
    """Points at arc-length ``shares`` (0 = first point, 1 = last) along a 2D or 3D polyline."""
    poly = np.asarray(poly, float)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.clip(np.asarray(shares, float), 0.0, 1.0) * cum[-1]
    return np.stack([np.interp(t, cum, poly[:, k]) for k in range(poly.shape[1])], 1)


def seam_rungs(poly_a, poly_b, reverse: bool, count: int = 7) -> np.ndarray:
    """The thread lines of a seam, as a pattern maker draws them: ``count`` rungs (count, 2, dim) joining the
    points of edge a and edge b that sewing brings together, at equal shares along each. With ``reverse``
    a's start meets b's end. Rungs that cross each other mean the seam is twisted."""
    t = (np.arange(count) + 0.5) / count
    a = along(poly_a, t)
    b = along(poly_b, 1.0 - t if reverse else t)
    return np.stack([a, b], 1)


# -- whole-panel transforms ------------------------------------------------------------
def recentre_panel(garment, panel: str) -> float:
    """Slide a panel's pattern so the middle of its width sits at u = 0 (where a wrapped panel touches its
    cylinder), keeping its place in the 2D window. The cloth is unchanged. Returns the panel's middle v."""
    p = garment.panels[panel_index(garment, panel)]
    poly = PT.outline_polygon(p.outline, p.curves)
    lo, hi = poly.min(0), poly.max(0)
    du = -float(lo[0] + hi[0]) / 2
    if abs(du) > 1e-12:
        transform_panel(garment, panel, np.eye(2), offset=(du, 0.0))
        if p.layout is not None:
            p.layout = (float(p.layout[0]) - du, float(p.layout[1]))
    return float(lo[1] + hi[1]) / 2


def transform_panel(garment, panel: str, matrix, about=(0.0, 0.0), offset=(0.0, 0.0)) -> list[str]:
    """Apply a 2x2 matrix to everything drawn in the panel (outline, handles, holes, folds, inner darts)
    about a point, then move it by ``offset``. A mirror (negative determinant) reverses the outline's order
    to keep its winding."""
    p = garment.panels[panel_index(garment, panel)]
    M = np.asarray(matrix, float).reshape(2, 2)
    c = np.asarray(_uv(about, "about"))
    o = np.asarray(_uv(offset, "offset"))

    def tr(u, v):
        q = M @ (np.array([u, v]) - c) + c + o
        return float(q[0]), float(q[1])

    rows = _curve_rows(p)
    p.outline = [tr(*q) for q in p.outline]
    rows = {e: (*tr(c1u, c1v), *tr(c2u, c2v)) for e, (c1u, c1v, c2u, c2v) in rows.items()}
    if p.holes:
        p.holes = [(*tr(u, v), d) for u, v, d in p.holes]
    if p.folds:
        p.folds = [(*tr(f[0], f[1]), *tr(f[2], f[3]), *f[4:]) for f in p.folds]
    if getattr(p, "inner_darts", None):
        p.inner_darts = [(*tr(r[0], r[1]), *r[2:]) for r in p.inner_darts]
    _set_curves(p, rows)
    for f in getattr(garment, "fasteners", None) or ():  # fasteners sit at pattern points: they go along
        if f.panel == panel:
            f.u, f.v = tr(f.u, f.v)
        if f.to is not None and f.to[0] == panel:
            f.to = (panel, *tr(f.to[1], f.to[2]))
    for closure in getattr(garment, "closures", None) or ():  # and where buttons with an opening time go through
        through = (closure.get("held") or {}).get("fasteners") or {}
        for n, to in through.items():
            if to[0] == panel:
                through[n] = [panel, *tr(to[1], to[2])]

    def move(w: str) -> str:  # tacks at points inside the panel go along (edge points follow by themselves)
        if "@" in w and ":" not in w and w.partition("@")[0] == panel:
            u, v = (float(t) for t in w.partition("@")[2].split(","))
            return f"{panel}@{_fmt(*tr(u, v))}"
        return w

    for t in garment.tacks:
        t.a, t.b = move(t.a), move(t.b)
    return []


def _fmt(u: float, v: float) -> str:
    return f"{u:.5g},{v:.5g}"
