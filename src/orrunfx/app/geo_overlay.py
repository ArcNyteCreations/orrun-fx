# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewport draws for the displayed node and template nodes (the display and template flags).

Pure NumPy, shared by the GPU and the software viewport: polygon faces as triangles, edges as line
segments, loose points as small crosses, and objects (points with a ``scale`` attribute and no faces)
as wire boxes.

A point cloud of more than MAX_DRAW_POINTS points (a big Scatter, a result spilled to disk) is never read
whole here: ``build`` starts a streamed LOD of it in the background (core/stream.py) and ``refresh_stream``
picks, per camera, at most MAX_CROSSES points or LOD nodes (the nearest chunks finest), paging in only those,
in their points' colour (``Cd``) when they have one. The same goes for an object cloud of more than MAX_CROSSES
objects (at most MAX_BOXES boxes; a coarse node is a cube as big as its sphere) and for a mesh of more than
MAX_DRAW_POINTS points or MAX_DRAW_TRIS triangles (core/meshstream.py: at most MAX_STREAM_TRIS triangles, coarser
far away, with flat normals worked out off the UI thread). A built LOD is kept in the LOD cache, so the next session draws it at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import native
from ..core.effects import effect_prims, fibre_segments, surface_triangles
from ..core.geometry import Geometry

MAX_DRAW_POINTS = 2_000_000
MAX_CROSSES = 200_000
MAX_BOXES = 50_000
MOST_TONES = 64  # colours a thing's copies are told apart by in the working view
MAX_WIRED = 50_000  # polygons of copies that still get wires and outlines; a wood of leaves would be nothing but lines
PICK_HERE = 60_000  # copies chosen for a camera while the frame waits; more are chosen in the background
MAX_DRAW_TRIS = 2_000_000
MAX_STREAM_TRIS = 1_000_000  # a streamed mesh's triangles per camera


@dataclass
class OverlayMesh:
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint32))
    normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # per point, when known
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    fine: bool = False  # leaves and the like: drawn without wires and outlines
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # pairs of points
    open_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # those of curves among faces
    crosses: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # loose point positions
    cross_rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # their Cd (or none)
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # box edges, pairs
    # hair and fur (open polylines with a prim "kind"): segments as pairs, one colour per segment (from Cd)
    fibres: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    fibre_rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    # curves and the outlines of effects (core/effects.py): segments as pairs, a colour each
    lines: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    line_rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    # sheets of light with colours of their own (windows): (points, triangles, uint8 colours, how much it hides), back to front
    sheets: list = field(default_factory=list)
    geo: object = None  # the geometry it draws: Rendered and final renders read its particles, curves and effects
    whole: object = None  # the same with its copies still copies: the hand tools find scattered things in it
    copies: Any = None  # more copies than can be made real (core/copies_draw.CopyDraw): the view draws them as copies
    picked: Any = None  # which of them, and how fine, for the camera of picked_key
    picked_key: Any = None
    picking: Any = None  # (key, Future) of a choice made in the background
    label: str = ""
    # the node that made each triangle (a field mesh's ``shape`` face attribute), for click-to-select
    tri_shape: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    # a field mesh's physical materials (prim ``material``): triangles sorted by material, one (first, count,
    # display rgb) run per tagged material, drawn in its look's colour; untagged runs use the display colour
    material_runs: list = field(default_factory=list)
    material_names: list = field(default_factory=list)  # each run's physical material name ("" untagged)
    # ring or layer number per point (Interior's ``inside`` attribute), drawn as stripes on cut faces
    inside: np.ndarray | None = None
    # a huge point cloud: its streamed LOD build (core/stream.View); crosses then come from refresh_stream
    stream: object = None
    stream_source: object = None  # the cloud's points (read only for the fallback when the build fails)
    stream_key: object = None
    stream_pick: object = None  # the camera's selection being gathered off the UI thread (a Future)
    stream_error_px: float = 0.0  # the error bound the last selection needed (above 1 px: budget-limited)
    drawn: tuple | None = None  # what `shaded` made
    stream_kind: str = ""  # "points", "objects" (boxes) or "mesh" (triangles)
    box: Any = None  # (lo, hi) of a streamed geometry once known (what Frame All frames)
    stream_scale: object = None  # a streamed object cloud's scale (read only for the fallback)


def shading_normals(m: OverlayMesh) -> np.ndarray:
    """Per-point normals to shade the faces: a streamed LOD's own (flat), else worked out once per cooked
    result and kept on the mesh (they cost 0.57 s per repaint on a 2M-triangle mesh)."""
    if len(m.normals) != len(m.points):
        from . import character_view as CV

        m.normals = np.ascontiguousarray(CV.vertex_normals(m.points, m.tris), np.float32)
    return m.normals


SHARP = float(np.cos(np.radians(30.0)))  # faces that meet more sharply than this keep their edge, as in Blender's Auto Smooth
SHARP_TRIS = 30_000  # a denser mesh is smooth from point to point (the split takes up to 0.1 s there, once per cooked frame)


def shaded(m: OverlayMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points, normals, triangles) to draw the faces with: the mesh's own, with a point of its own for each side of a sharp edge,
    so that a box looks like a box. Worked out once per cooked result."""
    if m.drawn is None:
        nrm, T = shading_normals(m), np.asarray(m.tris).reshape(-1, 3)
        streamed = m.stream is not None or m.inside is not None or len(T) > SHARP_TRIS
        m.drawn = (m.points, nrm, m.tris) if streamed else _split_sharp(np.asarray(m.points, np.float32), nrm, T)
    return m.drawn


def _split_sharp(P: np.ndarray, N: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = P[T].astype(np.float64)
    big = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    size = np.linalg.norm(big, axis=1)
    way = big / np.maximum(size, 1e-30)[:, None]
    at, face = T.ravel(), np.repeat(np.arange(len(T)), 3)
    net = np.linalg.norm([np.bincount(at, big[face, k], minlength=len(P)) for k in range(3)], axis=0)
    # a point is worth splitting when its faces point apart: even in a row bent by 30 degrees they add up to this much
    corner = np.flatnonzero((net < 0.985 * np.bincount(at, size[face], minlength=len(P)))[at] & (size[face] > 0))
    if not len(corner):
        return P, N, T
    corner = corner[np.argsort(at[corner], kind="stable")]
    _, first, many = np.unique(at[corner], return_index=True, return_counts=True)
    if int((many.astype(np.int64) ** 2).sum()) > 8_000_000:  # (the hub of a huge fan)
        return P, N, T
    pairs = np.repeat(many, many)  # every corner at a point with every face at that point
    a = np.repeat(np.arange(len(corner)), pairs)
    b = np.repeat(np.repeat(first, many), pairs) + np.arange(len(a)) - np.repeat(np.cumsum(pairs) - pairs, pairs)
    fa, fb = face[corner[a]], face[corner[b]]
    near = (way[fa] * way[fb]).sum(1) > SHARP
    own = np.stack([np.bincount(a[near], big[fb[near], k], minlength=len(corner)) for k in range(3)], 1)
    own /= np.maximum(np.linalg.norm(own, axis=1), 1e-30)[:, None]
    key = np.column_stack([at[corner], np.round(own * 1e4)]).astype(np.int64)
    _, one, new = np.unique(key, axis=0, return_index=True, return_inverse=True)
    out = T.astype(np.int64).ravel().copy()
    out[corner] = len(P) + new.ravel()
    return (np.concatenate([P, P[at[corner[one]]]]), np.concatenate([np.asarray(N, np.float32), own[one].astype(np.float32)]).copy(),
            out.reshape(-1, 3).astype(np.asarray(T).dtype))


def _box_edges() -> np.ndarray:
    c = [np.array([x, y, z], np.float32) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    out = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(c[i] != c[j]) == 1:
                out += [c[i], c[j]]
    return np.array(out, np.float32)


BOX_EDGES = _box_edges()  # 12 edges of the unit cube [-1, 1]^3 as 24 points


def build(geo: Geometry | None, label: str = "") -> OverlayMesh | None:
    """The drawable pieces of a geometry, or None when there is nothing to draw."""
    from ..core.copies_view import real_tris
    from ..core.instances import real

    whole = geo  # a forest of copies is never made real here: views and renders draw the copies
    many = isinstance(geo, Geometry) and bool(geo.refs) and real_tris(geo) > MAX_DRAW_TRIS
    if many:
        return _copies(geo, label)
    geo = real(geo)
    if geo is None or geo.count("point") == 0:
        return None
    m = OverlayMesh(label=label, geo=geo, whole=whole)
    objects = geo.has_attrib("point", "scale") and geo.read("point", "scale").shape[1:] == (3,)
    rgb = point_rgb(geo)
    npts = geo.count("point")
    if not geo.count("prim") and npts > (MAX_CROSSES if objects else MAX_DRAW_POINTS):
        from ..core import stream

        m.stream_source = geo.P  # built once per cooked array, off the UI thread
        if objects:
            scale = geo.read("point", "scale")
            m.stream_kind, m.stream_scale = "objects", scale
            m.stream = stream.view(m.stream_source, stream.SCALE_RADIUS, {"scale": scale})  # |scale|, off the UI thread
        else:
            m.stream_kind = "points"
            m.stream = stream.view(m.stream_source, 0.0, {"Cd": rgb} if rgb is not None else None)
        return m
    if geo.count("prim") and not (geo.has_attrib("prim", "kind") and not geo.prim_closed.any()):
        tc = tri_count(geo)
        if tc and (npts > MAX_DRAW_POINTS or tc > MAX_DRAW_TRIS):  # faces to stream (not a set of curves)
            from ..core import meshstream

            m.stream_source, m.stream_kind = geo, "mesh"
            m.stream = meshstream.view(geo)
            return m
    m.fine = isinstance(whole, Geometry) and bool(whole.refs) and geo.count("prim") > MAX_WIRED
    _draw_first(m, geo, rgb)
    return m


def _copies(whole: Geometry, label: str) -> OverlayMesh | None:
    """A geometry with more copies than can be made real: what is loose in it as ever, its copies as copies."""
    from ..core import copies_draw
    from ..core.instances import light
    from .character_view import vertex_normals

    base, many = light(whole, copies_draw.closed)
    m = build(base, label) if base is not None and base.count("point") else None
    m = m or OverlayMesh(label=label)
    m.edges = m.edges[:0]  # (the ground between the copies: its wires would show through them)
    m.fine = True
    m.geo = m.whole = whole
    m.copies = copies_draw.make(many, _copies_colours, vertex_normals)
    if m.copies is not None:
        P = m.box if m.box is not None else m.points
        ends = [m.copies.box, *([np.array([np.min(P, 0), np.max(P, 0)])] if len(P) else [])]
        m.box = _corners(np.min(ends, axis=(0, 1)), np.max(ends, axis=(0, 1)))
    return m


def _copies_colours(one) -> tuple[np.ndarray, np.ndarray | None]:
    """(the colour of every face of a thing as its copies have it on average, what each copy's colour is times that)."""
    from ..render.look_scene import copies_colours

    g, n = one.geo, len(one.M)
    if not g.has_attrib("prim", "look"):
        return _face_colours(g), None
    own = {k: np.asarray(v, float) for k, v in one.attrs.items() if not k.startswith("obj_")}
    given, at = {k: v.mean(0, keepdims=True) for k, v in own.items()}, None
    if (t := own.get("tone")) is not None and t.shape[1:] == (4,) and np.ptp(t[:, :3], axis=0).max() > 0.01:
        # copies of about the same tone share an answer: a thing has some tens of tones, not one a tile
        for fine in (24.0, 8.0, 3.0):
            kinds, at = np.unique(np.round(t[:, :3] * fine), axis=0, return_inverse=True)
            if len(kinds) <= MOST_TONES:
                break
        at = at.reshape(-1)
        many = np.maximum(np.bincount(at), 1)
        tones = np.stack([np.bincount(at, t[:, k]) / many for k in range(4)], axis=1)
        given = {k: np.repeat(v, len(tones) + 1, axis=0) for k, v in given.items()}  # the mean first
        given["tone"][1:] = tones
    of = copies_colours(g, given, 1 if at is None else len(given["tone"]), 256 if at is None else 32)
    faces = _face_colours(g, {k: tuple(c[0]) for k, c in of.items()})
    if at is None or not of:
        return faces, None
    c = np.mean(list(of.values()), axis=0)
    return faces, np.clip(c[1:] / np.maximum(c[0], 0.02), 0.25, 4.0)[at].reshape(n, 3)


def _face_colours(g: Geometry, looks: dict | None = None) -> np.ndarray:
    """The colour of every face: its look's, its material's or the display colour. ``looks``: {look: colour} where that is known."""
    from ..render.look_scene import named, shown_colours
    from .theme import TOKENS

    plain = tuple(int(str(TOKENS["geo.display"]).lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    name = next((k for k in ("look", "material") if g.has_attrib("prim", k)), None)
    if name is None:
        return np.tile(np.asarray(plain, float), (g.count("prim"), 1))
    of = (shown_colours(g) if looks is None else looks).get if name == "look" else material_rgb
    names, at = named(g.read("prim", name))
    return np.array([(of(x) if x else None) or plain for x in names], float).reshape(-1, 3)[at]


def refresh_copies(m: OverlayMesh | None, eye, basis, fov: float, aspect: float, height_px: int, budget: int | None = None, outside: float = 0.0,
                   wait: bool = False) -> bool:
    """Choose the copies for this camera. True while a better choice is still being made: the last one is drawn meanwhile."""
    global _picker
    if m is None or m.copies is None:
        return False
    from ..core.copies_draw import BUDGET

    budget = BUDGET if budget is None else budget
    if m.picking is not None and m.picking[1].done():
        m.picked_key, m.picked = m.picking[0], m.picking[1].result()
        m.picking = None
    key = (*np.round(np.concatenate([np.ravel(eye), np.ravel(basis)]), 5), round(float(fov), 6), round(float(aspect), 4), int(height_px), int(budget), outside)
    if key == m.picked_key:
        return False
    args = (eye, basis, fov, aspect, height_px, budget, outside)
    if wait or m.picked is None or len(m.copies.M) <= PICK_HERE:
        m.picked_key, m.picked, m.picking = key, m.copies.pick(*args), None
        return False
    if m.picking is None:
        if _picker is None:
            from concurrent.futures import ThreadPoolExecutor

            _picker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orrunfx-stream-pick")
        m.picking = (key, _picker.submit(m.copies.pick, *args))
    return True


def _draw_first(m: OverlayMesh, geo: Geometry, rgb) -> None:
    """Draw the first MAX_DRAW_POINTS points of ``geo`` and what is among them (faces, wires, fibres, loose
    points or object boxes): a geometry that isn't streamed, or a streamed one whose build failed."""
    P = np.ascontiguousarray(geo.P[:MAX_DRAW_POINTS], np.float32)
    m.points = P
    if geo.count("prim") and geo.has_attrib("prim", "kind") and not geo.prim_closed.any():
        m.fibres, m.fibre_rgb = fibre_segments(geo, len(P))
    elif geo.count("prim"):
        tris, prim = surface_triangles(geo)
        keep = (tris < len(P)).all(axis=1) if len(tris) else np.zeros(0, bool)
        tris, prim = (tris[keep], prim[keep]) if len(tris) else (tris, prim)
        m.tris = np.ascontiguousarray(tris, np.uint32)
        if len(prim) and geo.has_attrib("prim", "shape"):
            m.tri_shape = np.asarray(geo.attrib("prim", "shape"), object).reshape(-1)[prim]
        if len(prim) and geo.has_attrib("prim", "look"):
            from ..render.look_scene import shown_colours

            _material_runs(m, np.asarray(geo.attrib("prim", "look"), object).reshape(-1)[prim], shown_colours(geo).get)
            m.material_names = [""] * len(m.material_runs)  # (looks are no physical materials)
        elif len(prim) and geo.has_attrib("prim", "material"):
            _material_runs(m, np.asarray(geo.attrib("prim", "material"), object).reshape(-1)[prim])
        if geo.has_attrib("point", "inside") and np.any(geo.attrib("point", "inside")):
            m.inside = np.ascontiguousarray(np.asarray(geo.attrib("point", "inside"), np.float32)[:len(P)])
        own = _own_lines(m, geo, len(P))
        if geo.has_attrib("prim", "ready_made"):  # a horse of 300 000 faces would be nothing but lines (Wire still shows them)
            ready = np.asarray(geo.read("prim", "ready_made"), bool).reshape(-1)
            m.fine = m.fine or int(ready.sum()) > MAX_WIRED
            own = ready if own is None else own | ready
            m.edges = prim_edges(geo, len(P), ~own)
        elif not m.fine:
            m.edges = prim_edges(geo, len(P), None if own is None else ~own)
        curves = ~np.asarray(geo.prim_closed, bool) if own is None else ~np.asarray(geo.prim_closed, bool) & ~own
        if len(m.tris) and len(m.edges) and curves.any():
            m.open_edges = prim_edges(geo, len(P), curves)
    used = np.zeros(geo.count("point"), dtype=bool)
    if len(geo.vertex_point):
        used[geo.vertex_point] = True
    loose = np.nonzero(~used[:len(P)])[0]
    if geo.has_attrib("point", "scale") and geo.attrib("point", "scale").shape[1:] == (3,):
        s = np.asarray(geo.attrib("point", "scale")[loose], np.float32)
        c = P[loose]
        m.boxes = (BOX_EDGES[None, :, :] * s[:, None, :] + c[:, None, :]).reshape(-1, 3)[:MAX_CROSSES * 24]
    else:
        m.crosses = P[loose][:MAX_CROSSES]
        if rgb is not None:
            m.cross_rgb = np.asarray(rgb[:len(P)][loose][:MAX_CROSSES], np.float32)


def point_rgb(geo: Geometry):
    """The colour a point or curve shows: its ``glow`` as bright as a screen gets, else its ``Cd``, or None."""
    cd = _cd(geo)
    if not (geo.has_attrib("point", "glow") and geo.read("point", "glow").shape[1:] == (3,)):
        return cd
    g = np.maximum(np.asarray(geo.read("point", "glow"), np.float64), 0.0)
    top = g.max(1, keepdims=True)
    lit = (g / np.maximum(top, 1.0)) ** (1 / 2.2)
    return np.where(top > 0.05, lit, 0.5 if cd is None else cd)


def _cd(geo: Geometry):
    if geo.has_attrib("point", "Cd") and geo.read("point", "Cd").shape[1:] == (3,):
        return geo.read("point", "Cd")
    return None


def tri_count(geo: Geometry) -> int:
    """How many triangles ``Geometry.triangles`` would make, without making them (span by span: the polygon
    arrays may be spilled)."""
    from ..core import rows

    ps, closed = geo.prim_start, geo.prim_closed
    n = len(ps) - 1
    if n <= 0:
        return 0
    sp = rows.spans(n)
    part = np.zeros(len(sp), np.int64)
    index = {a: i for i, (a, _) in enumerate(sp)}

    def job(a: int, b: int) -> None:
        sz = np.diff(np.asarray(ps[a:b + 1], np.int64))
        part[index[a]] = int(np.where(np.asarray(closed[a:b], bool) & (sz >= 3), sz - 2, 0).sum())

    rows.run(job, n)
    return int(part.sum())


def colour_groups(pts: np.ndarray, rgb: np.ndarray, size: int = 6, max_groups: int = 64):
    """Points split by colour for drawers that take one colour per call: [(points, (r, g, b))], colours
    rounded to ``size`` steps per channel (coarser until at most ``max_groups``)."""
    if not len(pts):
        return []
    rgb = np.clip(np.nan_to_num(np.asarray(rgb, np.float64)), 0.0, 1.0)
    for step in (size, 4, 3, 2, 1):
        q = np.round(rgb * step).astype(np.int64)
        groups, which = np.unique(q[:, 0] * 10_000 + q[:, 1] * 100 + q[:, 2], return_inverse=True)
        if len(groups) <= max_groups:
            break
    which = which.ravel()
    o = np.argsort(which, kind="stable")
    cuts = np.flatnonzero(np.diff(which[o])) + 1
    out = []
    for idx in np.split(o, cuts):
        col = rgb[idx].mean(0)
        out.append((pts[idx], (float(col[0]), float(col[1]), float(col[2]))))
    return out


def material_rgb(name: str) -> tuple | None:
    """The display colour of a physical material (its look's base colour), None if it has none."""
    from ..destruction.materials import STRUCTURAL
    from ..look import LIBRARY

    m = STRUCTURAL.get(str(name))
    look = LIBRARY.get(m.look) if m is not None else None
    return tuple(float(c) for c in look.display_rgb()) if look is not None else None


def _material_runs(m: OverlayMesh, mats: np.ndarray, rgb=material_rgb) -> None:
    """Sort the triangles by material (stable, so the tri_shape lookup moves with them) into runs; ``rgb``: a name's colour."""
    names = np.asarray([str(x) for x in mats])
    if not any(names):
        return
    order = np.argsort(names, kind="stable")
    m.tris = np.ascontiguousarray(m.tris[order])
    if len(m.tri_shape) == len(order):
        m.tri_shape = m.tri_shape[order]
    names = names[order]
    cut = np.flatnonzero(names[1:] != names[:-1]) + 1
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(names)], strict=True):
        m.material_runs.append((int(a), int(b - a), rgb(names[a]) if names[a] else None))
        m.material_names.append(str(names[a]))


_picker = None


def _pick(lod, key, eye, fov_y, height_px, budget, kind="points", frustum=None):
    """(key, {field of OverlayMesh: value}, error_px): this camera's selection, gathered. ``frustum`` (forward,
    right, up, aspect) leaves out chunks the camera can't see, so the budget goes to what it can."""
    visible = None
    if frustum is not None:
        from ..core.lod import frustum_visible

        # objects: a box reaches its node's radius past the centres' chunk box
        margin = lod.max_error[0] if kind == "objects" else 0.0
        visible = frustum_visible(lod.lo, lod.hi, eye, *frustum[:3], fov_y, frustum[3], margin=margin)
    sel = lod.select(eye, fov_y, max(1, int(height_px)), max_error_px=1.0, budget=budget, visible=visible)
    if kind == "mesh":
        from ..core.meshstream import MeshLOD

        T = np.ascontiguousarray(MeshLOD.gather(sel), np.float32)
        t3 = T.reshape(-1, 3, 3)
        n = np.cross(t3[:, 1] - t3[:, 0], t3[:, 2] - t3[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        return key, {"points": T, "tris": np.arange(len(T), dtype=np.uint32).reshape(-1, 3),
                     "normals": np.ascontiguousarray(np.repeat(n, 3, axis=0), np.float32)}, sel.error_px
    P, R = sel.gather()
    P = np.ascontiguousarray(P, np.float32)
    names = list(lod.levels[0].attrs)
    if kind == "objects":
        a = sel.gather_attrs(["scale", "count"])
        half = np.where((a["count"] == 1)[:, None], np.asarray(a["scale"], np.float32),
                        (np.asarray(R, np.float32) / np.float32(np.sqrt(3.0)))[:, None])
        boxes = (BOX_EDGES[None, :, :] * half[:, None, :] + P[:, None, :]).reshape(-1, 3)
        return key, {"boxes": np.ascontiguousarray(boxes, np.float32)}, sel.error_px
    out = {"crosses": P}
    if "Cd" in names:
        out["cross_rgb"] = np.asarray(sel.gather_attrs(["Cd"])["Cd"], np.float32)
    return key, out, sel.error_px


def _corners(lo, hi) -> np.ndarray:
    return np.asarray([lo, hi], np.float32)  # what Frame All needs of a cloud: its box


def _fall_back(m: OverlayMesh, why: BaseException) -> None:
    """The build failed (disk full, cancelled...): draw the first points, as before streaming, and say why."""
    import logging

    logging.getLogger(__name__).warning("streamed view of %s failed, drawing its first %d points: %s",
                                        m.label or "the cloud", MAX_DRAW_POINTS, why)
    m.stream_key, m.stream_pick = "failed", None
    if m.stream_kind == "mesh":  # the old way: faces, wires and loose points among the first points
        m.normals = np.zeros((0, 3), np.float32)
        m.box = None
        _draw_first(m, m.stream_source, _cd(m.stream_source))
        return
    P = np.ascontiguousarray(m.stream_source[:MAX_DRAW_POINTS], np.float32)
    m.points, m.box = P, None
    if m.stream_kind == "objects":
        s = np.asarray(m.stream_scale[:MAX_BOXES], np.float32)
        m.boxes = (BOX_EDGES[None, :, :] * s[:, None, :] + P[:MAX_BOXES, None, :]).reshape(-1, 3)
    else:
        m.crosses = P[:MAX_CROSSES]


def refresh_stream(m: OverlayMesh | None, eye, fov_y: float, height_px: int, budget: int | None = None,
                   wait: bool = False, frustum=None) -> str:
    """Choose a streamed cloud's points for this camera: ``none`` (not streamed), ``pending`` (the LOD is
    building, or this camera's points are being gathered off the UI thread: the last ones stay drawn),
    ``same`` (nothing new), ``changed`` (new crosses) or ``failed`` (fell back to the first points).
    ``wait`` gathers on the calling thread (tests, headless). ``frustum`` (forward, right, up, aspect) draws only
    the chunks in view (a shown cloud's box still frames whole)."""
    global _picker
    if m is None or m.stream is None:
        return "none"
    if m.stream_key == "failed":
        return "same"
    v = m.stream
    if v.error is not None:
        _fall_back(m, v.error)
        return "failed"
    if not v.ready:
        if v.box is not None and m.box is None:
            m.box = _corners(*v.box)
            if m.stream_kind != "mesh":
                m.points = m.box
        return "pending"
    lod = v.lod
    if m.stream_key is None:  # exact bounds: every chunk box holds its points
        m.box = _corners(lod.lo.min(0), lod.hi.max(0))
        if m.stream_kind != "mesh":
            m.points = m.box
    if budget is None:
        budget = {"mesh": MAX_STREAM_TRIS, "objects": MAX_BOXES}.get(m.stream_kind, MAX_CROSSES)
    changed = False
    fut = m.stream_pick
    if fut is not None:
        if not fut.done() and not wait:
            return "pending"
        m.stream_pick = None
        try:
            _apply(m, *fut.result())
        except Exception as e:  # noqa: BLE001 - a broken map: fall back, never break the paint
            _fall_back(m, e)
            return "failed"
        changed = True
    key = (tuple(np.round(np.asarray(eye, float), 6)), round(float(fov_y), 6), int(height_px), int(budget),
           None if frustum is None else tuple(np.round(np.concatenate([np.ravel(x) for x in frustum]), 6)))
    if key == m.stream_key:
        return "changed" if changed else "same"
    args = (lod, key, np.asarray(eye, float), float(fov_y), int(height_px), int(budget), m.stream_kind or "points",
            frustum)
    if wait:
        _apply(m, *_pick(*args))
        return "changed"
    if _picker is None:
        from concurrent.futures import ThreadPoolExecutor

        _picker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orrunfx-stream-pick")
    m.stream_pick = _picker.submit(_pick, *args)
    return "pending"


def _apply(m: OverlayMesh, key, fields: dict, error_px: float) -> None:
    for name, value in fields.items():
        setattr(m, name, value)
    m.stream_key, m.stream_error_px = key, error_px




def shade_fibres(seg: np.ndarray, rgb: np.ndarray, eye: np.ndarray, light: np.ndarray, levels: int = 10):
    """Kajiya-Kay shading of fibre segments for the viewport: diffuse sin(T, L) plus a highlight where the
    fibre is square to the half vector. Returns [(segment pairs, rgb)] in ``levels`` shade bands, so the
    line drawer needs only one colour per draw."""
    if not len(seg):
        return []
    a, b = seg[0::2].astype(np.float64), seg[1::2].astype(np.float64)
    t = b - a
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    mid = 0.5 * (a + b)
    L = np.asarray(light, float) - mid
    L /= np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-12)
    V = np.asarray(eye, float) - mid
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    H = L + V
    H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    tl = np.einsum("nd,nd->n", t, L)
    th = np.einsum("nd,nd->n", t, H)
    diff = np.sqrt(np.clip(1 - tl * tl, 0, 1))
    spec = np.sqrt(np.clip(1 - th * th, 0, 1)) ** 40
    shade = 0.25 + 0.75 * diff
    band = np.minimum((shade * levels).astype(int), levels - 1)
    # colour groups: pigment varies per strand (melanin), so group segments by colour as well as by shade
    rgb = np.asarray(rgb, np.float64).reshape(-1, 3)
    if len(rgb) != len(a):
        rgb = np.broadcast_to(rgb.mean(0), (len(a), 3))
    for step in (12, 6, 3, 1):  # coarser until there are few enough groups to draw
        key = np.round(np.clip(rgb, 0, 1) * step).astype(np.int64)
        groups, which = np.unique(key[:, 0] * 10_000 + key[:, 1] * 100 + key[:, 2], return_inverse=True)
        if len(groups) <= 32:
            break
    out = []
    for gi in range(len(groups)):
        in_group = which == gi
        base = rgb[in_group].mean(0)
        for k in range(levels):
            sel = in_group & (band == k)
            if not sel.any():
                continue
            lvl = (k + 0.5) / levels
            col = np.clip(base * lvl * 1.3 + 0.3 * spec[sel].mean(), 0.0, 1.0)
            out.append((np.stack([a[sel], b[sel]], 1).reshape(-1, 3).astype(np.float32),
                        tuple(float(c) for c in col)))
    return out


def _own_lines(m: OverlayMesh, geo: Geometry, npts: int):
    """The prims drawn in a colour of their own (a mask, or None): effects as their outlines, curves that have a colour
    or glow. Filled into ``m.lines``."""
    import json

    fx = effect_prims(geo)
    glow = point_rgb(geo)
    curves = ~geo.prim_closed & ~fx if glow is not None else np.zeros(len(fx), bool)
    if not (fx.any() or curves.any()):
        return None
    faces: tuple | None = None
    segs, rgbs = [], []
    if curves.any():
        a, b = prim_pairs(geo, npts, curves)
        segs.append(np.stack([geo.P[a], geo.P[b]], 1).reshape(-1, 3))
        rgbs.append(0.5 * (glow[a] + glow[b]))
    if fx.any():
        text = geo.read("prim", "effect")
        for s in dict.fromkeys(text[fx]):
            try:
                d = json.loads(s)
            except ValueError:
                d = {}
            if d.get("kind") == "stars":  # (a sky has no place)
                continue
            if d.get("kind") == "energy" and d.get("tinted") and geo.has_attrib("point", "Cd"):
                faces = faces or geo.triangles()
                _sheet(m, geo, np.asarray(text == s, bool), d, npts, faces)
                continue
            e = prim_edges(geo, npts, np.asarray(text == s, bool))
            if d.get("kind") == "black_hole" and d.get("disk"):  # the two edges of the disk round the horizon
                for i in np.flatnonzero(text == s):
                    P = np.asarray(geo.P[geo.prim_points(int(i))], np.float32)
                    mid = P.mean(0)
                    for r in (float(d["inner"]), float(d["outer"])):
                        Q = mid + r * (P - mid)
                        e = np.concatenate([e, np.stack([Q, np.roll(Q, -1, 0)], 1).reshape(-1, 3)])
            segs.append(e)
            c = np.asarray(d.get("colour") or (0.55, 0.75, 1.0), float)
            rgbs.append(np.tile((c / max(c.max(), 1e-9)) ** (1 / 2.2), (len(e) // 2, 1)))
    if segs:
        m.lines = np.ascontiguousarray(np.concatenate(segs), np.float32)
        m.line_rgb = np.ascontiguousarray(np.concatenate(rgbs), np.float32)
    return fx | curves


def _sheet(m: OverlayMesh, geo: Geometry, which: np.ndarray, d: dict, npts: int, faces: tuple | None = None) -> None:
    """An Energy Surface in its points' colours, as flat faces. One that hides nothing (a soft glow) is left to the renders."""
    hides = float(d.get("opacity", 0.0))
    if hides <= 0.0:
        return
    tris, prim = faces if faces is not None else geo.triangles()
    tris = tris[which[prim] & (tris < npts).all(1)]
    if not len(tris):
        return
    from ..core.effects import _attr  # (read as the renders read it)

    used = np.zeros(npts, bool)
    used[tris] = True
    idx, inv = np.flatnonzero(used), (np.cumsum(used) - 1)[tris]
    light = np.maximum(np.asarray(_attr(geo, "Cd", idx, 3, (1.0, 1.0, 1.0)), float), 0.0) * np.asarray(d.get("colour", (1.0, 1.0, 1.0))) * float(d.get("brightness", 1.0))
    level = np.ones(len(idx))
    if geo.has_attrib("point", "energy"):
        level = np.maximum(np.asarray(geo.read("point", "energy"), float)[idx], 0.0)
        light = light * np.maximum(level, 1.0)[:, None]
    light /= np.maximum(light.max(1, keepdims=True), 1.0)  # (its hue stays where a screen can't be as bright)
    rgb = light ** (1 / 2.2)
    under = m.sheets[0][2].mean(0) / 255.0 if m.sheets else np.zeros(3)  # a faint part shows the panel, which comes first
    rgb = under + (rgb - under) * np.minimum(level, 1.0)[:, None]
    m.sheets.append((np.ascontiguousarray(geo.P[idx], np.float32), np.ascontiguousarray(inv.reshape(-1, 3), np.uint32), np.rint(rgb * 255.0).astype(np.uint8), min(hides, 1.0)))


def far_first(meshes, eye) -> list:
    """The sheets of several meshes, those of the farthest mesh first."""
    held = [m for m in meshes if m is not None and m.sheets]
    held.sort(key=lambda m: -float(np.linalg.norm(m.sheets[0][0].mean(0) - np.asarray(eye, float))))
    return [s for m in held for s in m.sheets]


def shown_edges(m: OverlayMesh, shading: str) -> np.ndarray:
    """The edges a view mode draws of ``m``: those of faces belong to Wire and X-ray, a curve's always show."""
    return m.edges if shading in ("wire", "xray") or not len(m.tris) else m.open_edges


def prim_edges(geo: Geometry, npts: int, only: np.ndarray | None = None) -> np.ndarray:
    """Each polygon's and polyline's edges once (those of the prims in ``only``), as pairs of positions."""
    a, b = prim_pairs(geo, npts, only)
    return np.ascontiguousarray(np.stack([geo.P[a], geo.P[b]], 1).reshape(-1, 3), np.float32)


def prim_pairs(geo: Geometry, npts: int, only: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The two points of each edge."""
    starts, ends = geo.prim_start[:-1], geo.prim_start[1:]
    if only is not None:
        starts, ends = starts[only], ends[only]
    shut = geo.prim_closed if only is None else geo.prim_closed[only]
    sizes = ends - starts
    a_list, b_list = [], []
    vp = geo.vertex_point
    for k in np.unique(sizes):
        if k < 2:
            continue
        prims = np.nonzero(sizes == k)[0]
        idx = vp[starts[prims][:, None] + np.arange(k)]  # (m, k)
        a, b = idx[:, :-1], idx[:, 1:]
        closed = shut[prims]
        a_list.append(a.ravel())
        b_list.append(b.ravel())
        if closed.any() and k > 2:
            a_list.append(idx[closed, -1])
            b_list.append(idx[closed, 0])
    if not a_list:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    a, b = np.concatenate(a_list), np.concatenate(b_list)
    pairs = native.unique_pairs(a, b)
    pairs = pairs[(pairs < npts).all(axis=1)]
    return pairs[:, 0], pairs[:, 1]


def crosses(points: np.ndarray, size: float) -> np.ndarray:
    """Three short axis lines through each point (line pairs), ``size`` long."""
    if not len(points):
        return np.zeros((0, 3), np.float32)
    h = size / 2
    offs = np.array([[-h, 0, 0], [h, 0, 0], [0, -h, 0], [0, h, 0], [0, 0, -h], [0, 0, h]], np.float32)
    return (points[:, None, :] + offs[None, :, :]).reshape(-1, 3).astype(np.float32)


def thick_line_tris(vp: np.ndarray, pts: np.ndarray, width_px: float, w_px: float, h_px: float) -> np.ndarray:
    """Screen-space thick lines: each segment (pairs in ``pts``) becomes two triangles ``width_px`` wide in
    device pixels, as NDC positions (x, y, z) to draw with an identity view-projection. Core-profile OpenGL
    only promises 1 px lines, far too thin on a 4K screen, so handles and overlays are drawn this way.
    Segments crossing the camera plane are cut at it; segments fully behind it are dropped."""
    if len(pts) < 2:
        return np.zeros((0, 3), np.float32)
    p = np.asarray(pts, np.float64).reshape(-1, 2, 3)
    h4 = np.concatenate([p, np.ones((*p.shape[:2], 1))], axis=2) @ vp.T  # clip space (n, 2, 4)
    near = 1e-5
    a, b = h4[:, 0], h4[:, 1]
    keep = (a[:, 3] > near) | (b[:, 3] > near)
    a, b = a[keep], b[keep]
    for x, y in ((a, b), (b, a)):  # pull the end behind the camera onto the near plane
        behind = x[:, 3] <= near
        if behind.any():
            t = (near - x[behind, 3]) / (y[behind, 3] - x[behind, 3])
            x[behind] = x[behind] + (y[behind] - x[behind]) * t[:, None]
    na, nb = a[:, :3] / a[:, 3:4], b[:, :3] / b[:, 3:4]
    d = (nb[:, :2] - na[:, :2]) * np.array([w_px, h_px]) / 2  # direction in pixels
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    d = np.where(ln > 1e-9, d / np.where(ln > 1e-9, ln, 1), np.array([1.0, 0.0]))
    n = np.stack([-d[:, 1], d[:, 0]], axis=1) * (width_px / 2)  # half width, pixels
    off = np.concatenate([n * 2 / np.array([w_px, h_px]), np.zeros((len(n), 1))], axis=1)
    ext = np.concatenate([d * (width_px / 2) * 2 / np.array([w_px, h_px]), np.zeros((len(n), 1))], axis=1)
    na, nb = na - ext, nb + ext  # square caps, so joints of a box have no notches
    q = np.stack([na - off, na + off, nb + off, na - off, nb + off, nb - off], axis=1)
    return np.ascontiguousarray(q.reshape(-1, 3), np.float32)
