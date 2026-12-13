# SPDX-License-Identifier: GPL-3.0-or-later
"""What the viewport draws for the displayed node and template nodes (the display and template flags).

Pure NumPy, shared by the GPU and the software viewport: polygon faces as triangles, edges as line
segments, loose points as small crosses, and objects (points with a ``scale`` attribute and no faces)
as wire boxes.

A point cloud of more than MAX_DRAW_POINTS points (a big Scatter, a result spilled to disk) is never read
whole here: ``build`` starts a streamed LOD of it in the background (core/stream.py) and ``refresh_stream``
picks, per camera, at most MAX_CROSSES points or LOD nodes (the nearest chunks finest), paging in only those.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.geometry import Geometry

MAX_DRAW_POINTS = 2_000_000
MAX_CROSSES = 200_000


@dataclass
class OverlayMesh:
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint32))
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # pairs of points
    crosses: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # loose point positions
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))  # box edges, pairs
    # hair and fur (open polylines with a prim "kind"): segments as pairs, one colour per segment (from Cd)
    fibres: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    fibre_rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    label: str = ""
    # the node that made each triangle (a field mesh's ``shape`` face attribute), for click-to-select
    tri_shape: np.ndarray = field(default_factory=lambda: np.zeros(0, object))
    # a huge point cloud: its streamed LOD build (core/stream.View); crosses then come from refresh_stream
    stream: object = None
    stream_source: object = None  # the cloud's points (read only for the fallback when the build fails)
    stream_key: object = None
    stream_pick: object = None  # the camera's selection being gathered off the UI thread (a Future)
    stream_error_px: float = 0.0  # the error bound the last selection needed (above 1 px: budget-limited)
    vertex_normals: np.ndarray | None = None  # filled once by normals() (the viewport draws it every repaint)


def normals(m: OverlayMesh) -> np.ndarray:
    """The mesh's vertex normals, worked out once per cooked result."""
    if m.vertex_normals is None or len(m.vertex_normals) != len(m.points):
        from . import character_view as CV

        m.vertex_normals = np.ascontiguousarray(CV.vertex_normals(m.points, m.tris), np.float32)
    return m.vertex_normals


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
    if geo is None or geo.count("point") == 0:
        return None
    m = OverlayMesh(label=label)
    objects = geo.has_attrib("point", "scale") and geo.attrib("point", "scale").shape[1:] == (3,)
    if geo.count("point") > MAX_DRAW_POINTS and not geo.count("prim") and not objects:
        from ..core import stream

        m.stream_source = geo.P
        m.stream = stream.view(m.stream_source)  # built once per cooked array, off the UI thread
        return m
    P = np.ascontiguousarray(geo.P[:MAX_DRAW_POINTS], np.float32)
    m.points = P
    if geo.count("prim") and geo.has_attrib("prim", "kind") and not geo.prim_closed.any():
        m.fibres, m.fibre_rgb = fibre_segments(geo, len(P))
    elif geo.count("prim"):
        tris, prim = geo.triangles()
        keep = (tris < len(P)).all(axis=1) if len(tris) else np.zeros(0, bool)
        tris, prim = (tris[keep], prim[keep]) if len(tris) else (tris, prim)
        m.tris = np.ascontiguousarray(tris, np.uint32)
        if len(prim) and geo.has_attrib("prim", "shape"):
            m.tri_shape = np.asarray(geo.attrib("prim", "shape"), object).reshape(-1)[prim]
        m.edges = prim_edges(geo, len(P))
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
    return m


_picker = None


def _pick(lod, key, eye, fov_y, height_px, budget):
    sel = lod.select(eye, fov_y, max(1, int(height_px)), max_error_px=1.0, budget=budget)
    return key, np.ascontiguousarray(sel.gather()[0], np.float32), sel.error_px


def _corners(lo, hi) -> np.ndarray:
    return np.asarray([lo, hi], np.float32)  # what Frame All needs of a cloud: its box


def _fall_back(m: OverlayMesh, why: BaseException) -> None:
    """The build failed (disk full, cancelled...): draw the first points, as before streaming, and say why."""
    import logging

    logging.getLogger(__name__).warning("streamed view of %s failed, drawing its first %d points: %s",
                                        m.label or "the cloud", MAX_DRAW_POINTS, why)
    P = np.ascontiguousarray(m.stream_source[:MAX_DRAW_POINTS], np.float32)
    m.points, m.crosses, m.stream_key, m.stream_pick = P, P[:MAX_CROSSES], "failed", None


def refresh_stream(m: OverlayMesh | None, eye, fov_y: float, height_px: int, budget: int = MAX_CROSSES,
                   wait: bool = False) -> str:
    """Choose a streamed cloud's points for this camera: ``none`` (not streamed), ``pending`` (the LOD is
    building, or this camera's points are being gathered off the UI thread: the last ones stay drawn),
    ``same`` (nothing new), ``changed`` (new crosses) or ``failed`` (fell back to the first points).
    ``wait`` gathers on the calling thread (tests, headless)."""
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
        if v.box is not None and not len(m.points):
            m.points = _corners(*v.box)
        return "pending"
    lod = v.lod
    if len(m.points) != 2 or m.stream_key is None:  # exact bounds: every chunk box holds its points
        m.points = _corners(lod.lo.min(0), lod.hi.max(0))
    changed = False
    fut = m.stream_pick
    if fut is not None:
        if not fut.done() and not wait:
            return "pending"
        m.stream_pick = None
        try:
            m.stream_key, m.crosses, m.stream_error_px = fut.result()
        except Exception as e:  # noqa: BLE001 - a broken map: fall back, never break the paint
            _fall_back(m, e)
            return "failed"
        changed = True
    key = (tuple(np.round(np.asarray(eye, float), 6)), round(float(fov_y), 6), int(height_px), int(budget))
    if key == m.stream_key:
        return "changed" if changed else "same"
    args = (lod, key, np.asarray(eye, float), float(fov_y), int(height_px), int(budget))
    if wait:
        m.stream_key, m.crosses, m.stream_error_px = _pick(*args)
        return "changed"
    if _picker is None:
        from concurrent.futures import ThreadPoolExecutor

        _picker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orrunfx-stream-pick")
    m.stream_pick = _picker.submit(_pick, *args)
    return "pending"


HAIR_RGB = (0.35, 0.22, 0.12)  # a fibre with no Cd: mid brown


def fibre_segments(geo: Geometry, npts: int) -> tuple[np.ndarray, np.ndarray]:
    """Each fibre's segments as pairs of positions, and a colour per segment (its first point's Cd)."""
    vp = geo.vertex_point
    ends = geo.prim_start[1:]
    a = np.arange(len(vp) - 1)
    last = np.zeros(len(vp), dtype=bool)
    last[ends - 1] = True
    a = a[~last[:-1]]
    pa, pb = vp[a], vp[a + 1]
    ok = (pa < npts) & (pb < npts)
    pa, pb = pa[ok], pb[ok]
    seg = np.ascontiguousarray(np.stack([geo.P[pa], geo.P[pb]], 1).reshape(-1, 3), np.float32)
    if geo.has_attrib("point", "Cd") and geo.attrib("point", "Cd").shape[1:] == (3,):
        rgb = np.asarray(geo.attrib("point", "Cd")[pa], np.float32)
    else:
        rgb = np.tile(np.asarray(HAIR_RGB, np.float32), (len(pa), 1))
    return seg, rgb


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


def prim_edges(geo: Geometry, npts: int) -> np.ndarray:
    """Each polygon's and polyline's edges once, as pairs of positions."""
    starts, ends = geo.prim_start[:-1], geo.prim_start[1:]
    sizes = ends - starts
    a_list, b_list = [], []
    vp = geo.vertex_point
    for k in np.unique(sizes):
        if k < 2:
            continue
        prims = np.nonzero(sizes == k)[0]
        idx = vp[starts[prims][:, None] + np.arange(k)]  # (m, k)
        a, b = idx[:, :-1], idx[:, 1:]
        closed = geo.prim_closed[prims]
        a_list.append(a.ravel())
        b_list.append(b.ravel())
        if closed.any() and k > 2:
            a_list.append(idx[closed, -1])
            b_list.append(idx[closed, 0])
    if not a_list:
        return np.zeros((0, 3), np.float32)
    a, b = np.concatenate(a_list), np.concatenate(b_list)
    pairs = np.unique(np.sort(np.stack([a, b], axis=1), axis=1), axis=0)
    pairs = pairs[(pairs < npts).all(axis=1)]
    return np.ascontiguousarray(geo.P[pairs.ravel()], np.float32)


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
