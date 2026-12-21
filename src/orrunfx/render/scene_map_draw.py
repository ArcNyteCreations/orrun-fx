# SPDX-License-Identifier: GPL-3.0-or-later
"""Drawing the scene map (``scene/scene_map.py``) with QPainter, on a widget or off-screen into a PNG.

One function draws the Map drawer, the minimap and the headless ``scene_map`` picture, so all three look alike:
boxes with their facing sides shaded (tops lightest), brick points as dots, the selected object in orange-red,
labels on picked objects ("Ship · 300 m up"), the shot camera and its frustum in amber, the height slice as a
dashed cyan outline. Colours follow the owner's "one stage" mockup. Boxes are drawn far to near (painter's order);
a box smaller than two pixels is a dot, so a town of thousands stays quick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..scene import scene_map as SM

BG = "#0d1016"
GRID, GRID_MAJOR = "#1a2029", "#232b36"
TOP, SIDE_A, SIDE_B, EDGE = "#55657a", "#36424f", "#2b353f", "#161b22"
DIM_TOP, DIM_SIDE, DIM_EDGE = "#262d36", "#1d232b", "#181d24"  # objects the Find filter leaves out
SEL_TOP, SEL_SIDE, SEL_EDGE = "#ffc2a8", "#ef8f6c", "#ff5a2a"
HOVER_EDGE = "#9fe8ff"
FOUND_TOP = "#7fd9c0"  # what the Find filter found, while one is typed
POINT = "#8fb3c9"
CYAN = "#3ec9d6"
SHOT = "#ffa028"
TEXT, TEXT_DIM, LABEL, SEL_LABEL = "#e6edf3", "#8b98a8", "#56d6b0", "#ff7a59"

# face corner indices into the corners array (index = x + 2y + 4z), wound outward
_FACES = np.array([[0, 2, 6, 4], [1, 5, 7, 3], [0, 4, 5, 1], [2, 3, 7, 6], [0, 1, 3, 2], [4, 6, 7, 5]])
MAX_LABELS = 12


class PerspCamera:
    """The shot camera seen through (Peek): perspective, vertical fov, the same project() as MapCamera."""

    view = "peek"

    def __init__(self, eye, target, fov: float, up=(0.0, 0.0, 1.0)):
        self.eye = np.asarray(eye, float)
        self.target = np.asarray(target, float)
        self.fov = float(fov)
        f = self.target - self.eye
        f /= max(float(np.linalg.norm(f)), 1e-9)
        r = np.cross(f, np.asarray(up, float))
        r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-9 else np.array([1.0, 0.0, 0.0])
        self._b = (f, r, np.cross(r, f))
        self.scale = 1.0

    def basis(self):
        return self._b

    def project(self, p, w: int, h: int):
        f, r, u = self._b
        rel = np.atleast_2d(np.asarray(p, float)) - self.eye
        z = rel @ f
        zc = np.maximum(z, 1e-3)
        s = 0.5 * h / math.tan(0.5 * self.fov)
        return np.stack([w * 0.5 + (rel @ r) / zc * s, h * 0.5 - (rel @ u) / zc * s], 1), z


@dataclass
class MapDraw:
    """What a draw call shows besides the boxes (all optional)."""

    selected: str | None = None
    hover: str | None = None
    matched: set | None = None  # names the Find filter keeps (None: no filter, all bright)
    shot: dict | None = None  # scene_map.shot_camera_of(...)
    slice: tuple[float | None, float | None] | None = None
    ground: float = 0.0
    labels: bool = True
    title: str | None = None  # top-left caption (the object count)
    grid: bool = True
    compact: bool = False  # the minimap: no grid text, smaller labels
    terrain: object | None = None  # a terrain.preview.Preview drawn under everything (Plan: image, Side: profile)
    layer: str = "plan"  # which Preview image Plan shows: plan, height or flow


def _qcolor(c):
    from PySide6.QtGui import QColor

    return QColor(c)


def _nice_step(span: float) -> float:
    """A grid step of 1, 2 or 5 times a power of ten, about a tenth of ``span``."""
    raw = max(span / 10.0, 1e-6)
    p = 10 ** math.floor(math.log10(raw))
    return next(m * p for m in (1, 2, 5, 10) if m * p >= raw)


def _draw_grid(p, cam, w: int, h: int, ground: float, lo, hi) -> None:
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPen

    if cam.view == "side":  # the ground line and height marks
        xy, _ = cam.project(np.array([[0.0, 0.0, ground]]), w, h)
        y = float(xy[0, 1])
        p.setPen(QPen(_qcolor(GRID_MAJOR), 1))
        p.drawLine(QPointF(0, y), QPointF(w, y))
        step = _nice_step(h / cam.scale)
        z = ground + step
        p.setPen(QPen(_qcolor(GRID), 1))
        while True:
            yy = float(cam.project(np.array([[0.0, 0.0, z]]), w, h)[0][0, 1])
            if yy < 0 or z - ground > 1e6:
                break
            p.drawLine(QPointF(0, yy), QPointF(w, yy))
            z += step
        return
    span = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), 1.0) * 1.3
    step = _nice_step(span)
    c = (np.asarray(lo, float) + np.asarray(hi, float)) / 2
    n = int(math.ceil(span / step / 2)) + 1
    x0, y0 = math.floor(c[0] / step) * step, math.floor(c[1] / step) * step
    segs, major = [], []
    for i in range(-n, n + 1):
        x, y = x0 + i * step, y0 + i * step
        a = [[x, y0 - n * step, ground], [x, y0 + n * step, ground]]
        b = [[x0 - n * step, y, ground], [x0 + n * step, y, ground]]
        (major if round(x / step) % 5 == 0 else segs).append(a)
        (major if round(y / step) % 5 == 0 else segs).append(b)
    for lines, col in ((segs, GRID), (major, GRID_MAJOR)):
        if not lines:
            continue
        xy, _ = cam.project(np.array(lines, float).reshape(-1, 3), w, h)
        p.setPen(QPen(_qcolor(col), 1))
        for k in range(0, len(xy), 2):
            p.drawLine(QPointF(*xy[k]), QPointF(*xy[k + 1]))


def _dashed(p, pts, colour: str, closed: bool = True, width: float = 1.2) -> None:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPen

    pen = QPen(_qcolor(colour), width)
    pen.setStyle(Qt.PenStyle.DashLine)
    p.setPen(pen)
    q = [QPointF(float(a), float(b)) for a, b in pts]
    for i in range(len(q) - (0 if closed else 1)):
        p.drawLine(q[i], q[(i + 1) % len(q)])


TERRAIN_SIDE = "#2a2f36"  # the silhouette's fill in Side
TERRAIN_LINE = "#8fcf5a"  # the section through y = 0 (the terrain wire colour)


def draw_terrain(p, w: int, h: int, cam, pv, layer: str = "plan") -> str | None:
    """The terrain under the boxes: in Plan its picture (``layer``) stretched over its world extent, in Side its
    silhouette and the section through y = 0. Returns what was drawn (None in 3D)."""
    from PySide6.QtCore import QPointF, QRectF
    from PySide6.QtGui import QImage, QPen, QPolygonF

    x0, y0, x1, y1 = pv.extent
    if cam.view == "plan":
        img = {"plan": pv.plan, "height": pv.height, "flow": pv.flow}.get(layer, pv.plan)
        xy, _ = cam.project(np.array([[x0, y0, pv.hrange[0]], [x1, y1, pv.hrange[0]]]), w, h)
        if xy[1, 1] < xy[0, 1]:  # north up the screen: row 0 (y0) goes at the bottom
            img = img[::-1]
        img = np.ascontiguousarray(img)
        q = QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 3, QImage.Format.Format_RGB888)
        r = QRectF(QPointF(min(xy[:, 0]), min(xy[:, 1])), QPointF(max(xy[:, 0]), max(xy[:, 1])))
        p.setRenderHint(p.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(r, q)
        return layer
    if cam.view == "side":
        xs = pv.profile_x
        top, _ = cam.project(np.stack([xs, np.zeros_like(xs), pv.profile_top], 1), w, h)
        base, _ = cam.project(np.array([[xs[-1], 0.0, pv.hrange[0] - 0.05 * (pv.hrange[1] - pv.hrange[0])],
                                        [xs[0], 0.0, pv.hrange[0] - 0.05 * (pv.hrange[1] - pv.hrange[0])]]), w, h)
        poly = QPolygonF([QPointF(*a) for a in top] + [QPointF(*a) for a in base])
        p.setPen(QPen(_qcolor(TERRAIN_SIDE).lighter(140), 1.0))
        p.setBrush(_qcolor(TERRAIN_SIDE))
        p.drawPolygon(poly)
        mid, _ = cam.project(np.stack([xs, np.zeros_like(xs), pv.profile_mid], 1), w, h)
        p.setPen(QPen(_qcolor(TERRAIN_LINE), 1.4))
        p.drawPolyline(QPolygonF([QPointF(*a) for a in mid]))
        return "side"
    return None


def draw_map(p, w: int, h: int, cam, items: list[SM.Proxy], opt: MapDraw | None = None) -> dict:
    """Draw ``items`` seen by ``cam`` (a MapCamera or PerspCamera) into the painter's w x h area.
    Returns {"drawn", "dots", "labels"} counts (for tests and the speed gate)."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QBrush, QFont, QPen, QPolygonF

    opt = opt or MapDraw()
    p.save()
    p.setRenderHint(p.RenderHint.Antialiasing, True)
    p.fillRect(QRectF(0, 0, w, h), _qcolor(BG))
    stats = {"drawn": 0, "dots": 0, "labels": 0}
    persp = isinstance(cam, PerspCamera)
    if opt.terrain is not None and not persp:
        p.save()
        stats["terrain"] = draw_terrain(p, w, h, cam, opt.terrain, opt.layer)
        p.restore()
    b = SM.bounds(items)
    lo, hi = (b if b is not None else (np.array([-5.0, -5, 0]), np.array([5.0, 5, 1])))
    if opt.grid and not persp:
        _draw_grid(p, cam, w, h, opt.ground, lo, hi)
    if opt.slice is not None and b is not None and not persp:  # the slice: dashed outline of what it keeps
        zl = opt.slice[0] if opt.slice[0] is not None else lo[2]
        zh = opt.slice[1] if opt.slice[1] is not None else hi[2]
        if cam.view == "side":
            for z in (zl, zh):
                xy, _ = cam.project(np.array([[lo[0], 0, z], [hi[0], 0, z]]), w, h)
                _dashed(p, [(0, xy[0, 1]), (w, xy[1, 1])], CYAN, closed=False)
        else:
            rect = np.array([[lo[0], lo[1], zl], [hi[0], lo[1], zl], [hi[0], hi[1], zl], [lo[0], hi[1], zl]])
            _dashed(p, cam.project(rect, w, h)[0], CYAN)
    by_name = {q.name: q for q in items}
    if items:
        own = [i for i, q in enumerate(items) for _ in q.boxes]  # each shape box's object
        C = np.stack([c for q in items for c in q.boxes])  # (N, 8, 3): every object's shape boxes
        n = len(C)
        xy, depth = cam.project(C.reshape(-1, 3), w, h)
        xy, depth = xy.reshape(n, 8, 2), depth.reshape(n, 8)
        centre = C.mean(1)
        fc = C[:, _FACES].mean(2)  # (N, 6, 3) face centres
        nrm = fc - centre[:, None]
        nrm /= np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-12)
        f = cam.basis()[0]
        if persp:
            seen = np.einsum("nkd,nkd->nk", nrm, fc - cam.eye) < -1e-9
            infront = depth.max(1) > 1e-3
        else:
            seen = (nrm @ f) < -1e-6
            infront = np.ones(n, bool)
        lit = np.clip(nrm[..., 2], -1, 1)  # tops lightest, then the sides by which way they face
        side_a = (nrm @ np.array([0.6, -0.8, 0.0])) > 0
        order = np.argsort(-depth.mean(1))
        ext = np.ptp(xy, axis=1)  # (N, 2) screen size
        tiny = (ext.max(1) < 2.0)
        onscreen = (xy[..., 0].max(1) >= 0) & (xy[..., 0].min(1) <= w) & (xy[..., 1].max(1) >= 0) & \
                   (xy[..., 1].min(1) <= h) & infront
        last = {own[u]: u for u in order if onscreen[u]}  # an object's dots go on after its nearest box
        cols = {}
        for key in ("n", "d", "s", "m"):
            top, sa, sb, edge = {"n": (TOP, SIDE_A, SIDE_B, EDGE), "d": (DIM_TOP, DIM_SIDE, DIM_SIDE, DIM_EDGE),
                                 "s": (SEL_TOP, SEL_SIDE, SEL_SIDE, SEL_EDGE), "m": (FOUND_TOP, SIDE_A, SIDE_B, LABEL)}[key]
            cols[key] = (QBrush(_qcolor(top)), QBrush(_qcolor(sa)), QBrush(_qcolor(sb)),
                         QPen(_qcolor(edge), 1.0 if key == "n" or key == "d" else 1.6))
        dot_pen = QPen(_qcolor(POINT), 1.6)
        drawn = set()
        for u in order:
            if not onscreen[u]:
                continue
            i = own[u]
            q = items[i]
            drawn.add(i)
            key = "s" if q.name == opt.selected else ("n" if opt.matched is None else
                                                     "m" if q.name in opt.matched else "d")
            top_b, sa_b, sb_b, edge_pen = cols[key]
            if tiny[u] and key not in ("s", "m"):
                p.setPen(QPen(top_b.color(), 2))
                p.drawPoint(QPointF(*xy[u].mean(0)))
            else:
                p.setPen(edge_pen)
                for k in np.nonzero(seen[u])[0]:
                    p.setBrush(top_b if lit[u, k] > 0.5 else (sa_b if side_a[u, k] else sb_b))
                    p.drawPolygon(QPolygonF([QPointF(*xy[u, j]) for j in _FACES[k]]))
            if q.points is not None and len(q.points) and key != "s" and last.get(i) == u:
                pxy, pz = cam.project(q.points, w, h)
                ok = pz > 1e-3 if persp else np.ones(len(pz), bool)
                p.setPen(dot_pen if key == "n" else QPen(_qcolor(DIM_TOP if key == "d" else FOUND_TOP), 1.6))
                p.drawPoints(QPolygonF([QPointF(float(a), float(c)) for a, c in pxy[ok]]))
                stats["dots"] += int(ok.sum())
        stats["drawn"] = len(drawn)
        if opt.hover and opt.hover in by_name and opt.hover != opt.selected:
            j = items.index(by_name[opt.hover])
            p.setPen(QPen(_qcolor(HOVER_EDGE), 1.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for u in (u for u in range(n) if own[u] == j):
                for k in np.nonzero(seen[u])[0]:
                    p.drawPolygon(QPolygonF([QPointF(*xy[u, m]) for m in _FACES[k]]))
    # the shot camera and its frustum
    if opt.shot is not None and not persp:
        apex, far = SM.shot_frustum(opt.shot["eye"], opt.shot["target"], opt.shot["fov"], opt.shot["aspect"],
                                    length=1.2 * float(np.linalg.norm(np.asarray(opt.shot["target"], float) -
                                                                      np.asarray(opt.shot["eye"], float))))
        pts, _ = cam.project(np.vstack([apex, far]), w, h)
        p.setPen(QPen(_qcolor(SHOT), 1.3))
        a = QPointF(*pts[0])
        for k in range(1, 5):
            p.drawLine(a, QPointF(*pts[k]))
        pen = QPen(_qcolor(SHOT), 0.8)
        pen.setStyle(Qt.PenStyle.DotLine)
        p.setPen(pen)
        for k in range(4):
            p.drawLine(QPointF(*pts[1 + k]), QPointF(*pts[1 + (k + 1) % 4]))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_qcolor(SHOT))
        p.drawEllipse(a, 4.5, 4.5)
        if opt.labels and not opt.compact:
            _text(p, a + QPointF(-28, 18), "Shot cam", SHOT, 8 if opt.compact else 9)
            stats["labels"] += 1
    # labels: the selected object, the one under the mouse, what the filter found (a few) and things far up;
    # never on top of each other, never cut by the edge
    if opt.labels and items:
        from PySide6.QtGui import QFontMetricsF

        names = []
        if opt.selected in by_name:
            names.append(opt.selected)
        if opt.hover in by_name and opt.hover not in names:
            names.append(opt.hover)
        if not opt.compact:
            if opt.matched is not None and len(opt.matched) <= MAX_LABELS:
                names += sorted(nm for nm in opt.matched if nm in by_name and nm not in names)
            high = sorted((q for q in items if q.lo[2] - opt.ground >= 20.0),
                          key=lambda q: -float(np.ptp(q.corners, 0).prod()))
            names += [q.name for q in high[:4] if q.name not in names]
        size = 8 if opt.compact else 9
        taken: list = [QRectF(0, 0, 150, 20)] if opt.title else []
        for nm in names[:MAX_LABELS]:
            q = by_name[nm]
            pxy, pz = cam.project(np.array([[*(q.lo[:2] + q.hi[:2]) / 2, q.hi[2]]]), w, h)
            if persp and pz[0] <= 1e-3:
                continue
            x, y = float(pxy[0, 0]), float(pxy[0, 1])
            if not (-50 <= x <= w + 50 and -20 <= y <= h + 20):
                continue
            txt = SM.label(q, opt.ground) + (" (selected)" if nm == opt.selected and not opt.compact else "")
            f = QFont()
            f.setPointSizeF(size)
            f.setBold(nm == opt.selected)
            fm = QFontMetricsF(f)
            tw, th = fm.horizontalAdvance(txt), fm.height()
            x = min(max(2.0, x + 6), w - tw - 2)
            y = min(max(th, y - 6), h - 4)
            r = QRectF(x, y - fm.ascent(), tw, th)
            if any(r.intersects(t) for t in taken) and nm != opt.selected:
                continue
            taken.append(r)
            colour = SEL_LABEL if nm == opt.selected else (TEXT if q.lo[2] - opt.ground >= 20.0 else LABEL)
            _text(p, QPointF(x, y), txt, colour, size, bold=nm == opt.selected)
            stats["labels"] += 1
    if opt.title:
        f = QFont()
        f.setPointSizeF(8 if opt.compact else 9)
        p.setFont(f)
        p.setPen(_qcolor(TEXT_DIM))
        p.drawText(QRectF(8, 4, w - 16, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, opt.title)
    p.restore()
    return stats


def _text(p, at, text: str, colour: str, size: float, bold: bool = False) -> None:
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QFont

    f = QFont()
    f.setPointSizeF(size)
    f.setBold(bold)
    p.setFont(f)
    p.setPen(_qcolor("#000000"))
    p.drawText(at + QPointF(1, 1), text)  # a shadow, so a label reads over any box
    p.setPen(_qcolor(colour))
    p.drawText(at, text)


def render_png(items: list[SM.Proxy], cam, width: int, height: int, path, opt: MapDraw | None = None,
               caption: str = "") -> dict:
    """The map as a PNG (the image convention: {image, width, height, caption, ...})."""
    from PySide6.QtGui import QImage, QPainter

    from . import preview

    preview.ensure_qt()
    img = QImage(width, height, QImage.Format.Format_RGB32)
    p = QPainter(img)
    try:
        stats = draw_map(p, width, height, cam, items, opt)
    finally:
        p.end()
    return preview.save(img, preview.out_path(path, "scene-map"), caption, **stats)
