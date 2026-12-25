# SPDX-License-Identifier: GPL-3.0-or-later
"""The Stage material: Gamma glass (design bible "Orrun FX design bible (Gamma)", 2026-12-13).

Every surface is the same dark frosted glass: a blurred copy of the shot behind it (``Backdrop``: a small,
downsampled grab of the viewport, refreshed only when the viewport draws a new frame, at most a few times a
second), a frosted body, a text bed of about 88 % inside the rim, and a glass rim (bright outer line, dark line,
pale band, thin inner line) with cut-glass chamfers at the top left and bottom right only. With no backdrop
(first frame, Reduce transparency, a slow machine) the glass falls back to a plain dark tint: no blur, same rim.
No grain, glow, haze or metal.
"""

from __future__ import annotations

from contextlib import contextmanager

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPoint, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygon,
    QRadialGradient,
    QRegion,
)
from PySide6.QtWidgets import QAbstractButton, QApplication, QCheckBox, QMenu, QRadioButton, QWidget

from ..theme import TOKENS
from ..view_image import pushes_frames

TIERS = ("chrome", "plate", "drawer")


def colour(value: str) -> QColor:
    """A QColor from a token value: #rrggbb or rgba(r, g, b, a) with a in 0..1."""
    v = value.strip()
    if v.startswith("rgba("):
        r, g, b, a = (float(x) for x in v[5:-1].split(","))
        c = QColor(int(r), int(g), int(b))
        c.setAlphaF(a)
        return c
    return QColor(v)


def chamfer_path(rect: QRectF, cut: float | None = None) -> QPainterPath:
    """The Stage outline: a rectangle with its top-left and bottom-right corners cut at 45 degrees."""
    c = float(TOKENS["chamfer"] if cut is None else cut)
    c = max(0.0, min(c, rect.width() / 2, rect.height() / 2))
    x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
    path = QPainterPath(QPointF(x0 + c, y0))
    path.lineTo(x1, y0)
    path.lineTo(x1, y1 - c)
    path.lineTo(x1 - c, y1)
    path.lineTo(x0, y1)
    path.lineTo(x0, y0 + c)
    path.closeSubpath()
    return path


def cut_path(rect: QRectF, cut: float) -> QPainterPath:
    """A rectangle with only its top-left corner cut: the in-view obsidian buttons (owner: one cut, not two)."""
    c = max(0.0, min(float(cut), rect.width() / 2, rect.height() / 2))
    x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
    path = QPainterPath(QPointF(x0 + c, y0))
    path.lineTo(x1, y0)
    path.lineTo(x1, y1)
    path.lineTo(x0, y1)
    path.lineTo(x0, y0 + c)
    path.closeSubpath()
    return path


def paint_obsidian(p: QPainter, r: QRectF, cut: float, down: bool = False, hover: bool = False,
                   latched: bool = False) -> QPainterPath:
    """Polished obsidian (owner, 2026-12-14): a near-black body, a curved soft reflection of the light above it,
    cool bounce light along the bottom, a dark keyline round it and a fine lit edge that runs from the top-left
    cut and fades. Pressed, the reflection goes and the lit edge turns dark (felt at once, no animation).
    Latched keeps the grey face of every latched control. Returns the outline."""
    path = cut_path(r, cut)
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    body = QLinearGradient(r.topLeft(), r.bottomLeft())
    if latched and not down:
        body.setColorAt(0.0, colour(str(TOKENS["latch.top"])))
        body.setColorAt(1.0, colour(str(TOKENS["latch.fill"])))
    else:
        body.setColorAt(0.0, colour(TOKENS["obsidian.bottom" if down else "obsidian.top"]))
        body.setColorAt(1.0, colour(str(TOKENS["obsidian.bottom"])))
    p.fillPath(path, QBrush(body))
    p.setClipPath(path)
    if not down:
        # the reflection: an ellipse of light hanging over the top edge, soft at its rim (polished stone)
        w, h = r.width(), r.height()
        ell = QRectF(r.left() - w * 0.15, r.top() - h * 0.95, w * 1.3, h * 1.45)
        p.save()
        p.translate(ell.center())
        p.scale(1.0, ell.height() / max(1.0, ell.width()))
        rad = QRadialGradient(QPointF(0, 0), ell.width() / 2)
        lit = colour(str(TOKENS["obsidian.reflect"]))
        clear = QColor(lit)
        clear.setAlphaF(0.0)
        rad.setColorAt(0.0, lit)
        rad.setColorAt(0.78, QColor(lit.red(), lit.green(), lit.blue(), int(lit.alpha() * 0.55)))
        rad.setColorAt(1.0, clear)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(rad))
        p.drawEllipse(QPointF(0, 0), ell.width() / 2, ell.width() / 2)
        p.restore()
        bounce = QLinearGradient(r.bottomLeft(), QPointF(r.left(), r.bottom() - h * 0.55))
        b = colour(str(TOKENS["obsidian.bounce"]))
        bc = QColor(b)
        bc.setAlphaF(0.0)
        bounce.setColorAt(0.0, b)
        bounce.setColorAt(1.0, bc)
        p.fillRect(r, QBrush(bounce))
        if hover:
            p.fillPath(path, colour(str(TOKENS["flat.hover"])))
    p.setClipping(False)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(colour(str(TOKENS["obsidian.keyline"])), 1.0))
    p.drawPath(path)
    inner = cut_path(r.adjusted(1, 1, -1, -1), max(0.0, cut - 0.4))
    p.setPen(QPen(colour(TOKENS["obsidian.hover.edge" if hover and not down else "obsidian.edge"]), 1.0))
    p.drawPath(inner)
    # the lit edge: bright at the cut, fading along the top and down the left (dark when pressed)
    c = max(0.0, min(cut, r.width() / 2, r.height() / 2))
    lip = QPainterPath(QPointF(r.left() + 1, r.bottom() - 2))
    lip.lineTo(r.left() + 1, r.top() + 1 + c)
    lip.lineTo(r.left() + 1 + c, r.top() + 1)
    lip.lineTo(r.right() - 2, r.top() + 1)
    if down:
        p.setPen(QPen(colour(str(TOKENS["slab.down.top"])), 1.2))
    else:
        g = QLinearGradient(r.topLeft(), r.topLeft() + QPointF(r.width() * 0.9, r.height() * 0.9))
        on = colour(str(TOKENS["obsidian.lit"]))
        off = QColor(on)
        off.setAlphaF(0.05)
        g.setColorAt(0.0, on)
        g.setColorAt(1.0, off)
        p.setPen(QPen(QBrush(g), 1.0))
    p.drawPath(lip)
    p.restore()
    return path


def polygon_path(pts: list[QPointF]) -> QPainterPath:
    """A closed path through pts (clockwise on screen, so (-dy, dx) points inside)."""
    path = QPainterPath(pts[0])
    for q in pts[1:]:
        path.lineTo(q)
    path.closeSubpath()
    return path


def inset_polygon(pts: list[QPointF], by: float) -> list[QPointF]:
    """pts moved inward by ``by`` px, edge by edge (each edge slides along its inward normal; neighbours meet
    where their slid lines cross). Works for the L shapes' 90 and 45 degree corners, convex or not."""
    n = len(pts)
    lines = []
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        dx, dy = b.x() - a.x(), b.y() - a.y()
        ln = max(1e-9, (dx * dx + dy * dy) ** 0.5)
        nx, ny = -dy / ln * by, dx / ln * by
        lines.append((QPointF(a.x() + nx, a.y() + ny), QPointF(dx, dy)))
    out = []
    for i in range(n):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        den = d1.x() * d2.y() - d1.y() * d2.x()
        if abs(den) < 1e-9:  # parallel neighbours: keep the slid point
            out.append(p2)
            continue
        t = ((p2.x() - p1.x()) * d2.y() - (p2.y() - p1.y()) * d2.x()) / den
        out.append(QPointF(p1.x() + d1.x() * t, p1.y() + d1.y() * t))
    return out


def l_points(w: float, h: float, corner: str, arm: float, leg: float, cut: float) -> list[QPointF]:
    """The outline of a glass L in a w x h box, clockwise (bible "Layout": the main L top left, its mirror bottom
    right). arm: the horizontal bar's thickness; leg: the upright's width. Chamfers stay top left and bottom
    right only: the main L cuts its outer corner and both ends' bottom-right corners, the mirror cuts its outer
    corner (bottom right) and both ends' top-left corners; the inner corner takes a cut of the same glass.

    The shape's outer line sits half a pixel in, on whole pixels, like chamfer_path's callers."""
    c = float(cut)
    x0, y0, x1, y1 = 0.5, 0.5, w - 0.5, h - 0.5
    if h <= arm + 2:  # no leg: a plain bar with the same two cuts (the sidebar hidden, a workspace with no tools)
        return [QPointF(*q) for q in ((x0 + c, y0), (x1, y0), (x1, y1 - c), (x1 - c, y1), (x0, y1), (x0, y0 + c))]
    if corner == "tl":
        ay, lx = y0 + arm, x0 + leg  # arm bottom, leg right edge
        ci = min(c, (x1 - lx) / 2, (y1 - ay) / 2) if c else 0.0
        pts = [(x0 + c, y0), (x1, y0), (x1, ay - c), (x1 - c, ay), (lx + ci, ay), (lx, ay + ci), (lx, y1 - c),
               (lx - c, y1), (x0, y1), (x0, y0 + c)]
    elif corner == "br":
        ay, lx = y1 - arm, x1 - leg  # arm top, leg left edge
        ci = min(c, (lx - x0) / 2, (ay - y0) / 2) if c else 0.0
        pts = [(lx + c, y0), (x1, y0), (x1, y1 - c), (x1 - c, y1), (x0, y1), (x0, ay + c), (x0 + c, ay),
               (lx - ci, ay), (lx, ay - ci), (lx, y0 + c)]
    else:
        raise ValueError("corner must be 'tl' or 'br'")
    out: list[QPointF] = []
    for x, y in pts:  # drop zero-length edges (a zero cut)
        q = QPointF(x, y)
        if not out or (abs(out[-1].x() - x) > 1e-6 or abs(out[-1].y() - y) > 1e-6):
            out.append(q)
    if len(out) > 1 and abs(out[0].x() - out[-1].x()) < 1e-6 and abs(out[0].y() - out[-1].y()) < 1e-6:
        out.pop()
    return out


def rim_width(rect: QRectF) -> float:
    """The glass rim's band: full width on panels, thinner on bars and small parts (Rafe's re-judge: check the
    rim's cost at small sizes)."""
    return float(TOKENS["rim.width"] if min(rect.width(), rect.height()) >= 96 else TOKENS["rim.width.small"])


def _edges(path: QPainterPath) -> list[tuple[QPointF, QPointF]]:
    pts = [path.elementAt(i) for i in range(path.elementCount())]
    pts = [QPointF(e.x, e.y) for e in pts]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    return [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]


def glass_rim(p: QPainter, rect: QRectF, cut: float, focused: bool = False, shape: list[QPointF] | None = None,
              band: float | None = None) -> None:
    """The glass rim (bible "Material"): from the outside in, a bright outer line, a dark line, a pale band and
    a thin inner line. Straight edges catch light on the top and left; the two chamfers are cut-glass facets,
    bright at the top left and in shade at the bottom right. Never steel, never cyan.

    The outline is chamfer_path(rect, cut), or the polygon ``shape`` (an L); it runs clockwise on screen, so
    (-dy, dx) points into the glass."""
    path = chamfer_path(rect, cut) if shape is None else polygon_path(shape)
    cut = max(0.0, min(float(cut), rect.width() / 2, rect.height() / 2))
    band = rim_width(rect) if band is None else band
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setClipPath(path)
    # the pale band: a stroke twice the band wide, clipped to its inside half
    p.setPen(QPen(colour(str(TOKENS["rim.band"])), band * 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.MiterJoin))
    p.drawPath(path)
    p.setClipping(False)
    # the inner line, where the band meets the text bed; white on the focused panel (no glow, no cyan)
    p.setPen(QPen(colour(TOKENS["text.value"] if focused else TOKENS["rim.inner"]), 1.5 if focused else 1.25))
    p.drawPath(inset_path(rect, cut, band) if shape is None else polygon_path(inset_polygon(shape, band)))
    fw = float(TOKENS["facet.width"])
    span = QLinearGradient(rect.topLeft(), rect.bottomRight())  # light falls from the top left, smoothly
    span.setColorAt(0.0, colour(str(TOKENS["rim.outer"])))
    span.setColorAt(1.0, colour(str(TOKENS["rim.outer.shade"])))
    for a, b in _edges(path):
        dx, dy = b.x() - a.x(), b.y() - a.y()
        ln = max(1e-6, (dx * dx + dy * dy) ** 0.5)
        nx, ny = -dy / ln, dx / ln  # unit normal into the glass
        if abs(dx) > 1e-6 and abs(dy) > 1e-6:  # a chamfer: a facet of the same glass
            key = "facet.lit" if dy < 0 else "facet.shade"  # the top-left cut runs up and to the right
            n = QPointF(nx * fw, ny * fw)
            facet = QPainterPath(a)
            facet.lineTo(b)
            facet.lineTo(b + n)
            facet.lineTo(a + n)
            facet.closeSubpath()
            p.fillPath(facet, colour(TOKENS[key]))
            p.setPen(QPen(colour(TOKENS[key + ".edge"]), 1.2))
            p.drawLine(a, b)
            p.setPen(QPen(colour(TOKENS[key + ".inner"]), 1))
            p.drawLine(a + n, b + n)
            continue
        lit = (abs(dy) < 1e-6 and dx > 0) or (abs(dx) < 1e-6 and dy < 0)  # the top and left edges
        if lit:  # the bevel: the rounded lip of the glass, bright at the edge and gone half a band in
            depth = max(2.0, band * 0.6)
            g = QLinearGradient(a, a + QPointF(nx * depth, ny * depth))
            bev = colour(str(TOKENS["rim.bevel"]))
            clear = QColor(bev)
            clear.setAlphaF(0.0)
            g.setColorAt(0.0, bev)
            g.setColorAt(1.0, clear)
            lip = QPainterPath(a)
            lip.lineTo(b)
            lip.lineTo(b + QPointF(nx * depth, ny * depth))
            lip.lineTo(a + QPointF(nx * depth, ny * depth))
            lip.closeSubpath()
            p.save()
            p.setClipPath(path)
            p.fillPath(lip, QBrush(g))
            p.restore()
        p.setPen(QPen(QBrush(span), 1))
        p.drawLine(a, b)
        off = QPointF(nx * 1.5, ny * 1.5)  # the dark line just inside: the rim holds over a bright shot
        p.setPen(QPen(colour(str(TOKENS["rim.dark"])), 1))
        p.drawLine(a + off, b + off)
    # the glint: light running along the polished top and left edges from the top-left cut, fading out
    edges = _edges(path)
    if edges:
        start = edges[0][0]  # the outline starts where the top-left cut meets the top edge
        for d in (QPointF(1, 0), QPointF(0, 1)):
            run = min(180.0, (rect.width() if d.x() else rect.height()) * 0.45)
            a = start if d.x() else QPointF(rect.left(), rect.top() + cut)
            b = a + d * run
            g = QLinearGradient(a, b)
            on = colour(str(TOKENS["rim.glint"]))
            off = QColor(on)
            off.setAlphaF(0.0)
            g.setColorAt(0.0, on)
            g.setColorAt(1.0, off)
            p.setPen(QPen(QBrush(g), 1.2))
            p.drawLine(a + QPointF(0, 0.5) if d.x() else a + QPointF(0.5, 0), b + QPointF(0, 0.5) if d.x() else b + QPointF(0.5, 0))
    p.restore()


def inset_path(rect: QRectF, cut: float, by: float) -> QPainterPath:
    """chamfer_path(rect, cut) moved inward by ``by`` px: the band's inner edge, the text bed's outline.
    A 45 degree cut moved in by d keeps its angle and shortens by d * (2 - sqrt 2)."""
    return chamfer_path(QRectF(rect).adjusted(by, by, -by, -by), max(0.0, cut - by * (2 - 2 ** 0.5)))


TINTS = {"chrome": "glass.chrome", "plate": "glass.plate", "drawer": "glass.drawer"}
FROST = {"chrome": "frost.chrome", "plate": "glass.plate", "drawer": "frost.drawer"}

BLUR_SCALE = 16  # the backdrop is kept at 1/16 of the shot: blurred by the downscale, smooth when drawn back up


class Backdrop(QObject):
    """A blurred, low-resolution copy of the shot that the glass panels show through themselves.

    It never reads the panels themselves (the GL grab holds only the 3D frame; the software viewport is drawn
    without its children), so the frost never feeds back into itself."""

    def __init__(self, source: QWidget, interval_ms: int = 160):
        super().__init__(source)
        self.source = source
        self.image: QImage | None = None
        self.enabled = True
        self.panels: list[QWidget] = []
        self._dirty = True
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._tick)
        self.gpu = pushes_frames(source)  # GPU viewport: it hands over each new frame itself (view_image.py)
        self._asked = False
        self.composed = bool(getattr(source, "composes_children", False))
        if self.composed:  # a Vulkan canvas draws its children's glass itself, with a live blur (vk/glass.py)
            source.glass_backdrop = self
            self._asked = True  # nothing to ask for: panels outside the canvas get the plain tint
        elif self.gpu:
            source.backdrop_sink = self.take  # no second render: copies come from frames already drawn
        else:
            source.installEventFilter(self)
            self._timer.start()

    def eventFilter(self, obj, e):  # software viewport: any repaint may change the shot
        if e.type() == QEvent.Type.Paint and not getattr(self, "_grabbing", False):
            self._dirty = True
        return False

    def mark(self) -> None:
        self._dirty = True

    def take(self, small: QImage) -> None:
        """A 1/16 frame from the GL viewport: soften it once more and show it in the panes."""
        if not self.enabled:
            return
        self.image = mute(self._soften(small))
        for p in self.panels:
            if p.isVisible():
                p.update()

    @staticmethod
    def _soften(small: QImage) -> QImage:
        half = small.scaled(max(2, small.width() // 2), max(2, small.height() // 2), Qt.AspectRatioMode.IgnoreAspectRatio,
                            Qt.TransformationMode.SmoothTransformation)
        return half.scaled(small.size(), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation).convertToFormat(
            QImage.Format_ARGB32_Premultiplied)

    def _tick(self) -> None:
        if self._dirty and self.enabled and any(p.isVisible() for p in self.panels):
            self._dirty = False
            self.capture()

    def capture(self) -> QImage | None:
        src = self.source
        w, h = src.width(), src.height()
        if w < 16 or h < 16 or not src.isVisible():
            return None
        self._grabbing = True  # software viewport only: drawn without its children (no feedback)
        try:
            pm = QPixmap(QSize(w, h))
            src.render(pm, QPoint(), QRegion(), QWidget.RenderFlag.DrawWindowBackground)
            img = pm.toImage()
        finally:
            self._grabbing = False
        if img.isNull():
            return None
        small = img.scaled(max(4, w // BLUR_SCALE), max(4, h // BLUR_SCALE), Qt.AspectRatioMode.IgnoreAspectRatio,
                           Qt.TransformationMode.SmoothTransformation)
        # a second smooth pass widens the blur so 1/16 pixels never read as blocks
        small = small.scaled(max(2, small.width() // 2), max(2, small.height() // 2), Qt.AspectRatioMode.IgnoreAspectRatio,
                             Qt.TransformationMode.SmoothTransformation).scaled(small.size(), Qt.AspectRatioMode.IgnoreAspectRatio,
                                                              Qt.TransformationMode.SmoothTransformation)
        self.image = mute(small.convertToFormat(QImage.Format_ARGB32_Premultiplied))
        for p in self.panels:
            if p.isVisible():
                p.update()
        return self.image

    def region(self, panel: QWidget) -> tuple[QImage, QRectF] | None:
        """The part of the blurred shot behind panel, as (image, source rect in image pixels)."""
        if self.image is None and self.gpu and not self._asked:  # no frame yet: ask the viewport for one
            self._asked = True
            QTimer.singleShot(0, self.source, self.source.update)
        if self.image is None or not self.enabled:
            return None
        top = self.source.mapFromGlobal(panel.mapToGlobal(QPoint(0, 0)))  # any panel, child of the shot or not
        sx = self.image.width() / max(1, self.source.width())
        sy = self.image.height() / max(1, self.source.height())
        return self.image, QRectF(top.x() * sx, top.y() * sy, panel.width() * sx, panel.height() * sy)


# While a Vulkan canvas captures its Qt children (vk/chrome.py), paint_glass records each piece of glass here
# (frame-picture pixels) instead of painting it: the GPU draws the glass under the captured picture.
GPU_GLASS: list[dict] | None = None

MUTE_SATURATION = 0.3  # how much colour the frost keeps of the shot behind it
MUTE_CEILING = 0.3  # the brightest channel the frost lets through (0..1)
MUTE_FLOOR_LIGHT = 0.55  # Light glass: the darkest channel it lets through, so pale glass stays pale over a dark sim


def light_glass() -> bool:
    """Stage wears the pale blue glass (Appearance: Light, owner 2026-12-14)."""
    from ..theme import THEME

    return THEME.get("name") == "stage" and THEME.get("appearance") == "light"


def mute(img: QImage) -> QImage:
    """Grey and dim the blurred shot so glass reads as one neutral material: a bright, saturated sim (blue
    water, fire) must not glow through drawers and Ctrl+K (judges r12: "blue glow smear")."""
    import numpy as np

    img = img.convertToFormat(QImage.Format_ARGB32_Premultiplied)
    w, h = img.width(), img.height()
    if w < 1 or h < 1:
        return img
    buf = np.frombuffer(img.constBits(), np.uint8, img.sizeInBytes()).reshape(h, img.bytesPerLine())
    px = buf[:, : w * 4].reshape(h, w, 4).astype(np.float32) / 255.0  # B, G, R, A (little-endian ARGB32)
    rgb = px[..., :3]
    grey = rgb @ np.array([0.0722, 0.7152, 0.2126], np.float32)  # luma weights in B, G, R order
    rgb = grey[..., None] + (rgb - grey[..., None]) * MUTE_SATURATION
    if light_glass():  # pale glass: lift the shot instead of dimming it
        rgb = MUTE_FLOOR_LIGHT + rgb * (1.0 - MUTE_FLOOR_LIGHT)
    else:
        peak = rgb.max(axis=2, keepdims=True)
        rgb = np.where(peak > MUTE_CEILING, rgb * (MUTE_CEILING / np.maximum(peak, 1e-6)), rgb)
    out = np.empty((h, w, 4), np.uint8)
    out[..., :3] = np.clip(np.minimum(rgb, px[..., 3:4]) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = buf[:, : w * 4].reshape(h, w, 4)[..., 3]
    res = QImage(out.tobytes(), w, h, w * 4, QImage.Format_ARGB32_Premultiplied)
    return res.copy()  # own the pixels (the bytes object above is temporary)


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(c: QColor) -> float:
    """WCAG relative luminance of a colour (alpha ignored)."""
    return 0.2126 * _lin(c.redF()) + 0.7152 * _lin(c.greenF()) + 0.0722 * _lin(c.blueF())


TEXT_BED_LUMINANCE = 0.12  # brightest glass a #e6eaf0 label still reads on at 4.5:1 (WCAG AA)
LIGHT_BED_LUMINANCE = 0.30  # dimmest pale glass the dark Light text (#0c1721) still reads on at 4.5:1, with room


def frost_alpha(img: QImage, src: QRectF, tint: QColor) -> float:
    """How thick the frost must be over this part of the shot: the token's alpha where the shot is dark, more
    where its brightest patch would push text under 4.5:1. Blending in sRGB darkens mid tones further than this
    linear estimate, so the answer errs on the readable side. A pale tint (Light glass, dark text) works the other
    way round: it thickens over the shot's darkest patch until the glass is light enough for dark text."""
    base = tint.alphaF()
    part = img.copy(src.toAlignedRect())
    if part.isNull() or part.width() < 1 or part.height() < 1:
        return base
    cells = part.scaled(4, 4, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    lums = [luminance(QColor(cells.pixel(x, y))) for x in range(cells.width()) for y in range(cells.height())]
    lt = luminance(tint)
    if lt > 0.5:  # pale glass
        dark = min(lums)
        if dark >= LIGHT_BED_LUMINANCE:
            return base
        need = (LIGHT_BED_LUMINANCE - dark) / max(1e-6, lt - dark)
        return min(0.97, max(base, need))
    bright = max(lums)
    if bright <= TEXT_BED_LUMINANCE:
        return base
    need = (bright - TEXT_BED_LUMINANCE) / max(1e-6, bright - lt)
    return min(0.94, max(base, need))


_OBSIDIAN_TILE: QImage | None = None


def obsidian_on() -> bool:
    """Dark glass is obsidian (owner 2026-12-20, bible section 3); Light glass and the plain theme are not."""
    return not light_glass() and bool(TOKENS.get("obsidian.glass", True))


def obsidian_tile() -> QImage:
    """The obsidian body's faint flow bands: a 512 px tile of stretched value noise, made once. Same recipe as
    glass.slang's obsidian(): bands run along x, brightness OBSIDIAN['band'] at most, so they read as depth."""
    global _OBSIDIAN_TILE
    if _OBSIDIAN_TILE is None:
        import numpy as np

        from ..glass_tokens import OBSIDIAN

        n = 512
        rng = np.random.default_rng(7)
        y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
        warp = 0.08 * np.sin(2 * np.pi * (x + rng.uniform()))
        v = 2 * np.pi * (2 * (y + warp))  # broad, gently bent flow bands along x (tileable: whole periods)
        bands = 0.7 * (0.5 + 0.5 * np.sin(v)) ** 2 + 0.3 * (0.5 + 0.5 * np.sin(3 * v + 1.3)) ** 4
        a = (bands * OBSIDIAN["band"] * 255.0 + 0.5).astype(np.uint8)
        out = np.zeros((n, n, 4), np.uint8)
        out[..., 0] = out[..., 1] = out[..., 2] = a  # premultiplied grey-white
        out[..., 3] = a
        _OBSIDIAN_TILE = QImage(out.tobytes(), n, n, n * 4, QImage.Format_ARGB32_Premultiplied).copy()
    return _OBSIDIAN_TILE


def paint_obsidian_body(p: QPainter, path: QPainterPath, r: QRectF,
                        behind: tuple[QImage, QRectF] | None = None) -> None:
    """Obsidian layers over the frost (software views; glass.slang draws the same on Vulkan): flow bands tiled in
    window space so neighbouring panels share them, one soft specular streak, top gloss and an inner shadow."""
    from ..glass_tokens import OBSIDIAN

    brush = QBrush(obsidian_tile())
    origin = p.deviceTransform().map(QPointF(0, 0))
    t = brush.transform()
    t.translate(-origin.x(), -origin.y())  # window space: the bands do not slide with each panel
    brush.setTransform(t)
    p.fillPath(path, brush)
    if behind is not None:  # a faint mirrored reflection of the shot on the polished face
        img, src = behind
        p.save()
        p.setClipPath(path)
        p.setOpacity(OBSIDIAN["reflect"])
        p.translate(0, r.top() * 2 + r.height())
        p.scale(1, -1)
        p.drawImage(r, img, src)
        p.restore()
    gloss = QLinearGradient(r.topLeft(), r.topLeft() + QPointF(0, min(60.0, r.height() * 0.4)))
    gloss.setColorAt(0.0, QColor(255, 255, 255, int(255 * OBSIDIAN["gloss"])))
    gloss.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.fillPath(path, QBrush(gloss))
    # one thin specular streak near the top, falling gently to the right (glass.slang's recipe)
    y0 = r.top() + min(r.height() * 0.07, 40.0)
    a, b = QPointF(r.left(), y0), QPointF(r.right(), y0 + r.width() * 0.05)
    n = QPointF(-(b.y() - a.y()), b.x() - a.x())
    ln = max(1e-6, (n.x() ** 2 + n.y() ** 2) ** 0.5)
    n = QPointF(n.x() / ln * 6.0, n.y() / ln * 6.0)
    streak = QLinearGradient(a - n, a + n)
    lit = QColor(255, 255, 255, int(255 * OBSIDIAN["streak"]))
    clear = QColor(255, 255, 255, 0)
    streak.setColorAt(0.0, clear)
    streak.setColorAt(0.5, lit)
    streak.setColorAt(1.0, clear)
    p.fillPath(path, QBrush(streak))
    p.save()
    p.setClipPath(path)
    p.setBrush(Qt.NoBrush)
    for i, w in enumerate((10.0, 6.0, 3.0)):  # the inner shadow: three soft strokes, darker at the edge
        p.setPen(QPen(QColor(0, 0, 0, int(255 * OBSIDIAN["shadow"] * (0.25 + 0.25 * i))), w))
        p.drawPath(path)
    p.restore()


def paint_latch(p: QPainter, path: QPainterPath, r: QRectF) -> None:
    """The face of whatever is on: steel, lighter at the top, with a lit edge (mockup v4)."""
    g = QLinearGradient(r.topLeft(), r.bottomLeft())
    g.setColorAt(0.0, colour(str(TOKENS["latch.top"])))
    g.setColorAt(1.0, colour(str(TOKENS["latch.fill"])))
    p.save()
    p.fillPath(path, QBrush(g))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(colour(str(TOKENS["latch.edge"])), 1.0))
    p.drawPath(path)
    p.restore()


def latch_square(p: QPainter, r: QRectF) -> None:
    """The amber latch square; on Light glass it carries a dark edge so it holds on the pale fill."""
    p.fillRect(r, colour(TOKENS["latch.mark"]))
    edge = colour(TOKENS["latch.mark.edge"])
    if edge.alpha() > 0:
        p.save()
        p.setPen(QPen(edge, 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r.adjusted(-0.5, -0.5, 0.5, 0.5))
        p.restore()


def paint_glass(
    p: QPainter,
    rect: QRectF,
    tier: str = "chrome",
    focused: bool = False,
    cut: float | None = None,
    trim: bool = False,
    behind: tuple[QImage, QRectF] | None = None,
    adapt: bool = True,
    bed: bool = True,
    shape: list[QPointF] | None = None,
    band: float | None = None,
) -> QPainterPath:
    """Paint one piece of Gamma glass into rect and return its outline (for clipping its contents).

    Layers, back to front: the blurred shot (or a plain tint when there is none), the frosted body, the text bed
    (about 88 %, inside the rim: every word and control sits on it), then the glass rim with its cut-glass
    chamfers. No grain, glow or haze (bible "No decoration").
    trim: ignored. Gamma has no cyan corner trim; the layout phase drops the argument.
    behind: (blurred shot, source rect) from Backdrop.region; None paints the plain-tint fallback.
    bed: False leaves the bed out (a surface whose rows lay their own beds).
    shape: a clockwise polygon (l_points) in place of the chamfered rect; band: the rim's width for it."""
    del trim
    if tier not in TINTS:
        raise ValueError(f"tier must be one of {tuple(TINTS)}")
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    c = float(TOKENS["chamfer"] if cut is None else cut)
    r = QRectF(rect).adjusted(0.5, 0.5, -0.5, -0.5)  # the outer line sits on whole pixels
    path = chamfer_path(r, c) if shape is None else polygon_path(shape)
    band = rim_width(r) if band is None else band
    if GPU_GLASS is not None:  # a Vulkan canvas draws this glass itself (vk/glass.py)
        poly = path.toFillPolygon(p.deviceTransform())
        pts = [(q.x(), q.y()) for q in poly]
        if len(pts) > 1 and pts[0] == pts[-1]:
            pts.pop()
        GPU_GLASS.append({"points": pts, "tier": tier, "focused": bool(focused), "bed": bool(bed), "adapt": bool(adapt),
                          "band": float(band)})
        p.restore()
        return path
    p.setClipPath(path)
    obs = False
    if behind is not None and tier != "plate":
        img, src = behind
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(QRectF(rect), img, src)
        obs = obsidian_on()
        if obs:  # obsidian: the refracted shot is darkened before the body goes on
            from ..glass_tokens import OBSIDIAN

            p.fillPath(path, QColor(0, 0, 0, int(255 * (1.0 - OBSIDIAN["dim"]))))
        tint = colour(TOKENS[FROST[tier]])
        if adapt:  # thin over a dark shot, thicker where the shot is bright
            tint.setAlphaF(frost_alpha(img, src, tint))
        p.fillPath(path, tint)
        body = QLinearGradient(r.topLeft(), r.bottomLeft())  # the frosted body: lighter at the top
        body.setColorAt(0.0, colour(str(TOKENS["glass.top"])))
        body.setColorAt(1.0, colour(str(TOKENS["glass.bottom"])))
        p.fillPath(path, QBrush(body))
    else:  # no blur to show (first frame, Reduce transparency, plate tier): a plain dark tint
        p.fillPath(path, colour(str(TOKENS["glass.fallback"])))
    p.setClipping(False)
    if bed:
        inner = inset_path(r, c, band + 1) if shape is None else polygon_path(inset_polygon(shape, band + 1))
        p.fillPath(inner, colour(str(TOKENS["glass.textbed"])))
    if behind is not None and tier != "plate" and obs:  # over the bed: obsidian's depth must show behind words
        paint_obsidian_body(p, path, r, behind)
    # the sheen: light caught on the glass from the top left, gone before the middle (no glow, no animation)
    reach = max(40.0, min(r.width(), r.height()) * 1.2)
    sheen = QLinearGradient(r.topLeft(), r.topLeft() + QPointF(reach, reach))
    lit = colour(str(TOKENS["glass.sheen"]))
    clear = QColor(lit)
    clear.setAlphaF(0.0)
    sheen.setColorAt(0.0, lit)
    sheen.setColorAt(0.55, clear)
    p.fillPath(path, QBrush(sheen))
    glass_rim(p, r, c, focused, shape, band)
    p.restore()
    return path


# Every event of every widget passes the two filters below, so they compare the type before anything else.
_PAINT, _SHOW, _RESIZE = QEvent.Type.Paint, QEvent.Type.Show, QEvent.Type.Resize


class AppFilter(QObject):
    """An event filter on the whole application that only cares about widgets being shown, resized or painted."""


@contextmanager
def filters_paused(app: QCoreApplication):
    """Take every ``AppFilter`` off ``app`` for the block. A new stylesheet sends about 25 events to each widget and
    none of them is one these filters act on: with them on, a theme switch took twice as long,
    and longer again for each window (issue 634)."""
    found = [f for w in QApplication.topLevelWidgets() for f in w.findChildren(AppFilter)]
    for f in found:
        app.removeEventFilter(f)
    try:
        yield
    finally:
        for f in found:
            app.installEventFilter(f)


class MenuChamfer(AppFilter):
    """Stage: every pop-up menu takes the panels' cut corners and glass rim, so menus, drawers
    and bars read as one material (judges, round 11: square flat menus looked like another app)."""

    CUT = 8.0
    CUT_ONE = 6  # glass_tokens.CUT_SMALL: under the Gamma style a menu has one cut, top left

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.on = True
        self._painting = False

    def eventFilter(self, obj, e):
        kind = e.type()
        if kind not in (_PAINT, _SHOW, _RESIZE) or not self.on or not isinstance(obj, QMenu):
            return False
        app = QApplication.instance()
        gamma = bool(app is not None and app.property("orrunfx_gamma"))
        c = int(self.CUT_ONE if gamma else self.CUT)
        if kind != _PAINT:
            w, h = obj.width(), obj.height()
            if w > 3 * c and h > 3 * c:
                pts = ([QPoint(c, 0), QPoint(w, 0), QPoint(w, h), QPoint(0, h), QPoint(0, c)] if gamma else
                       [QPoint(c, 0), QPoint(w, 0), QPoint(w, h - c), QPoint(w - c, h), QPoint(0, h), QPoint(0, c)])
                obj.setMask(QRegion(QPolygon(pts)))
        elif gamma:
            return False  # the Gamma style paints the menu's bed and rim itself: one top-left cut (owner)
        elif not self._painting:
            self._painting = True  # let the menu paint itself first, then lay the edge over it
            try:
                obj.event(e)
            finally:
                self._painting = False
            p = QPainter(obj)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = QRectF(obj.rect()).adjusted(0.7, 0.7, -0.7, -0.7)
            glass_rim(p, r, c)
            p.end()
            return True
        return False


class LatchMarks(AppFilter):
    """Stage: a button that the stylesheet paints (the timeline's Auto-cook, the Lens tabs, the start screen)
    latches and shows focus the same way as a StageButton, so "on" and "here" read one way everywhere (owner,
    2026-12-14). Checked: the stylesheet gives the latched grey, this adds the amber square in the top-left corner,
    clear of icon and words. Focused: a 2 px white outline with a 2 px amber ring inside it. StageButton paints its
    own and is skipped."""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.on = True
        self._painting = False

    def eventFilter(self, obj, e):
        if (e.type() != _PAINT or not self.on or self._painting or not isinstance(obj, QAbstractButton)
                or hasattr(obj, "kind")  # kind: a StageButton
                or obj.objectName() == "panelHeader"):  # a section's open/shut arrow is not a latch
            return False
        own_mark = isinstance(obj, (QCheckBox, QRadioButton))  # they draw their own tick or dot
        latched = obj.isCheckable() and obj.isChecked() and not own_mark
        focused = obj.hasFocus() and obj.focusPolicy() != Qt.FocusPolicy.NoFocus
        if not (latched or focused):
            return False
        self._painting = True  # the button paints itself first, then the square goes on top
        try:
            obj.event(e)
        finally:
            self._painting = False
        p = QPainter(obj)
        r = QRectF(obj.rect())
        if latched:
            m = float(TOKENS["latch.mark.size"]) - 2
            latch_square(p, QRectF(4, 4, m, m))
        if focused:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(colour(str(TOKENS["focus.outline"])), 2))
            p.drawRect(r.adjusted(1, 1, -1, -1))
            p.setPen(QPen(colour(str(TOKENS["focus.ring"])), 2))
            p.drawRect(r.adjusted(3, 3, -3, -3))
        p.end()
        return True
