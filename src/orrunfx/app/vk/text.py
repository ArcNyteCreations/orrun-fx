# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU text for Vulkan canvases: words in the view (Compare labels, Shader Check names, the field tool's tag) now,
the node editor's canvas next.

Glyphs come from the same font files and rasteriser as Qt's widgets: Qt shapes the text (``QTextLayout``: kerning,
fallback fonts, wrapping) and rasterises each glyph once at the exact device pixel size (hinted, as Qt draws it)
into an R8 atlas; the GPU then draws quads at whole device pixels. Text of ``SDF_MIN_PX`` and more, or rotated,
comes from a signed-distance atlas instead (glyphs made once at ``SDF_BASE_PX``), so it stays sharp at any size
and angle.

``TextPainter`` takes the few ``QPainter`` calls the view's labels use (setFont, setPen, setBrush, fillRect, drawRect,
drawText), so the same label code draws on either; ``GpuText.draw`` puts what it collected into a frame.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontInfo, QGlyphRun, QImage, QPainter, QPen, QRawFont, QTextLayout, QTextOption

SHADER = Path(__file__).with_name("shaders") / "text.slang"
QUAD_DTYPE = np.dtype([("origin_uv", "<f4", 4), ("axes", "<f4", 4), ("color", "<f4", 4), ("uv_size", "<f4", 2),
                       ("mode", "<i4"), ("sdf_scale", "<f4")])
ATLAS_PX = 1024  # glyph atlas page size (R8)
SDF_MIN_PX = 18  # larger (or rotated) text is drawn from the SDF atlas; smaller from hinted bitmaps
SDF_SPREAD = 6  # px of distance stored around an SDF glyph
SDF_BASE_PX = 48  # SDF glyphs are rasterised at this size, then scaled
PAD = 1  # px of empty atlas around each bitmap glyph


class Atlas:
    """An R8 atlas page with shelf packing; ``version`` changes whenever pixels were added."""

    def __init__(self, size: int = ATLAS_PX):
        self.size = size
        self.pixels = np.zeros((size, size), np.uint8)
        self.glyphs: dict = {}  # key -> (u, v, w, h, ox, oy)
        self._x = self._y = self._row = 0
        self.version = 0

    def add(self, key, img: np.ndarray, ox: float, oy: float):
        h, w = img.shape
        if self._x + w > self.size:
            self._x, self._y, self._row = 0, self._y + self._row, 0
        if self._y + h > self.size:  # full: start again (glyphs come back as they are drawn)
            self.pixels[:] = 0
            self.glyphs.clear()
            self._x = self._y = self._row = 0
        u, v = self._x, self._y
        self.pixels[v:v + h, u:u + w] = img
        self._x += w
        self._row = max(self._row, h)
        self.version += 1
        g = self.glyphs[key] = (u, v, w, h, ox, oy)
        return g


def _alpha(img: QImage) -> np.ndarray:
    w, h = img.width(), img.height()
    a = np.frombuffer(img.constBits(), np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine())
    return np.array(a[:, :w], copy=True)


def _raster(raw, glyph: int, pad: int) -> tuple[np.ndarray, float, float]:
    """One glyph as Qt rasterises it at this raw font's pixel size: (coverage, x and y of its box from the pen)."""
    br = raw.boundingRect(glyph)
    x0, y0 = int(np.floor(br.left())) - pad, int(np.floor(br.top())) - pad
    w = max(1, int(np.ceil(br.right())) + pad - x0)
    h = max(1, int(np.ceil(br.bottom())) + pad - y0)
    img = QImage(w, h, QImage.Format.Format_Alpha8)
    img.fill(0)
    run = QGlyphRun()
    run.setRawFont(raw)
    run.setGlyphIndexes([glyph])
    run.setPositions([QPointF(-x0, -y0)])
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.drawGlyphRun(QPointF(0, 0), run)
    p.end()
    return _alpha(img), float(x0), float(y0)


def _nearest(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Distance from every pixel centre to the nearest of ``pts`` (x, y), in px."""
    h, w = mask.shape
    gy, gx = np.mgrid[0:h, 0:w]
    flat = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    d = np.full(h * w, np.inf, np.float32)
    for i in range(0, len(pts), 256):
        q = pts[i:i + 256].astype(np.float32)
        d = np.minimum(d, np.sqrt(((flat[:, None, :] - q[None, :, :]) ** 2).sum(-1)).min(1))
    return d.reshape(h, w)


def _sdf(cov: np.ndarray, spread: int) -> np.ndarray:
    """A signed distance field (0.5 on the outline, ``spread`` px to 0 or 1) from a padded coverage mask: whole
    pixels from the nearest pixel across the outline, the anti-aliased edge pixels from their coverage."""
    inside = cov >= 128

    def ring(m):
        return m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))

    in_edge, out_edge = ring(inside), ring(~inside)
    if not in_edge.any() or not out_edge.any():
        return np.zeros_like(cov)
    d_out = _nearest(inside, np.stack(np.nonzero(out_edge)[::-1], 1))  # inside pixels: to the nearest outside one
    d_in = _nearest(inside, np.stack(np.nonzero(in_edge)[::-1], 1))
    s = np.where(inside, d_out - 0.5, 0.5 - d_in)
    part = (cov > 0) & (cov < 255)
    s = np.where(part & (np.abs(s) <= 1.0), cov / 255.0 - 0.5, s)
    return (np.clip(0.5 + s / (2.0 * spread), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _srgb(c) -> tuple[float, float, float, float]:
    c = QColor(c)
    return c.redF(), c.greenF(), c.blueF(), c.alphaF()


class TextPainter:
    """Collects text and flat rectangles from QPainter-style calls (logical px, scaled to device px by ``scale``)."""

    def __init__(self, scale: float = 1.0):
        self._scale = float(scale)
        self.font = QFont()
        self.pen = QColor("white")
        self.brush = None
        self.items: list[tuple] = []
        self.clip: QRectF | None = None  # device px
        self._kept: list = []

    # -- the QPainter subset -------------------------------------------------------------------------------------
    def scale(self, sx: float, sy: float | None = None) -> None:
        self._scale *= float(sx)

    def setRenderHint(self, *_a) -> None:  # noqa: N802
        pass

    def save(self) -> None:
        self._kept.append((self._scale, self.font, self.pen, self.brush, self.clip))

    def restore(self) -> None:
        self._scale, self.font, self.pen, self.brush, self.clip = self._kept.pop()

    def setClipRect(self, *r) -> None:  # noqa: N802
        """Rectangles and lines are cut at it; text that starts outside it is left out."""
        q, s = QRectF(*r), self._scale
        self.clip = QRectF(q.x() * s, q.y() * s, q.width() * s, q.height() * s)

    def setClipping(self, on: bool) -> None:  # noqa: N802
        if not on:
            self.clip = None

    def _outside(self, x: float, y: float) -> bool:
        return self.clip is not None and not self.clip.contains(QPointF(x * self._scale, y * self._scale))

    def setFont(self, f: QFont) -> None:  # noqa: N802
        self.font = QFont(f)

    def setPen(self, p) -> None:  # noqa: N802
        self.pen = p.color() if isinstance(p, QPen) else (QColor(0, 0, 0, 0) if p == Qt.PenStyle.NoPen else QColor(p))

    def setBrush(self, b) -> None:  # noqa: N802
        self.brush = None if b == Qt.BrushStyle.NoBrush else (b.color() if hasattr(b, "color") else QColor(b))

    def fillRect(self, r, c) -> None:  # noqa: N802
        s = self._scale
        r = QRectF(r)
        at = QRectF(r.x() * s, r.y() * s, r.width() * s, r.height() * s)
        if self.clip is not None:
            at = at.intersected(self.clip)
            if at.isEmpty():
                return
        self.items.append(("rect", at, _srgb(c)))

    def drawRect(self, r) -> None:  # noqa: N802
        r = QRectF(r)
        if self.brush is not None:
            self.fillRect(r, self.brush)
        if self.pen.alpha():
            for e in (QRectF(r.left(), r.top(), r.width(), 1), QRectF(r.left(), r.bottom() - 1, r.width(), 1),
                      QRectF(r.left(), r.top(), 1, r.height()), QRectF(r.right() - 1, r.top(), 1, r.height())):
                self.fillRect(e, self.pen)

    def line(self, x0: float, y0: float, x1: float, y1: float, colour, width: float = 1.0) -> None:
        """A straight line ``width`` logical px wide; level and upright ones sit on whole device pixels."""
        s = self._scale
        a, b = np.array([x0, y0]) * s, np.array([x1, y1]) * s
        if self.clip is not None:
            lo, hi = np.array([self.clip.left(), self.clip.top()]), np.array([self.clip.right(), self.clip.bottom()])
            t0, t1, go = 0.0, 1.0, b - a
            for i in (0, 1):
                if abs(go[i]) < 1e-9:
                    if not lo[i] <= a[i] <= hi[i]:
                        return
                    continue
                p, q = sorted(((lo[i] - a[i]) / go[i], (hi[i] - a[i]) / go[i]))
                t0, t1 = max(t0, p), min(t1, q)
            if t0 >= t1:
                return
            a, b = a + t0 * go, a + t1 * go
        w = max(1.0, round(width * s))
        d = b - a
        n = float(np.hypot(*d))
        if n < 1e-6:
            return
        if min(abs(d)) < 1e-3:
            a, b = np.round(a), np.round(b)
            d = b - a
        side = np.array([-d[1], d[0]]) / max(float(np.hypot(*d)), 1e-6) * w
        at = a - 0.5 * side if min(abs(d)) >= 1e-3 else a
        self.items.append(("line", at, d, side, _srgb(colour)))

    def drawText(self, *a) -> None:  # noqa: N802
        if len(a) == 3:
            rect, flags, text = QRectF(a[0]), a[1], a[2]
        elif len(a) == 6:
            rect, flags, text = QRectF(a[0], a[1], a[2], a[3]), a[4], a[5]
        else:
            raise TypeError("drawText(rect, flags, text) or drawText(x, y, w, h, flags, text)")
        if self._outside(max(rect.x(), 0.0), rect.y()):
            return
        self.items.append(("text", rect, int(flags), str(text), QFont(self.font), _srgb(self.pen), self._scale, 0.0))

    def drawTextRotated(self, origin: QPointF, angle_deg: float, text: str) -> None:  # noqa: N802
        """Text along a direction (SDF glyphs), its baseline starting at ``origin``."""
        if self._outside(origin.x(), origin.y()):
            return
        r = QRectF(origin.x(), origin.y(), 1e5, 1e5)
        self.items.append(("text", r, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop), str(text), QFont(self.font), _srgb(self.pen),
                           self._scale, float(angle_deg)))


class GpuText:
    """Draws a ``TextPainter``'s items into a frame (one per canvas, on its device)."""

    def __init__(self, device):
        import slangpy as spy

        self.spy = spy
        self.dev = device
        self.bitmaps = Atlas()
        self.sdf = Atlas()
        self._tex = {}
        self._pipes = {}
        self._keep = []
        self._smp = device.create_sampler(min_filter=spy.TextureFilteringMode.linear,
                                          mag_filter=spy.TextureFilteringMode.linear,
                                          address_u=spy.TextureAddressingMode.clamp_to_edge,
                                          address_v=spy.TextureAddressingMode.clamp_to_edge)

    # -- glyphs --------------------------------------------------------------------------------------------------
    @staticmethod
    def _key(raw, glyph: int) -> tuple:
        return raw.familyName(), raw.styleName(), round(raw.pixelSize(), 2), int(raw.weight()), int(glyph)

    def _bitmap(self, raw, glyph: int):
        k = self._key(raw, glyph)
        g = self.bitmaps.glyphs.get(k)
        if g is None:
            img, ox, oy = _raster(raw, glyph, PAD)
            g = self.bitmaps.add(k, img, ox, oy)
        return g

    def _sdf_glyph(self, raw, glyph: int):
        k = ("sdf", *self._key(raw, glyph)[:2], int(raw.weight()), int(glyph))
        g = self.sdf.glyphs.get(k)
        if g is None:
            r = QRawFont(raw)
            r.setPixelSize(SDF_BASE_PX)
            img, ox, oy = _raster(r, glyph, SDF_SPREAD)
            g = self.sdf.add(k, _sdf(img, SDF_SPREAD), ox, oy)
        return g

    # -- layout --------------------------------------------------------------------------------------------------
    @staticmethod
    def layout(rect: QRectF, flags: int, text: str, font: QFont, scale: float):
        """Glyph runs of ``text`` set in ``rect`` (logical px) at device scale: [(raw font, glyph, x, y)]."""
        f = QFont(font)
        f.setPixelSize(max(1, round(QFontInfo(font).pixelSize() * scale)))
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WrapMode.WordWrap if flags & Qt.TextFlag.TextWordWrap else QTextOption.WrapMode.NoWrap)
        lay = QTextLayout(text, f)
        lay.setTextOption(opt)
        width = rect.width() * scale
        lay.beginLayout()
        lines = []
        y = 0.0
        while True:
            line = lay.createLine()
            if not line.isValid():
                break
            line.setLineWidth(width)
            line.setPosition(QPointF(0.0, y))
            y += line.height()
            lines.append(line)
        lay.endLayout()
        x0, y0 = rect.x() * scale, rect.y() * scale
        if flags & Qt.AlignmentFlag.AlignVCenter:
            y0 += (rect.height() * scale - y) / 2
        elif flags & Qt.AlignmentFlag.AlignBottom:
            y0 += rect.height() * scale - y
        out = []
        for line in lines:
            dx = 0.0
            if flags & Qt.AlignmentFlag.AlignHCenter:
                dx = (width - line.naturalTextWidth()) / 2
            elif flags & Qt.AlignmentFlag.AlignRight:
                dx = width - line.naturalTextWidth()
            for run in line.glyphRuns():
                raw = run.rawFont()
                for g, pos in zip(run.glyphIndexes(), run.positions(), strict=True):
                    out.append((raw, g, x0 + dx + pos.x(), y0 + pos.y()))
        return out

    def quads(self, items) -> np.ndarray:
        out = []
        for it in items:
            if it[0] == "rect":
                r, c = it[1], it[2]
                out.append(((r.x(), r.y(), 0, 0), (r.width(), 0, 0, r.height()), c, (0, 0), 0, 1.0))
                continue
            if it[0] == "line":
                _, o, d, side, c = it
                out.append(((o[0], o[1], 0, 0), (d[0], d[1], side[0], side[1]), c, (0, 0), 0, 1.0))
                continue
            _, rect, flags, text, font, colour, scale, angle = it
            runs = self.layout(rect, flags, text, font, scale)
            if not runs:
                continue
            px = runs[0][0].pixelSize()
            use_sdf = angle != 0.0 or px >= SDF_MIN_PX
            if not use_sdf:
                for raw, g, x, y in runs:
                    u, v, w, h, ox, oy = self._bitmap(raw, g)
                    ex, ey = round(x) + ox, round(y) + oy  # whole device pixels: the hinted glyph as Qt draws it
                    out.append(((ex, ey, u, v), (w, 0, 0, h), colour, (w, h), 1, 1.0))
                continue
            a = np.radians(angle)
            ux, uy = np.cos(a), np.sin(a)
            bx, by = runs[0][2], runs[0][3]
            for raw, g, x, y in runs:
                u, v, w, h, ox, oy = self._sdf_glyph(raw, g)
                k = raw.pixelSize() / SDF_BASE_PX
                lx, ly = x - bx + ox * k, y - by + oy * k  # glyph box corner, unrotated, from the run start
                cx, cy = bx + lx * ux - ly * uy, by + lx * uy + ly * ux
                out.append(((cx, cy, u, v), (w * k * ux, w * k * uy, -h * k * uy, h * k * ux), colour, (w, h), 2, k))
        q = np.zeros(max(1, len(out)), QUAD_DTYPE)
        for i, (o, ax, c, uvs, mode, s) in enumerate(out):
            q[i] = (o, ax, c, uvs, mode, s)
        return q[: len(out)] if out else q[:0]

    def _texture(self, name: str, atlas: Atlas):
        spy = self.spy
        tex, ver = self._tex.get(name, (None, -1))
        if tex is None or ver != atlas.version:
            tex = self.dev.create_texture(format=spy.Format.r8_unorm, width=atlas.size, height=atlas.size,
                                          usage=spy.TextureUsage.shader_resource, data=atlas.pixels)
            self._tex[name] = (tex, atlas.version)
        return tex

    def _pipeline(self, fmt):
        pipe = self._pipes.get(fmt)
        if pipe is None:
            spy = self.spy
            blend = {"enable_blend": True, "color": {"src_factor": spy.BlendFactor.one,
                                                     "dst_factor": spy.BlendFactor.inv_src_alpha},
                     "alpha": {"src_factor": spy.BlendFactor.one, "dst_factor": spy.BlendFactor.inv_src_alpha}}
            pipe = self._pipes[fmt] = self.dev.create_render_pipeline(
                program=self.dev.load_program(str(SHADER), ["text_vs", "text_fs"]),
                input_layout=self.dev.create_input_layout(input_elements=[], vertex_streams=[]),
                primitive_topology=spy.PrimitiveTopology.triangle_list, targets=[{"format": fmt, **blend}],
                rasterizer={"cull_mode": spy.CullMode.none})
        return pipe

    def draw(self, enc, target, painter: TextPainter) -> int:
        """Draw what ``painter`` collected over ``target``; returns the quads drawn."""
        spy = self.spy
        self._keep.clear()
        q = self.quads(painter.items)
        if len(q) == 0:
            return 0
        buf = self.dev.create_buffer(element_count=len(q), struct_size=QUAD_DTYPE.itemsize, data=q.view(np.uint8),
                                     usage=spy.BufferUsage.shader_resource)
        self._keep.append(buf)
        w, h = target.width, target.height
        rp = enc.begin_render_pass({"color_attachments": [{"view": target.create_view({}), "load_op": spy.LoadOp.load,
                                                           "store_op": spy.StoreOp.store}]})
        cur = spy.ShaderCursor(rp.bind_pipeline(self._pipeline(target.format)))
        t = cur["T"]
        t["quads"] = buf
        t["bitmaps"] = self._texture("bitmaps", self.bitmaps)
        t["sdf"] = self._texture("sdf", self.sdf)
        t["smp"] = self._smp
        t["frame"] = spy.float2(w, h)
        t["spread"] = float(SDF_SPREAD)
        t["pad"] = 0.0
        rp.set_render_state({"viewports": [spy.Viewport({"x": 0.0, "y": 0.0, "width": float(w), "height": float(h),
                                                         "min_depth": 0.0, "max_depth": 1.0})],
                             "scissor_rects": [spy.ScissorRect({"min_x": 0, "min_y": 0, "max_x": w, "max_y": h})]})
        rp.draw({"vertex_count": 6 * len(q)})
        rp.end()
        return len(q)
