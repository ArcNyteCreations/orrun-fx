# SPDX-License-Identifier: GPL-3.0-or-later
"""Qt widgets over a Vulkan canvas, drawn in its frame (the Stage's glass Ls, drawers, hint line, rig and edit boxes).

A native window (the swapchain) hides every Qt widget stacked over it, so the canvas draws them itself:

- the widgets stay real Qt widgets, children of the canvas, at their real places: layouts, focus, keyboard, text
  input (a real line edit, so IME and the caret behave), tooltips, the UI tree (``dump_ui``) and screen readers all
  see them as before. The native window lets the mouse through (``WA_TransparentForMouseEvents``), so clicks reach
  them where they are;
- each one paints nothing on screen (``_Hide``, a graphics effect that draws nothing); when it repaints (a hover, a
  new value, a slide), the canvas looks at its picture again and asks for a frame if that changed;
- the native surface stays under all of them: Qt never repaints a widget stacked below it (it counts as covered), so
  a mode's drawing sent to the back with ``lower()`` would stop following the mouse;
- marked widgets are painted into a picture (``QWidget.render``) with their glass left out: ``stage.glass``
  records each glass shape (polygon, tier, focus, bed) instead of painting it, and ``glass.GlassCompositor`` draws
  the glass on the GPU (live blur, lit rim, text bed) under the picture. Unchanged widgets keep their textures.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPoint, QTimer
from PySide6.QtGui import QImage, QPainter, QRegion
from PySide6.QtWidgets import QGraphicsEffect, QWidget

from .glass import GlassLayer, GlassShape

if TYPE_CHECKING:
    from .surface import VkSurfaceWidget


_PLACED = (QEvent.Type.ZOrderChange, QEvent.Type.Move, QEvent.Type.Show, QEvent.Type.Hide)


class _Hide(QGraphicsEffect):
    """Draws nothing on screen; draws the widget only while the canvas captures it."""

    def __init__(self, layer: ChromeLayer, widget: QWidget):
        super().__init__(widget)
        self.layer = layer
        self.widget = widget
        self.capture = False

    def draw(self, painter) -> None:  # noqa: D401 - Qt override
        if self.capture:
            self.drawSource(painter)
        else:
            self.layer.mark(self.widget)


def ink_tiles(alpha: np.ndarray) -> np.ndarray:
    """The inked PICTURE_TILE tiles of a picture's alpha, merged into runs along each tile row: (n, 4) x0, y0,
    x1, y1 in its pixels."""
    from .glass import PICTURE_TILE as T

    h, w = alpha.shape
    th, tw = -(-h // T), -(-w // T)
    pad = np.zeros((th * T, tw * T), bool)
    pad[:h, :w] = alpha > 0
    occ = pad.reshape(th, T, tw, T).any(axis=(1, 3))
    runs = []
    for j in range(th):
        row = np.concatenate([[False], occ[j], [False]])
        d = np.diff(row.astype(np.int8))
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0], strict=True):
            runs.append((a * T, j * T, min(b * T, w), min((j + 1) * T, h)))
    return np.asarray(runs, np.float32).reshape(-1, 4)


class _Entry:
    __slots__ = ("dirty", "tex", "size", "shapes", "effect", "ink", "tiles", "digest", "fresh")

    def __init__(self, effect):
        self.dirty = True
        self.tex = None
        self.size = (0, 0)
        self.shapes: list[dict] = []
        self.effect = effect
        self.ink = (0, 0, 0, 0)  # the picture's inked box (px in the widget's picture)
        self.tiles = None  # (n, 4) inked runs of tiles inside that box (px from its corner)
        self.digest = b""  # the last captured picture's hash
        self.fresh = None  # a changed picture ``check`` just drew, for the next frame: (pixels, hash, shapes, dpr)


class ChromeLayer(QObject):
    """The Qt children of ``host`` (a ``VkSurfaceWidget``), drawn into its frames. ``skip`` widgets stay Qt's
    (the native surface itself)."""

    def __init__(self, host: VkSurfaceWidget, skip=()):
        super().__init__(host)
        self.host = host
        self.skip = set(skip)
        self.entries: dict[QWidget, _Entry] = {}
        self.painted: set = set()  # children Qt repainted since the last ``check``
        self.captures = 0
        host.installEventFilter(self)
        for c in host.children():
            self._adopt(c)

    # -- children ------------------------------------------------------------------------------------------------
    def _adopt(self, c) -> None:
        if not isinstance(c, QWidget) or c in self.skip or c in self.entries or c.isWindow():
            return
        if c.graphicsEffect() is not None:  # a widget with its own effect stays as it is (none today)
            return
        eff = _Hide(self, c)
        c.setGraphicsEffect(eff)
        self.entries[c] = _Entry(eff)
        c.installEventFilter(self)
        c.destroyed.connect(lambda *_a, w=c: self.entries.pop(w, None))

    def eventFilter(self, obj, e):  # noqa: N802
        t = e.type()
        if obj is self.host and t == QEvent.Type.ChildPolished:  # a new child, fully made
            self._adopt(e.child())
            self.host.request_frame()
        elif obj is self.host and t == QEvent.Type.ChildRemoved:  # moved elsewhere (or going): Qt paints it again
            c = e.child()
            en = self.entries.pop(c, None)
            if en is not None and isinstance(c, QWidget) and c.graphicsEffect() is en.effect:
                c.setGraphicsEffect(None)
                c.removeEventFilter(self)
            self.host.request_frame()
        elif t in _PLACED and obj in self.entries:  # the same picture, somewhere else
            if t == QEvent.Type.ZOrderChange:
                for s in self.skip:
                    s.lower()
            self.host.request_frame()
        return False

    def mark(self, w: QWidget) -> None:
        """Qt repainted ``w``: look at its picture once this paint pass is over. The canvas's own readback pass
        repaints every child, and a mode's overlay repaints after each frame to follow the camera, so a repaint
        alone says nothing changed."""
        if not self.painted:
            QTimer.singleShot(0, self, self.check)
        self.painted.add(w)

    def check(self) -> None:
        """Ask for a frame if the picture of a child that Qt repainted changed; an idle canvas asks for none."""
        painted, self.painted = self.painted, set()
        dpr = self.host.devicePixelRatioF()
        changed = False
        for w in painted:
            en = self.entries.get(w)
            if en is None or not w.isVisible():
                continue
            if not en.dirty:
                pic = self._picture(w, en, dpr)
                if pic[1] == en.digest:
                    continue
                en.fresh, en.dirty = (*pic, dpr), True
            else:
                en.fresh = None  # drawn again since: the frame takes the newest picture
            changed = True
        if changed:
            self.host.request_frame()

    def mark_all(self) -> None:
        for en in self.entries.values():
            en.dirty, en.fresh = True, None

    def composes(self, w: QWidget) -> bool:
        """True when ``w`` is drawn by the canvas (it or one of its parents is a composed child)."""
        cur: QWidget | None = w
        while cur is not None and cur is not self.host:
            if cur in self.entries:
                return True
            cur = cur.parentWidget()
        return False

    # -- pictures ------------------------------------------------------------------------------------------------
    def _picture(self, w: QWidget, en: _Entry, dpr: float) -> tuple[np.ndarray, bytes, list[dict]]:
        """``w`` and its children drawn as the canvas draws them (glass recorded, not painted): (h, w, 4) RGBA8
        premultiplied, its hash, the glass shapes."""
        import hashlib

        from ..stage import glass as SG

        pw, ph = max(1, round(w.width() * dpr)), max(1, round(w.height() * dpr))
        img = QImage(pw, ph, QImage.Format.Format_RGBA8888_Premultiplied)
        img.setDevicePixelRatio(dpr)
        img.fill(0)
        rec: list[dict] = []
        prev = SG.GPU_GLASS
        SG.GPU_GLASS = rec
        en.effect.capture = True
        try:
            p = QPainter(img)
            w.render(p, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)
            p.end()
        finally:
            en.effect.capture = False
            SG.GPU_GLASS = prev
        a = np.frombuffer(img.constBits(), np.uint8, count=img.sizeInBytes()).reshape(ph, img.bytesPerLine())
        a = np.array(a[:, :4 * pw], np.uint8, copy=True).reshape(ph, pw, 4)
        h = hashlib.sha1(a, usedforsecurity=False)  # the quickest of hashlib's: a 4K overlay is 33 MB
        h.update(repr(rec).encode())  # the glass too (a focus ring is a shape flag, not pixels)
        return a, h.digest(), rec

    def _capture(self, w: QWidget, en: _Entry, dpr: float, device) -> None:
        import slangpy as spy

        size = (max(1, round(w.height() * dpr)), max(1, round(w.width() * dpr)))
        fresh, en.fresh = en.fresh, None
        if fresh is not None and fresh[3] == dpr and fresh[0].shape[:2] == size:
            a, en.digest, rec = fresh[:3]
        else:
            a, en.digest, rec = self._picture(w, en, dpr)
        pw, ph = a.shape[1], a.shape[0]
        ink_r, ink_c = np.nonzero(a[..., 3].any(axis=1)), np.nonzero(a[..., 3].any(axis=0))
        en.tex, en.ink, en.tiles = None, (0, 0, 0, 0), None
        if len(ink_r[0]):  # only the inked part goes to the GPU (an L's picture is mostly empty box)
            y0, y1, x0, x1 = ink_r[0][0], ink_r[0][-1] + 1, ink_c[0][0], ink_c[0][-1] + 1
            a = a[y0:y1, x0:x1].copy()  # ascontiguousarray keeps the odd strides of a one-pixel strip, which slangpy refuses
            en.tex = device.create_texture(format=spy.Format.rgba8_unorm, width=x1 - x0, height=y1 - y0,
                                           usage=spy.TextureUsage.shader_resource, data=a)
            en.ink = (int(x0), int(y0), int(x1), int(y1))
            en.tiles = ink_tiles(a[..., 3])
        en.shapes = rec
        en.size = (pw, ph)
        en.dirty = False
        self.captures += 1

    def layers(self, device, dpr: float) -> list[GlassLayer]:
        """The visible composed children, back to front, as glass layers in frame pixels (re-captured if marked)."""
        out = []
        for c in self.host.children():
            if not isinstance(c, QWidget):
                continue
            en = self.entries.get(c)
            if en is None:
                self._adopt(c)
                en = self.entries.get(c)
            if en is None or not c.isVisible() or c.width() < 1 or c.height() < 1:
                continue
            size = (max(1, round(c.width() * dpr)), max(1, round(c.height() * dpr)))
            if en.dirty or en.size != size:
                self._capture(c, en, dpr, device)
            ox, oy = c.x() * dpr, c.y() * dpr
            shapes = [GlassShape(np.asarray(s["points"], np.float32) + (ox, oy), s["tier"], s["focused"], s["bed"],
                                 s["adapt"], s["band"], key=(id(c), i)) for i, s in enumerate(en.shapes)]
            x0, y0, x1, y1 = en.ink
            out.append(GlassLayer(shapes, en.tex, (ox + x0, oy + y0, ox + x1, oy + y1), tiles=en.tiles))
        return out

    def drop_textures(self) -> None:
        """The device was lost: every picture is captured again on the new one."""
        for en in self.entries.values():
            en.tex = en.fresh = None
            en.dirty = True
