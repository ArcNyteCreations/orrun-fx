# SPDX-License-Identifier: GPL-3.0-or-later
"""A Vulkan swapchain in a Qt widget: the native child window every GPU-drawn canvas of the app sits in (the 3D
viewport now, the node editor's canvas next).

``VkSurfaceWidget`` owns no rendering: a subclass records its frame with ``encode_frame(enc, width, height)`` into
the process's render device (``orrunrender.slang.shared_device``: one device, many swapchains) and returns the RGBA8
texture to show. The widget then

- presents it: a native child window (``WA_NativeWindow``) with its own swapchain, recreated when the window id
  changes (a dock torn off), resized with the widget, sized in device pixels (HiDPI, a move to another monitor);
- makes pictures of it off screen: ``render_to_image(width, height)`` renders the same frame (overlays included) at
  any size with no window at all (thumbnails, playblast, agent screenshots, the glass stage's backdrop copies);
- rebuilds after a device loss (driver reset): the device is dropped, a new one made, and ``device_lost()`` asks the
  subclass to upload its GPU copies again (the CPU side owns the data).

Qt can't draw over a native window, so everything in the view is drawn in the Vulkan frame (overlays, glass, text).
Where no native surface can be made (the offscreen Qt platform in CI, a window system Vulkan can't present to), the
same frame is read back and painted by Qt: identical pixels, only slower (``present_mode`` says which).
"""

from __future__ import annotations

import sys
import time

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QWidget

BACKDROP_EVERY = 0.12  # s between the copies handed to the glass stage (as the GL viewport)
BACKDROP_SCALE = 16  # they are this many times smaller than the frame


def render_device():
    """The process's render device (SlangPy, Vulkan): (api, device)."""
    from orrunrender.slang import shared_device

    return shared_device("vulkan")


def image_from_rgba(a) -> QImage:
    """An (h, w, 4) uint8 RGBA array as a QImage that owns its pixels."""
    import numpy as np

    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    return QImage(a.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()


def _window_handle(widget):
    import slangpy as spy

    wid = int(widget.winId())
    if sys.platform == "win32":
        return spy.WindowHandle(hwnd=wid)
    if sys.platform.startswith("linux"):
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.platformName() != "xcb":
            raise RuntimeError(f"no Vulkan surface for the {QGuiApplication.platformName()!r} Qt platform")
        ni = QGuiApplication.instance().nativeInterface()
        display = int(ni.display()) if ni is not None and hasattr(ni, "display") else 0
        if not display:
            raise RuntimeError("no X11 display handle from Qt")
        return spy.WindowHandle(xdisplay=display, xwindow=wid)
    raise RuntimeError(f"no Vulkan surface on {sys.platform}")


class VkSurfaceWidget(QWidget):
    """Base of the app's Vulkan-drawn canvases. Subclasses implement ``encode_frame`` and may implement
    ``device_lost``; ``update()`` schedules a frame, ``wants_frames()`` True keeps frames coming (a converging
    still view, an animation)."""

    pushes_frames = True  # view_image.pushes_frames: this view hands frames to backdrop_sink itself

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_NativeWindow)
        self.setAttribute(Qt.WA_PaintOnScreen)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setAutoFillBackground(False)
        self.backdrop_sink = None
        self.present_mode = "none"  # "swapchain" or "readback" once a frame was shown
        self.surface_error: str | None = None
        self.frame_ms = 0.0
        self._api = self._dev = None
        self._surf = None
        self._surf_wid = None
        self._surf_size = (0, 0)
        self._backdrop_t = 0.0
        self._readback_img: QImage | None = None

    # -- the device ----------------------------------------------------------------------------------------------
    @property
    def device(self):
        if self._dev is None:
            self._api, self._dev = render_device()
        return self._dev

    def encode_frame(self, enc, width: int, height: int):  # pragma: no cover - subclasses
        """Record the frame at ``width`` x ``height`` device pixels into ``enc``; return its RGBA8 texture."""
        raise NotImplementedError

    def device_lost(self) -> None:
        """The device was lost and replaced: drop every GPU object made on the old one (re-made on the next frame)."""

    def wants_frames(self) -> bool:
        return False

    def frame_done(self, ms: float) -> None:
        """Called after each shown frame with its wall time (frame budgets)."""

    # -- Qt plumbing ---------------------------------------------------------------------------------------------
    def paintEngine(self):  # noqa: N802 - Qt name
        return None if self.present_mode != "readback" else super().paintEngine()

    def device_size(self) -> tuple[int, int]:
        r = self.devicePixelRatioF()
        return max(1, round(self.width() * r)), max(1, round(self.height() * r))

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self.update()

    def paintEvent(self, e):  # noqa: N802
        if not self.isVisible():
            return
        if self.present_mode == "readback" and self._readback_img is not None \
                and not e.rect().contains(self.rect()):
            # a child (a panel over the view) asked for part of it: the last frame, not a new one
            p = QPainter(self)
            p.drawImage(QRect(0, 0, self.width(), self.height()), self._readback_img)
            p.end()
            return
        try:
            self._show_frame()
        except Exception as exc:  # noqa: BLE001
            if not self._lost(exc):
                raise
            self._rebuild()
            self._show_frame()
        if self.wants_frames():
            self.update()

    def _lost(self, exc: Exception) -> bool:
        s = str(exc).lower()
        return "device" in s and ("lost" in s or "removed" in s or "hung" in s or "reset" in s)

    def _rebuild(self) -> None:
        from orrunrender.slang import drop_device

        self._surf = None
        if self._api is not None:
            drop_device(self._api)
        self._api = self._dev = None
        self.device_lost()

    def _ensure_surface(self, w: int, h: int) -> bool:
        if self.present_mode == "readback":
            return False
        import slangpy as spy

        wid = int(self.winId())
        if self._surf is None or self._surf_wid != wid:
            try:
                self._surf = self.device.create_surface(_window_handle(self))
                self._surf_wid = wid
                self._surf_size = (0, 0)
            except Exception as exc:  # noqa: BLE001 - no surface here: show the frames through Qt
                self.surface_error = f"{type(exc).__name__}: {exc}"
                self.present_mode = "readback"
                self.setAttribute(Qt.WA_PaintOnScreen, False)
                return False
        if self._surf_size != (w, h):
            self._surf.configure(width=w, height=h, vsync=True, format=spy.Format.rgba8_unorm)
            self._surf_size = (w, h)
        self.present_mode = "swapchain"
        return True

    def _show_frame(self) -> None:
        w, h = self.device_size()
        t0 = time.perf_counter()
        dev = self.device
        on_surface = self._ensure_surface(w, h)
        enc = dev.create_command_encoder()
        tex = self.encode_frame(enc, w, h)
        if on_surface:
            img = self._surf.acquire_next_image()
            if img is None:  # minimised or mid-resize: try again with the next paint
                dev.submit_command_buffer(enc.finish())
                return
            enc.blit(img, tex)
            small = self._backdrop_encode(enc, tex)
            dev.submit_command_buffer(enc.finish())
            del img
            self._surf.present()
        else:
            small = self._backdrop_encode(enc, tex)
            dev.submit_command_buffer(enc.finish())
            dev.wait()
            self._readback_img = image_from_rgba(tex.to_numpy().reshape(h, w, 4))
            p = QPainter(self)
            p.drawImage(QRect(0, 0, self.width(), self.height()), self._readback_img)
            p.end()
        if small is not None:
            dev.wait()
            sw, sh = small.width, small.height
            self.backdrop_sink(image_from_rgba(small.to_numpy().reshape(sh, sw, 4)))
        self.frame_ms = (time.perf_counter() - t0) * 1e3
        self.frame_done(self.frame_ms)

    def _backdrop_encode(self, enc, tex):
        """A 1/16-size copy for the glass stage, at most every BACKDROP_EVERY s: one GPU blit, a tiny read back."""
        if self.backdrop_sink is None:
            return None
        now = time.monotonic()
        if now - self._backdrop_t < BACKDROP_EVERY:
            return None
        self._backdrop_t = now
        import slangpy as spy

        sw, sh = max(2, tex.width // BACKDROP_SCALE), max(2, tex.height // BACKDROP_SCALE)
        small = getattr(self, "_backdrop_tex", None)
        if small is None or (small.width, small.height) != (sw, sh):
            small = self._backdrop_tex = self.device.create_texture(
                format=spy.Format.rgba8_unorm, width=sw, height=sh,
                usage=spy.TextureUsage.render_target | spy.TextureUsage.shader_resource | spy.TextureUsage.copy_source
                | spy.TextureUsage.copy_destination)
        enc.blit(small, tex)
        return small

    # -- pictures --------------------------------------------------------------------------------------------------
    def render_to_image(self, width: int | None = None, height: int | None = None) -> QImage:
        """The frame as seen (overlays included), rendered off screen at the widget's device size or the size asked."""
        if width is None or height is None:
            width, height = self.device_size()
        w, h = max(1, int(width)), max(1, int(height))
        for attempt in range(2):
            try:
                dev = self.device
                enc = dev.create_command_encoder()
                tex = self.encode_frame(enc, w, h)
                dev.submit_command_buffer(enc.finish())
                dev.wait()
                img = image_from_rgba(tex.to_numpy().reshape(h, w, 4))
                break
            except Exception as exc:  # noqa: BLE001
                if attempt or not self._lost(exc):
                    raise
                self._rebuild()
        if (w, h) != self.device_size():
            self.update()  # the view's own size comes back with the next frame
        return img
