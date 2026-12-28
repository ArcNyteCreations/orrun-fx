# SPDX-License-Identifier: GPL-3.0-or-later
"""A Vulkan swapchain in a Qt widget: the native child window every GPU-drawn canvas of the app sits in (the 3D
viewport now, the node editor's canvas next).

``VkSurfaceWidget`` owns no rendering: a subclass records its frame with ``encode_frame(enc, width, height)`` into
the process's render device (``orrunrender.slang.shared_device``: one device, many swapchains) and returns the RGBA8
texture to show. The widget then

- presents it: a native child window (``_Native``, ``WA_NativeWindow``) with its own swapchain, recreated when the window id
  changes (a dock torn off), resized with the widget, sized in device pixels (HiDPI, a move to another monitor);
- makes pictures of it off screen: ``render_to_image(width, height)`` renders the same frame (overlays included) at
  any size with no window at all (thumbnails, playblast, agent screenshots, the glass stage's backdrop copies);
- rebuilds after a device loss (driver reset): the device is dropped, a new one made, and ``device_lost()`` asks the
  subclass to upload its GPU copies again (the CPU side owns the data).

Qt can't draw over a native window, so everything in the view is drawn in the Vulkan frame (overlays, glass, text):
the native window is a child under the canvas's other children, which stay real Qt widgets (input, focus, screen
readers) but are drawn by the GPU (``chrome.py``: their glass by ``glass.py``, their contents as pictures).
Where no native surface can be made (the offscreen Qt platform in CI, a window system Vulkan can't present to), the
same frame is read back and painted by Qt: identical pixels, only slower (``present_mode`` says which).
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QWidget

BACKDROP_EVERY = 0.12  # s between the copies handed to the glass stage (as the GL viewport)
BACKDROP_SCALE = 16  # they are this many times smaller than the frame
PACE_MS = 4  # while the last frame's GPU work is unfinished, the next frame waits this long and asks again
BEHIND_S = 0.3  # a picture out of date for less than this is on its way, not late


def _same(a, b) -> bool:
    """Whether two pictures are made from the very same things."""
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b if isinstance(a, (int, float)) else a is b


def render_device():
    """The process's render device (SlangPy, Vulkan): (api, device)."""
    from orrunrender.slang import shared_device

    return shared_device("vulkan")


def image_from_rgba(a) -> QImage:
    """An (h, w, 4) uint8 RGBA array as a QImage that owns its pixels."""
    import numpy as np

    a = np.ascontiguousarray(a)
    h, w = a.shape[:2]
    return QImage(a.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


def _window_handle(widget):
    import slangpy as spy

    from PySide6.QtGui import QGuiApplication

    if QGuiApplication.platformName() in ("offscreen", "minimal"):  # no real window (Windows too: its HWND is
        raise RuntimeError(f"no Vulkan surface for the {QGuiApplication.platformName()!r} Qt platform")  # fake)
    wid = int(widget.winId())
    if sys.platform == "win32":
        return spy.WindowHandle(hwnd=wid)
    if sys.platform.startswith("linux"):
        if QGuiApplication.platformName() != "xcb":
            raise RuntimeError(f"no Vulkan surface for the {QGuiApplication.platformName()!r} Qt platform")
        app = QGuiApplication.instance()
        ni = app.nativeInterface() if isinstance(app, QGuiApplication) else None
        get = getattr(ni, "display", None)
        display = int(get()) if callable(get) else 0
        if not display:
            raise RuntimeError("no X11 display handle from Qt")
        return spy.WindowHandle(xdisplay=display, xwindow=wid)
    raise RuntimeError(f"no Vulkan surface on {sys.platform}")


NATIVE_OVERLAY = "orrunfx_native_overlay"  # widget property: a native window over the canvas on purpose


def keep_siblings_alien() -> None:
    """Native windows only where we ask for them. By default Qt makes every sibling of a native widget native too
    (and every widget made after it), so each Qt child of the canvas (the Stage's Ls, drawers, palette, hint) became
    its own window stacked over the swapchain. Those children paint nothing on screen (chrome.py draws them in the
    frame), so on Windows each of their windows showed whatever the backing store held there: black boxes over the
    view, or the start screen's picture (owner, 2026-12-19). With this, only the native surface and its ancestors
    are native; the children stay alien and are drawn in the frame, and real clicks reach them through the surface
    (``_Native.nativeEvent``: HTTRANSPARENT)."""
    from PySide6.QtCore import QCoreApplication

    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_DontCreateNativeWidgetSiblings)


def stray_native_windows(canvas: QWidget) -> list[QWidget]:
    """Widgets in ``canvas``'s window that have a native window none of us asked for: not a window of their own,
    not a native surface (``vkNativeSurface``) or one of its ancestors, not marked ``NATIVE_OVERLAY``. Empty when the
    canvas's chrome can show (the regression check for the black boxes; the 4090 gate runs it on Windows)."""
    top = canvas.window()
    wanted: set = set()
    for s in top.findChildren(QWidget, "vkNativeSurface"):
        w: QWidget | None = s
        while w is not None:
            wanted.add(w)
            w = w.parentWidget()
    return [w for w in top.findChildren(QWidget) if w.internalWinId() and not w.isWindow() and w not in wanted
            and not w.property(NATIVE_OVERLAY)]


class _Native(QWidget):
    """The native child window the swapchain presents to. It sits under every other child of the canvas and lets
    the mouse through to them (they are drawn into the frame: chrome.py)."""

    def __init__(self, host):
        keep_siblings_alien()
        super().__init__(host)
        self.host = host
        self.setObjectName("vkNativeSurface")
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAutoFillBackground(False)

    def paintEngine(self):  # noqa: N802 - Qt name: the swapchain owns the window's pixels
        return None

    def nativeEvent(self, event_type, message):  # noqa: N802 - Qt name
        # WA_TransparentForMouseEvents only steers Qt's own widget lookup: Windows still sends real mouse input to
        # this child HWND, which covers the canvas. HTTRANSPARENT hands every hit test to the window below (the
        # top level), so real clicks reach the Qt children drawn over the frame (the view-mode strip, the HUD).
        if sys.platform == "win32" and bytes(event_type) == b"windows_generic_MSG":
            from ctypes import wintypes

            msg = wintypes.MSG.from_address(int(message))
            if msg.message == 0x0084:  # WM_NCHITTEST
                return True, -1  # HTTRANSPARENT
        return super().nativeEvent(event_type, message)

    def paintEvent(self, e):  # noqa: N802 - exposed (shown, uncovered, resized): a fresh frame
        self.host.request_frame()


class VkSurfaceWidget(QWidget):
    """Base of the app's Vulkan-drawn canvases. Subclasses implement ``encode_frame`` and may implement
    ``device_lost``; ``update()`` schedules a frame, ``wants_frames()`` True keeps frames coming (a converging
    still view, an animation). Qt children of the canvas are drawn into its frames (``chrome.ChromeLayer``)."""

    pushes_frames = True  # view_image.pushes_frames: this view hands frames to backdrop_sink itself
    composes_children = True  # its Qt children are drawn by the GPU (chrome.py); Backdrop and the palette read it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setAutoFillBackground(False)
        self.backdrop_sink: Callable[[QImage], None] | None = None
        self.glass_backdrop = None  # stage.glass.Backdrop: its ``enabled`` (Reduce transparency) turns the frost off
        self.present_mode = "none"  # "swapchain" or "readback" once a frame was shown
        self.surface_error: str | None = None
        self.frame_ms = 0.0
        self.glass_ms = 0.0
        self._api = self._dev = None
        self._surf: Any = None
        self._surf_wid = None
        self._surf_size = (0, 0)
        self._backdrop_t = 0.0
        self._readback_img: QImage | None = None
        self._pending = False
        self._on_screen: tuple | None = None  # what the last finished frame shows, and what the one being drawn will
        self._drawing: tuple | None = None
        self._behind_since: float | None = None
        # frame pacing: the last shown frame's submission; no new frame is recorded until it finished, so a slow or
        # shared GPU (another app's jobs, a long path-traced frame) never backs the queue up into a blocking
        # acquire/present on the window's thread (SlangPy holds Python's lock while it waits)
        self._inflight: int | None = None
        self.paced = 0  # frames put off because the GPU was still busy (tests, diagnostics)
        self._backdrop_wait: tuple | None = None  # (submission, small texture): read back once that frame is done
        self._own_paint = False
        self._native = _Native(self)
        self._native.lower()
        from .chrome import ChromeLayer

        self.chrome = ChromeLayer(self, skip=(self._native,))
        self._glass = None
        self._present = None
        self.timing = False  # True: GPU timestamps per frame, glass split off (gpu_ms: the 4090 gate's budgets);
        # "inline": one stamp pair around the whole frame as shipped (no split), for with/without-glass differences
        self.skip_glass = False  # timing runs only: the frame without its chrome (the baseline of that difference)
        self._timer = None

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

    def glass_light(self) -> tuple[float, float]:
        """Screen direction towards the key light, for the glass rims (a canvas with a scene light overrides it)."""
        from ..glass_tokens import LIGHT_DIR

        return LIGHT_DIR

    # -- frames ----------------------------------------------------------------------------------------------------
    def update(self, *args) -> None:  # noqa: D401 - Qt name: a new frame (the canvas itself is never Qt-painted)
        self.request_frame()

    def repaint(self, *args) -> None:
        self.request_frame()

    def request_frame(self) -> None:
        if not self._pending:
            self._pending = True
            QTimer.singleShot(0, self, self._frame_tick)

    def gpu_busy(self) -> bool:
        """The last shown frame's GPU work is still running (never waits)."""
        sid = self._inflight
        if sid is None or self._dev is None:
            return False
        try:
            done = bool(self._dev.is_submit_finished(sid))
        except Exception:  # noqa: BLE001 - a lost device: the next frame finds out and rebuilds
            done = True
        if done:
            self._inflight = None
        return not done

    def picture_of(self) -> tuple:
        """What a picture is made from, to tell whether the one on screen shows it."""
        return ()

    def behind(self) -> bool:
        """Whether what is on screen has been out of date for a moment: the status then can't say Ready."""
        if self._drawing is not None and not self.gpu_busy():
            self._on_screen, self._drawing = self._drawing, None
        now, seen = self.picture_of(), self._on_screen
        if seen is not None and _same(now, seen) or not self.isVisible():
            self._behind_since = None
            return False
        t = time.monotonic()
        self._behind_since = self._behind_since or t
        return t - self._behind_since > BEHIND_S

    def _frame_tick(self) -> None:
        self._pending = False
        if not self.isVisible() or self.width() < 1 or self.height() < 1:
            return
        self._backdrop_flush()
        if self.gpu_busy():
            self.paced += 1
            self._pending = True
            QTimer.singleShot(PACE_MS, self, self._frame_tick)
            return
        try:
            self._show_frame()
        except Exception as exc:  # noqa: BLE001
            if not self._lost(exc):
                raise
            self._rebuild()
            self._show_frame()
        if self.wants_frames():
            self.request_frame()

    def device_size(self) -> tuple[int, int]:
        r = self.devicePixelRatioF()
        return max(1, round(self.width() * r)), max(1, round(self.height() * r))

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self._native.setGeometry(0, 0, self.width(), self.height())
        self.request_frame()

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        self._native.setGeometry(0, 0, self.width(), self.height())
        self._native.lower()
        self.request_frame()

    def paintEvent(self, e):  # noqa: N802
        if self.present_mode == "readback" and self._readback_img is not None:  # no native window: Qt shows it
            p = QPainter(self)
            p.drawImage(QRect(0, 0, self.width(), self.height()), self._readback_img)
            p.end()
        if self._own_paint:  # the frame just read back: Qt paints the children over it in this same pass, and
            self._own_paint = False  # nothing in them changed (chrome.quiet until the pass is over)
            self.chrome.quiet = True
            QTimer.singleShot(0, self, self._unquiet)
        else:  # Qt repainted the canvas's area (shown, uncovered): a fresh frame
            self.request_frame()

    def _unquiet(self) -> None:
        self.chrome.quiet = False
        self.chrome.verify_quiet(self.devicePixelRatioF())

    def _lost(self, exc: Exception) -> bool:
        s = str(exc).lower()
        return "device" in s and ("lost" in s or "removed" in s or "hung" in s or "reset" in s)

    def _rebuild(self) -> None:
        from orrunrender.slang import drop_device

        self._surf = None
        self._last_scene = None
        self._glass = None
        self._present = None
        self._timer = None
        self._backdrop_tex = None
        self._inflight = None
        self._backdrop_wait = None
        self.chrome.drop_textures()
        if self._api is not None:
            drop_device(self._api)
        self._api = self._dev = None
        self.device_lost()

    def _ensure_surface(self, w: int, h: int) -> bool:
        if self.present_mode == "readback":
            return False
        import slangpy as spy

        wid = int(self._native.winId())
        if self._surf is None or self._surf_wid != wid:
            try:
                self._surf = self.device.create_surface(_window_handle(self._native))
                self._surf_wid = wid
                self._surf_size = (0, 0)
            except Exception as exc:  # noqa: BLE001 - no surface here: show the frames through Qt
                self.surface_error = f"{type(exc).__name__}: {exc}"
                self.present_mode = "readback"
                self._native.hide()  # the canvas paints the frames itself; its children paint in the same pass
                return False
        if self._surf_size != (w, h):
            self._surf.configure(width=w, height=h, vsync=True, format=spy.Format.rgba8_unorm)
            self._surf_size = (w, h)
        self.present_mode = "swapchain"
        return True

    def _compose_chrome(self, enc, tex):
        """The Qt children drawn over the frame (glass on the GPU, their pictures on top): a copy of ``tex``, so
        the canvas's own target (an accumulating render, a cached frame) is never drawn into."""
        import slangpy as spy

        from ..glass_tokens import LIGHT_DIR  # noqa: F401 - the default light
        from ..stage.glass import light_glass
        from .glass import GlassCompositor

        dpr = self.devicePixelRatioF()
        layers = self.chrome.layers(self.device, dpr)
        if not layers or self.skip_glass:
            return tex
        t0 = time.perf_counter()
        out = self._present
        if out is None or (out.width, out.height) != (tex.width, tex.height):
            U = spy.TextureUsage
            out = self._present = self.device.create_texture(
                format=spy.Format.rgba8_unorm, width=tex.width, height=tex.height,
                usage=U.render_target | U.shader_resource | U.unordered_access | U.copy_source | U.copy_destination)
        enc.blit(out, tex)
        if self._glass is None:
            self._glass = GlassCompositor(self.device)
        if self.timing and self._glass.stamps is None:
            self._glass.stamps = self.device.create_query_pool(type=spy.QueryType.timestamp, count=4)
        bd = self.glass_backdrop
        self._glass.compose(enc, out, layers, px=dpr, light=self.glass_light(),
                            frost=bd is None or bool(bd.enabled), light_glass=light_glass())
        self.glass_ms = (time.perf_counter() - t0) * 1e3
        return out

    def _show_frame(self) -> None:
        w, h = self.device_size()
        t0 = time.perf_counter()
        shows = self.picture_of()
        dev = self.device
        on_surface = self._ensure_surface(w, h)
        enc = dev.create_command_encoder()
        if self.timing:
            import slangpy as spy

            if self._timer is None:
                self._timer = dev.create_query_pool(type=spy.QueryType.timestamp, count=4)
            enc.write_timestamp(self._timer, 0)
        tex = self._last_scene = self.encode_frame(enc, w, h)
        small = self._backdrop_encode(enc, tex)  # the shot alone: no glass in the copies
        if self.timing is True:  # the scene finishes first, so the glass's time is its own (timing runs only)
            enc.write_timestamp(self._timer, 1)
            dev.submit_command_buffer(enc.finish())
            dev.wait()
            enc = dev.create_command_encoder()
            enc.write_timestamp(self._timer, 2)
        tex = self._compose_chrome(enc, tex)
        if self.timing:
            if self.timing == "inline":
                enc.write_timestamp(self._timer, 1)
                enc.write_timestamp(self._timer, 2)
            enc.write_timestamp(self._timer, 3)
        if on_surface:
            img = self._surf.acquire_next_image()
            if img is None:  # minimised or mid-resize: try again shortly
                dev.submit_command_buffer(enc.finish())
                QTimer.singleShot(16, self, self.request_frame)
                return
            enc.blit(img, tex)
            sid = dev.submit_command_buffer(enc.finish())
            del img
            self._surf.present()
            self._inflight = sid if isinstance(sid, int) else None
            if small is not None:  # read back once this frame is done (no wait here)
                self._backdrop_wait = (self._inflight, small)
                QTimer.singleShot(PACE_MS, self, self._backdrop_flush)
        else:
            dev.submit_command_buffer(enc.finish())
            dev.wait()
            self.finished = time.perf_counter()  # what follows is copies for a window without a surface of its own (timings)
            self._readback_img = image_from_rgba(tex.to_numpy().reshape(h, w, 4))
            self._own_paint = True
            QWidget.update(self)
            if small is not None:
                self._backdrop_wait = (None, small)
                self._backdrop_flush()
        self._drawing = shows
        self.frame_ms = (time.perf_counter() - t0) * 1e3
        self.frame_done(self.frame_ms)

    def bench_glass(self, n: int = 20, warm: int = 200, rounds: int = 3) -> float | None:
        """GPU ms of the chrome composed ``n`` times back to back over the last frame (timing runs only): the
        glass's cost with the GPU busy, as at a steady frame rate. Each round submits ``warm`` untimed composes then
        ``n`` timed ones, so the GPU leaves its idle clocks (a light view alone never ramps them: on the 4090 the
        same glass is 0.06 ms at working clocks and 1-2 ms at idle ones); the best round is returned, since the
        first after idle can still be ramping."""
        tex = getattr(self, "_last_scene", None)
        if tex is None:
            return None
        import slangpy as spy

        dev = self.device
        best = None
        for _ in range(rounds):
            pool = dev.create_query_pool(type=spy.QueryType.timestamp, count=2)
            enc = dev.create_command_encoder()
            for _ in range(warm):
                self._compose_chrome(enc, tex)
            enc.write_timestamp(pool, 0)
            for _ in range(n):
                self._compose_chrome(enc, tex)
            enc.write_timestamp(pool, 1)
            dev.submit_command_buffer(enc.finish())
            dev.wait()
            t0, t1 = pool.get_timestamp_results(0, 2)
            ms = (t1 - t0) * 1e3 / n
            best = ms if best is None else min(best, ms)
        return best

    def gpu_ms(self) -> tuple[float, float] | None:
        """(scene, glass) GPU milliseconds of the last shown frame (``timing`` on; waits for the device). With
        ``timing == "inline"`` the first is the whole frame and the second ~0."""
        if self._timer is None:
            return None
        self.device.wait()
        t0, t1, t2, t3 = self._timer.get_timestamp_results(0, 4)
        return (t1 - t0) * 1e3, (t3 - t2) * 1e3

    def _backdrop_flush(self) -> None:
        """Hand the waiting backdrop copy to the sink once its frame's GPU work is done (never waits; asks again
        shortly while it isn't)."""
        w = self._backdrop_wait
        if w is None:
            return
        sid, small = w
        if sid is not None and self._dev is not None:
            try:
                if not self._dev.is_submit_finished(sid):
                    QTimer.singleShot(PACE_MS, self, self._backdrop_flush)
                    return
            except Exception:  # noqa: BLE001 - a lost device: drop the copy
                self._backdrop_wait = None
                return
        self._backdrop_wait = None
        if self.backdrop_sink is not None:
            sw, sh = small.width, small.height
            self.backdrop_sink(image_from_rgba(small.to_numpy().reshape(sh, sw, 4)))

    def _backdrop_encode(self, enc, tex):
        """A 1/16-size copy for glass outside the canvas, at most every BACKDROP_EVERY s: one GPU blit, a tiny
        read back (``_backdrop_flush``, once the frame is done)."""
        if self.backdrop_sink is None or self._backdrop_wait is not None:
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
    def render_to_image(self, width: int | None = None, height: int | None = None, chrome: bool = False) -> QImage:
        """The frame as seen (the view's overlays included), rendered off screen at the widget's device size or the
        size asked. ``chrome`` adds the Qt children drawn over it (the Stage's glass), at the widget's own size only."""
        if width is None or height is None:
            width, height = self.device_size()
        w, h = max(1, int(width)), max(1, int(height))
        for attempt in range(2):
            try:
                dev = self.device
                enc = dev.create_command_encoder()
                tex = self.encode_frame(enc, w, h)
                if chrome and (w, h) == self.device_size():
                    tex = self._compose_chrome(enc, tex)
                dev.submit_command_buffer(enc.finish())
                dev.wait()
                img = image_from_rgba(tex.to_numpy().reshape(h, w, 4))
                break
            except Exception as exc:  # noqa: BLE001
                if attempt or not self._lost(exc):
                    raise
                self._rebuild()
        if (w, h) != self.device_size():
            self.request_frame()  # the view's own size comes back with the next frame
        return img
