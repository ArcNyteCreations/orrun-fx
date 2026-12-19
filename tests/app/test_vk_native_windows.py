# SPDX-License-Identifier: GPL-3.0-or-later
"""Only the swapchain's window is native over the Vulkan viewport (the black boxes, owner 2026-12-19).

Qt by default made every sibling of the swapchain's native window native too, so the Stage's Ls, drawers, palette and
hint each got a window of their own stacked over the swapchain. They paint nothing on screen (chrome.py draws them in
the frame), so on Windows those windows showed black boxes, or the start screen's picture. Here: the canvas's
children stay alien, and the start screen over a Vulkan viewport is a native window that sits above the swapchain.
The Windows half (real HWNDs, swapchain on the 4090) is in tests/app/vk_gate.py (``native_windows``)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QFrame, QWidget  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _canvas_with_children():
    from orrunfx.app.vk.surface import VkSurfaceWidget

    top = QWidget()
    top.resize(400, 300)
    vp = VkSurfaceWidget(top)
    vp.resize(400, 300)
    before = QFrame(vp)  # made before the swapchain's window exists
    top.show()
    QApplication.processEvents()
    return top, vp, before


def test_the_canvas_children_stay_alien(app):
    from orrunfx.app.vk.surface import stray_native_windows

    top, vp, before = _canvas_with_children()
    try:
        assert vp._native.winId()  # what the first frame does (_window_handle)
        after = QFrame(vp)  # made after it: a drawer, a toast, the Ctrl+K box
        after.show()
        QApplication.processEvents()
        assert not before.internalWinId() and not after.internalWinId()
        assert stray_native_windows(vp) == []
        assert vp._native.internalWinId()
    finally:
        top.close()
        top.deleteLater()


def test_stray_check_sees_a_native_sibling(app):
    """The check itself: a sibling made native (what Qt did before the fix) is reported."""
    from orrunfx.app.vk.surface import stray_native_windows

    top, vp, before = _canvas_with_children()
    try:
        vp._native.winId()
        before.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        assert stray_native_windows(vp) == [before]
    finally:
        top.close()
        top.deleteLater()


def test_stage_and_start_screen_over_the_vulkan_viewport(app):
    """The real window: Stage chrome, drawers and pop-overs alien; the start screen native, on top, and the only
    other native window."""
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    from orrunfx.app.main_window import MainWindow
    from orrunfx.app.vk.surface import stray_native_windows

    w = MainWindow(layout="stage")
    try:
        if not getattr(w.viewport, "composes_children", False):
            pytest.skip("the Vulkan viewport did not start")
        w.resize(1280, 800)
        w.show()
        QApplication.processEvents()
        vp = w.viewport
        assert vp._native.winId()
        w.toggle_drawer("Lens", True)
        w.open_palette()
        QApplication.processEvents()
        assert stray_native_windows(vp) == []
        scr = w.show_start_screen()
        QApplication.processEvents()
        assert scr.internalWinId(), "the start screen must be its own window over the swapchain"
        assert stray_native_windows(vp) == []
        assert not w.stage.main_l.internalWinId() and not w.palette.internalWinId()
    finally:
        w.close()


WIN_SCRIPT = textwrap.dedent("""
    import ctypes, sys
    from ctypes import wintypes
    from PySide6.QtWidgets import QApplication, QFrame, QWidget
    app = QApplication([])
    from orrunfx.app.vk.surface import VkSurfaceWidget
    top = QWidget(); top.resize(400, 300)
    vp = VkSurfaceWidget(top); vp.resize(400, 300)
    a = QFrame(vp); a.setGeometry(10, 10, 100, 40)
    top.show(); app.processEvents()
    vp._native.winId()
    b = QFrame(vp); b.setGeometry(10, 60, 100, 40); b.show(); app.processEvents()
    kids = []
    PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    ctypes.windll.user32.EnumChildWindows(int(top.winId()), PROC(lambda h, _l: kids.append(h) or True), 0)
    print("HWNDS", len(kids))
""")


@pytest.mark.skipif(sys.platform != "win32", reason="real Windows child windows")
def test_windows_has_only_the_canvas_and_swapchain_windows(tmp_path):
    """On the real Windows platform (not offscreen): the top window's child HWNDs are the canvas and the
    swapchain's window, nothing for the canvas's children."""
    env = dict(os.environ, QT_QPA_PLATFORM="windows")
    p = subprocess.run([sys.executable, "-c", WIN_SCRIPT], env=env, capture_output=True, text=True, timeout=120)
    line = next((s for s in p.stdout.splitlines() if s.startswith("HWNDS ")), None)
    if line is None and "platform plugin" in p.stderr:  # Qt could not open the windows platform (no desktop)
        pytest.skip(f"no Windows desktop for real windows here: {p.stderr[-400:]}")
    assert line is not None, f"exit {p.returncode}: {p.stderr[-2000:]}"
    assert int(line.split()[1]) == 2, p.stdout
