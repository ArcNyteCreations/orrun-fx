# SPDX-License-Identifier: GPL-3.0-or-later
"""The Vulkan viewport's gate on the local RTX 4090 (workflow vk-viewport.yml; not collected by pytest).

The real app window (Stage layout) with the viewport at 1920 x 1080 device pixels, on a real swapchain:

- present: the native surface presents (``present_mode == "swapchain"``);
- 1080p30: Rendered (Orrastra Render's Slang real-time path tracing of a field) under 33.3 ms of GPU per frame;
  Solid and Lit are reported;
- glass: the Stage's GPU glass (blur, probe, shapes, widget pictures) within ``glass_tokens.BUDGET_MS`` at working
  clocks, composed back to back in every view (the in-frame cost under Rendered is reported, not gated: issue 514);
- native windows: only the swapchain's window is native over the view (the Stage's children stay alien; the start
  screen is a window on top), checked on the real HWNDs (the black boxes, 2026-12-19);
- clicks: a real mouse click (Windows SendInput) on a view-mode button over the native window reaches the button
  (needs an unlocked interactive desktop on the runner; reported when there is none);
- the screen: a grab of the screen matches the off-screen picture (reported, not gated: a flip-model swapchain may
  not show in GDI grabs);
- pictures for the owner's review: Solid, Lit, Rendered with the Stage glass, and a 2x crop of the glass.

Prints ``VK_GATE {json}``; exits 1 when a gate fails.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path


def main(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app import glass_tokens as GT
    from orrunfx.app.main_window import MainWindow

    def pump(sec: float) -> None:
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            app.processEvents()
            time.sleep(0.001)

    win = MainWindow(layout="stage")
    win.resize(1920, 1080)
    win.show()
    pump(2.0)
    vp = win.viewport
    rep: dict = {"viewport": type(vp).__name__}
    if not hasattr(vp, "present_mode"):
        rep["error"] = "the Vulkan viewport did not start"
        print("VK_GATE " + json.dumps(rep))
        return 1
    dpr = vp.devicePixelRatioF()
    dw, dh = vp.device_size()
    win.resize(win.width() + round((1920 - dw) / dpr), win.height() + round((1080 - dh) / dpr))
    pump(1.0)
    rep["device_size"] = list(vp.device_size())
    rep["present_mode"] = vp.present_mode
    rep["surface_error"] = vp.surface_error
    vp.timing = True

    def frames(sec: float) -> dict:
        scene, glass, wall, stages = [], [], [], []
        end = time.perf_counter() + sec
        while time.perf_counter() < end:
            vp.request_frame()
            pump(0.0)
            app.processEvents()
            g = vp.gpu_ms()
            if g is not None:
                scene.append(g[0])
                glass.append(g[1])
                wall.append(vp.frame_ms)
                gl = getattr(vp, "_glass", None)
                if gl is not None and gl.stamps is not None:
                    stages.append(gl.stage_ms())
        med = (lambda v: round(statistics.median(v), 3) if v else None)
        return {"frames": len(scene), "scene_ms": med(scene), "glass_ms": med(glass), "wall_ms": med(wall),
                "scene_p95_ms": round(sorted(scene)[int(0.95 * (len(scene) - 1))], 3) if scene else None,
                "glass_stages": stages[len(stages) // 2] if stages else None}

    def _r(v: float | None) -> float | None:
        return None if v is None else round(v, 3)

    def inline(sec: float) -> float | None:
        """The glass's cost as shipped: whole frames (one submission, no split) with and without the chrome,
        alternating, difference of the medians."""
        vp.timing = "inline"
        on, off = [], []
        end = time.perf_counter() + sec
        i = 0
        while time.perf_counter() < end:
            vp.skip_glass = bool(i % 2)
            i += 1
            vp.request_frame()
            pump(0.0)
            app.processEvents()
            g = vp.gpu_ms()
            if g is not None and i > 2:
                (off if vp.skip_glass else on).append(g[0])
        vp.skip_glass = False
        vp.timing = True
        if len(on) < 3 or len(off) < 3:
            return None
        return round(statistics.median(on) - statistics.median(off), 3)

    def mode(k: str) -> None:  # through the leg's button, as a user does (the leg latches it)
        b = getattr(win.stage, "view_buttons", {}).get(k) if getattr(win, "stage", None) is not None else None
        if b is not None:
            b.click()
        else:
            vp.set_shading(k)
        pump(0.2)

    def shot(name: str) -> None:
        img = vp.render_to_image(chrome=True)
        img.save(str(out / f"{name}.png"))
        _log_shot(name, img)

    # Solid, empty stage
    mode("solid")
    rep["solid"] = frames(3.0)
    rep["solid"]["glass_inline_ms"] = inline(3.0)
    rep["solid"]["glass_warm_ms"] = _r(vp.bench_glass())
    shot("solid-stage")
    # Lit: the fluid tank
    from orrunfx.scene.presets import fluid_tank_gate

    vp.set_scene(fluid_tank_gate())
    mode("lit")
    pump(0.5)
    rep["lit"] = frames(3.0)
    rep["lit"]["glass_inline_ms"] = inline(3.0)
    rep["lit"]["glass_warm_ms"] = _r(vp.bench_glass())
    shot("lit-tank")
    # Rendered: a field (brick store) path traced in real time
    from orrunfx.app import field_store as GF
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", "hull", {"size": [1.2, 0.6, 0.4], "corner_radius": 0.02, "center": [0, 0, 0.5],
                                        "rotation": [0, 0, 15]})
    e.create_node("field_cylinder", "port", {"radius": 0.12, "height": 1.0, "rotation": [90, 0, 0],
                                             "center": [0, 0, 0.5]})
    e.create_node("field_boolean", "cut", {"mode": "subtract", "seam": "round", "radius": 0.02})
    e.connect("hull", "field", "cut", "a")
    e.connect("port", "field", "cut", "b")
    f = e.field("cut")
    vp.set_scene(None)
    if f is not None:
        vp.overlay_field = GF.live_field("cut", f, fine=True)
        vp.camera.target[:] = (0.0, 0.0, 0.5)
        vp.camera.distance = 2.4
        mode("solid")
        pump(0.5)
        shot("field-solid")
        if "rendered" in [b for b in getattr(win.stage, "view_buttons", {})]:
            vp.set_film_preview(False)  # the real-time frames are what's timed
            mode("rendered")
            pump(1.0)
            rep["rendered"] = frames(5.0)
            rep["rendered"]["glass_inline_ms"] = inline(5.0)
            rep["rendered"]["glass_warm_ms"] = _r(vp.bench_glass())
            shot("field-rendered")
            # the film preview: the still view refines into film mode's denoised picture (its own process)
            vp.set_film_preview(True)
            t0 = time.perf_counter()

            def refine(spp: int, budget: float) -> dict:
                info = None
                while time.perf_counter() - t0 < budget:
                    vp.request_frame()
                    pump(0.05)
                    app.processEvents()
                    info = getattr(getattr(vp, "_rendered", None), "info", None)
                    if info is not None and info.film_spp >= spp:
                        break
                sv = getattr(getattr(vp, "_rendered", None), "sv", None)
                film = getattr(sv, "film", None)
                return {"spp": getattr(info, "film_spp", 0), "s": round(time.perf_counter() - t0, 1),
                        "status": getattr(film, "status", "none"),
                        "worker": {k: round(v, 2) for k, v in getattr(film, "timings", {}).items()}}

            rep["film_preview"] = refine(8, 180.0)
            shot("field-film")
            # a later, cleaner step of the same preview for the owner's review (no gate on it)
            rep["film_preview"]["later"] = refine(64, float(rep["film_preview"]["s"]) + 90.0)
            shot("field-film-later")
            # a second start (a new worker, its shaders now in the shader cache): how soon the first picture comes
            vp.set_film_preview(False)
            pump(0.5)
            vp.set_film_preview(True)
            t0 = time.perf_counter()
            rep["film_preview"]["restart"] = refine(1, 120.0)
        else:
            rep["rendered"] = {"error": "Rendered not offered"}
    else:
        rep["rendered"] = {"error": "no field (character core missing)"}
    # the glass, close up (2x crop of the top-left L)
    img = vp.render_to_image(chrome=True)
    img.copy(0, 0, 640, 360).scaled(1280, 720).save(str(out / "glass-closeup-2x.png"))
    _log_shot("glass-closeup-2x", img.copy(0, 0, 640, 360).scaled(1280, 720))
    # only the swapchain's window is native: the Stage's children stay alien (drawn in the frame), the start screen
    # is a window on top (the black boxes, 2026-12-19)
    rep["native_windows"] = native_check(app, win, pump)
    # a real click through the native window
    mode("solid")
    pump(0.3)
    rep["click"] = click_test(app, win, pump)
    # the screen against the off-screen picture
    try:
        scr = vp.screen().grabWindow(0, *_global_rect(vp)).toImage()
        ref = vp.render_to_image(chrome=True)
        rep["screen_vs_offscreen_mean_abs"] = _diff(scr, ref)
        scr.save(str(out / "screen-grab.png"))
    except Exception as exc:  # noqa: BLE001
        rep["screen_vs_offscreen_mean_abs"] = f"{type(exc).__name__}: {exc}"
    vp.timing = False
    gates = _gates(rep, GT.BUDGET_MS)
    rep["gates"] = gates
    print("VK_GATE " + json.dumps(rep))
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    win.close()
    return 0 if all(gates.values()) else 1


def _global_rect(w) -> tuple[int, int, int, int]:
    from PySide6.QtCore import QPoint

    g = w.mapToGlobal(QPoint(0, 0))
    return g.x(), g.y(), w.width(), w.height()


def _diff(a, b) -> float:
    import numpy as np
    from PySide6.QtGui import QImage

    a = a.convertToFormat(QImage.Format_RGB888).scaled(b.width(), b.height())
    b = b.convertToFormat(QImage.Format_RGB888)

    def arr(i):
        x = np.frombuffer(i.constBits(), np.uint8).reshape(i.height(), i.bytesPerLine())
        return x[:, : i.width() * 3].astype(float)

    return round(float(np.abs(arr(a) - arr(b)).mean()), 2)


def _gates(rep: dict, budget_ms: float) -> dict:
    """The gate verdicts from a report. The glass budget is judged on the warm, back-to-back composes (best of 3
    after 200 untimed ones, in every view): the glass's own GPU work. The in-frame number (Rendered frames with and
    without the glass, difference of medians) stays in the report, with a warning when over budget, but doesn't
    gate: the PC's one 4090 also serves other jobs and the owner's own renders, and another process's work on the
    GPU lands in whole-frame times (1.2-2.4 ms seen while warm stayed 0.06 ms; issue 514)."""
    inline = rep.get("rendered", {}).get("glass_inline_ms")
    if inline is not None and inline > budget_ms:
        print(f"::warning::vk-viewport: glass in frame {inline} ms > {budget_ms} ms (whole-frame difference; "
              "another GPU job running alongside inflates it; warm composes gate the budget)")
    return {
        "swapchain": rep["present_mode"] == "swapchain",
        "rendered_1080p30": isinstance(rep.get("rendered"), dict) and (rep["rendered"].get("scene_ms") or 1e9) <= 33.3,
        "glass_budget": all(_le(rep[k].get("glass_warm_ms"), budget_ms)
                            for k in ("solid", "lit", "rendered") if "error" not in rep.get(k, {})),
        # a click that could not be sent (no foreground / no input desktop) is skipped with a warning, not failed:
        # that is the PC's desktop in use (issue 521), not the viewport. A click that was sent must reach the widget.
        "click_reaches_widget": rep["click"].get("ok") is True or _click_skipped(rep["click"]),
        "native_windows": rep.get("native_windows", {}).get("ok") is True,
        "film_preview_refines": "error" in rep.get("rendered", {"error": 1})
        or rep.get("film_preview", {}).get("spp", 0) >= 8,
    }


def _click_skipped(click: dict) -> bool:
    if click.get("ok") is None and click.get("why"):
        print(f"::warning::vk-viewport: real click SKIPPED, not tested: {click.get('why')} "
              f"(foreground: {click.get('foreground_is')})")
        return True
    return False


def _le(v, limit: float) -> bool:
    return v is not None and v <= limit


def _log_shot(name: str, img) -> None:
    """A half-size JPEG of a picture in the job log (VK_SHOT name base64): artifacts are not readable from every
    reviewer's network, the log is."""
    import base64

    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt

    small = img.scaledToWidth(max(1, img.width() // 2), Qt.TransformationMode.SmoothTransformation)
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    small.save(buf, "JPEG", 85)
    print(f"VK_SHOT {name} " + base64.b64encode(bytes(data.data())).decode(), flush=True)


def _fg_title(u) -> str:
    import ctypes

    h = u.GetForegroundWindow()
    buf = ctypes.create_unicode_buffer(256)
    u.GetWindowTextW(h, buf, 256)
    return f"{hex(h or 0)}:{buf.value}"


def _take_foreground(u, win, pump, tries: int = 6) -> bool:
    """Bring the app window to the foreground and check it got there. Windows only lets the foreground process
    move it, so each try uses the usual unlocks (ALT key tap, attach to the foreground thread's input, a TOPMOST
    toggle) before SetForegroundWindow; a window that still isn't foreground after the tries is reported, not faked."""
    import ctypes

    hwnd = int(win.winId())
    k = ctypes.windll.kernel32
    for i in range(tries):
        if u.GetForegroundWindow() == hwnd:
            return True
        u.ShowWindow(hwnd, 9)  # SW_RESTORE
        u.keybd_event(0x12, 0, 0, 0)  # ALT down/up lets SetForegroundWindow through the foreground lock
        u.keybd_event(0x12, 0, 2, 0)
        fg = u.GetForegroundWindow()
        t_fg = u.GetWindowThreadProcessId(fg, None) if fg else 0
        t_me = k.GetCurrentThreadId()
        attached = bool(t_fg and t_fg != t_me and u.AttachThreadInput(t_me, t_fg, True))
        try:
            u.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0003)  # HWND_TOPMOST, no move/size
            u.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x0003)  # back to NOTOPMOST, stays on top of the others
            u.BringWindowToTop(hwnd)
            u.SetForegroundWindow(hwnd)
        finally:
            if attached:
                u.AttachThreadInput(t_me, t_fg, False)
        pump(0.3 * (i + 1))
    return u.GetForegroundWindow() == hwnd


def native_check(app, win, pump) -> dict:
    """No native window over the swapchain but its own (Qt made the Stage's Ls, drawers and hint native, and they
    showed as black boxes on Windows); with the start screen open, it is the window under its card's centre."""
    from PySide6.QtWidgets import QWidget

    from orrunfx.app.vk.surface import stray_native_windows

    vp = win.viewport
    win.toggle_drawer("Lens", True)
    win.open_palette()
    pump(0.3)
    stray = [f"{type(w).__name__}:{w.objectName()}" for w in stray_native_windows(vp)]
    win.palette.hide()
    rep: dict = {"stray": stray, "child_hwnds": None, "start_screen_on_top": None}
    scr = win.show_start_screen()
    pump(0.5)
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        u = ctypes.windll.user32
        kids: list = []
        proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(lambda h, _l: kids.append(h) or True)
        u.EnumChildWindows(int(win.winId()), proc, 0)
        rep["child_hwnds"] = len(kids)
        u.SetProcessDPIAware()
        c = scr.card.mapToGlobal(scr.card.rect().center())
        dpr = scr.devicePixelRatioF()
        u.WindowFromPoint.restype = wintypes.HWND
        u.WindowFromPoint.argtypes = [wintypes.POINT]
        hit = u.WindowFromPoint(wintypes.POINT(round(c.x() * dpr), round(c.y() * dpr))) or 0
        ok_hits = {int(scr.winId())} | {int(w.winId()) for w in scr.findChildren(QWidget) if w.internalWinId()}
        rep["start_screen_on_top"] = hit in ok_hits
        if not rep["start_screen_on_top"]:  # name what is on top instead (Qt widget, else the window class)
            from PySide6.QtWidgets import QApplication

            owner = [f"{type(w).__name__}:{w.objectName()}" for w in QApplication.allWidgets()
                     if w.internalWinId() and int(w.internalWinId()) == int(hit or 0)]
            buf = ctypes.create_unicode_buffer(256)
            if hit:
                u.GetClassNameW(wintypes.HWND(hit), buf, 256)
            rep["on_top_instead"] = {"hwnd": int(hit or 0), "class": buf.value, "widget": owner}
    else:
        rep["start_screen_on_top"] = bool(scr.internalWinId())
    rep["stray_with_start_screen"] = [f"{type(w).__name__}:{w.objectName()}" for w in stray_native_windows(vp)]
    scr.hide()  # not close_screen(): that saves the "show at start" pref, and the gate must not change prefs
    win.toggle_drawer("Lens", False)
    pump(0.3)
    rep["ok"] = not stray and not rep["stray_with_start_screen"] and rep["start_screen_on_top"] is True
    return rep


def click_test(app, win, pump) -> dict:
    """Click the Wire view-mode button with the real mouse (SendInput): the viewport must switch to Wire."""
    if sys.platform != "win32":
        return {"ok": None, "why": "SendInput is Windows only"}
    import ctypes

    from PySide6.QtWidgets import QWidget

    u = ctypes.windll.user32
    desk = u.OpenInputDesktop(0, False, 0x0100)  # DESKTOP_SWITCHDESKTOP: fails on a locked or service desktop
    if not desk:
        return {"ok": None, "why": "no interactive input desktop (locked or service session): real input not possible"}
    u.CloseDesktop(desk)
    btn = win.stage.view_buttons.get("wire")
    if btn is None:
        return {"ok": False, "why": "no Wire button"}
    win.raise_()
    win.activateWindow()
    pump(0.3)
    u.SetProcessDPIAware()
    got = _take_foreground(u, win, pump)
    c = btn.mapToGlobal(btn.rect().center())
    dpr = btn.devicePixelRatioF()
    x, y = round(c.x() * dpr), round(c.y() * dpr)
    if not got:  # another window keeps the foreground (the PC's desktop in use): a click would land on it
        return {"ok": None, "skipped": True, "foreground": False, "foreground_is": _fg_title(u),
                "why": "app window could not take the foreground after retries (desktop in use): click not sent"}
    u.SetCursorPos(x, y)
    pump(0.1)
    u.mouse_event(0x0002, 0, 0, 0, 0)  # left down
    pump(0.05)
    u.mouse_event(0x0004, 0, 0, 0, 0)  # left up
    pump(0.5)
    fg = u.GetForegroundWindow() == int(win.winId())
    from ctypes import wintypes

    u.WindowFromPoint.restype = wintypes.HWND
    u.WindowFromPoint.argtypes = [wintypes.POINT]
    hit = u.WindowFromPoint(wintypes.POINT(x, y)) or 0
    native = win.viewport.findChild(QWidget, "vkNativeSurface")
    under = app.widgetAt(c)
    return {"ok": win.viewport.shading == "wire", "shading": win.viewport.shading, "at": [x, y], "foreground": fg,
            "screen": [u.GetSystemMetrics(0), u.GetSystemMetrics(1)], "dpr": dpr,
            "hit_hwnd": "top" if hit == int(win.winId()) else "native" if native and hit == int(native.winId())
            else hex(hit), "qt_under": type(under).__name__ + ":" + (under.objectName() if under else "")}


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "vk-gate-out")))
