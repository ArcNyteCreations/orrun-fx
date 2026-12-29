# SPDX-License-Identifier: GPL-3.0-or-later
"""Round two of modeling with a real mouse and keyboard in the real window, on a PC nobody is using (not collected by
pytest; vk-viewport.yml, script "modeling"; docs/plans/live-cutter.md).

On Windows the pointer moves over the screen and Windows itself delivers every press (SendInput's older calls), so
focus, hover, native child windows and the swapchain are all in the way as they are for a person. Elsewhere the same
steps run with Qt events, to try the script itself. Nothing is pressed unless this window has the foreground: when it
loses it, the run stops there and says so.

    python tests/app/modeling_clicks.py OUT_DIR [PART ...]   # MODELING_CLICKS {json}, a picture of each part in OUT_DIR
"""

from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

TOP = 0.02
SHIFT, CTRL = 0x10, 0x11
KEYS = {"space": 0x20, "enter": 0x0D, "esc": 0x1B, "tab": 0x09}


class LostWindow(RuntimeError):
    """Another window came to the front: pressing on would land there."""


def _watch(app):
    """What the app has seen of the mouse and keyboard: ``at`` (the pointer, on the screen) and ``keys`` (a count)."""
    from PySide6.QtCore import QEvent, QObject

    class Seen(QObject):
        at, keys = (-1e9, -1e9), 0

        def eventFilter(self, _obj, e) -> bool:  # noqa: N802 - Qt's name
            if e.type() == QEvent.Type.MouseMove:
                g = e.globalPosition()
                self.at = (g.x(), g.y())
            elif e.type() == QEvent.Type.KeyPress:
                self.keys += 1
            return False

    seen = Seen(app)
    app.installEventFilter(seen)
    return seen


class Hand:
    """The PC's own mouse and keyboard over the app window."""

    def __init__(self, app, win):
        self.app, self.win, self.vp = app, win, win.viewport
        self.real = sys.platform == "win32"
        self.at = (0, 0)
        self.held: set[int] = set()
        self.down = False
        self.seen = _watch(app)
        if self.real:
            import ctypes

            from vk_gate import _take_foreground

            self.u = ctypes.windll.user32
            desk = self.u.OpenInputDesktop(0, False, 0x0100)
            if not desk:
                raise LostWindow("the desktop is locked: real input is not possible")
            self.u.CloseDesktop(desk)
            self.u.SetProcessDPIAware()
            win.raise_()
            win.activateWindow()
            self.pump(0.3)
            if not _take_foreground(self.u, win, self.pump):
                raise LostWindow("the app window could not take the foreground")

    def pump(self, sec: float = 0.03) -> None:
        end = time.perf_counter() + sec
        while True:
            self.app.processEvents()
            if time.perf_counter() >= end:
                return
            time.sleep(0.001)

    def wait(self, cond, what: str, sec: float = 60.0) -> None:
        end = time.perf_counter() + sec
        while not cond():
            if time.perf_counter() > end:
                raise AssertionError(f"timed out waiting for {what}")
            self.pump(0.01)

    def idle(self) -> None:
        w = self.win
        self.wait(lambda: not (w.busy or w.pending or w.geo_jobs._busy), "the app to finish", 180)
        self.pump(0.05)

    def _mine(self) -> None:
        """Only this app's windows may get a press (its menus are windows of their own)."""
        import ctypes
        from ctypes import wintypes

        pid = wintypes.DWORD()
        self.u.GetWindowThreadProcessId(self.u.GetForegroundWindow(), ctypes.byref(pid))
        if pid.value != ctypes.windll.kernel32.GetCurrentProcessId():
            raise LostWindow("another window came to the front")

    # -- the mouse ---------------------------------------------------------------------------------------------------
    def px(self, p) -> tuple[float, float]:
        xy, _ = self.vp.camera.project(np.array([p], float), self.vp.width(), self.vp.height())
        return float(xy[0][0]), float(xy[0][1])

    def move(self, at, widget=None) -> None:
        """The pointer to ``at`` (pixels in the view, or in ``widget``)."""
        from PySide6.QtCore import QPoint

        w = widget or self.vp
        self.at, self.over = (float(at[0]), float(at[1])), w
        if self.real:
            g = w.mapToGlobal(QPoint(round(at[0]), round(at[1])))
            s = w.devicePixelRatioF()
            there = lambda: math.dist(self.seen.at, (g.x(), g.y())) <= 0.75  # noqa: E731 - a scaled screen rounds it
            if there():
                return
            origin = w.screen().geometry().topLeft()
            self.u.SetCursorPos(round(origin.x() + (g.x() - origin.x()) * s), round(origin.y() + (g.y() - origin.y()) * s))
        else:
            self._event("move")
        self.pump(0.015)
        if self.real:  # Windows hands a move over when the app next asks: what follows must not run ahead of it
            self.wait(there, f"the pointer's move to {g.x()}, {g.y()} (last seen at {self.seen.at})", 5)

    def _event(self, kind: str) -> None:
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        L, N = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        mods = Qt.KeyboardModifier.NoModifier
        if SHIFT in self.held:
            mods |= Qt.KeyboardModifier.ShiftModifier
        if CTRL in self.held:
            mods |= Qt.KeyboardModifier.ControlModifier
        t = {"move": QEvent.Type.MouseMove, "press": QEvent.Type.MouseButtonPress, "double": QEvent.Type.MouseButtonDblClick,
             "release": QEvent.Type.MouseButtonRelease}[kind]  # fmt: skip
        p = QPointF(*self.at)
        self.app.sendEvent(self.over, QMouseEvent(t, p, QPointF(self.over.mapToGlobal(p.toPoint())),
                                                  N if kind == "move" else L, L if self.down else N, mods))  # fmt: skip

    def press(self, double: bool = False) -> None:
        if self.real:
            self._mine()
            self.u.mouse_event(0x0002, 0, 0, 0, 0)
        self.down = True
        if not self.real:
            self._event("double" if double else "press")
        self.pump(0.03)

    def release(self) -> None:
        if self.real:
            self.u.mouse_event(0x0004, 0, 0, 0, 0)
        self.down = False
        if not self.real:
            self._event("release")
        self.pump(0.03)

    def click(self, at, widget=None) -> None:
        self.move(at, widget)
        self.pump(0.05)
        self.press()
        self.release()
        self.pump(0.55 if self.real else 0.0)  # two clicks in a row must not make a double-click

    def button(self, b) -> None:
        """A click on one of the app's own buttons."""
        assert b.isVisible() and b.isEnabled(), f"the {b.objectName() or b.text()} button is not there to click"
        self.click((b.width() / 2, b.height() / 2), b)

    def double(self, at) -> None:
        self.move(at)
        self.press()
        self.release()
        self.press(double=True)
        self.release()

    def drag(self, *pts, steps: int = 8, widget=None) -> None:
        self.move(pts[0], widget)
        self.press()
        for a, b in zip(pts, pts[1:], strict=False):
            for t in np.linspace(0, 1, steps + 1)[1:]:
                self.move(np.add(a, np.subtract(b, a) * float(t)), widget)
        self.release()

    # -- the keyboard ------------------------------------------------------------------------------------------------
    def key(self, k: str) -> None:
        code = KEYS.get(k) or ord(k)
        if self.real:
            self._mine()
            n = self.seen.keys
            self.u.keybd_event(code, self.u.MapVirtualKeyW(code, 0), 0, 0)
            self.u.keybd_event(code, self.u.MapVirtualKeyW(code, 0), 2, 0)
            self.wait(lambda: self.seen.keys > n, f"the {k} key to arrive", 5)
        else:
            from PySide6.QtCore import Qt
            from PySide6.QtTest import QTest

            named = {"space": Qt.Key.Key_Space, "enter": Qt.Key.Key_Return, "esc": Qt.Key.Key_Escape, "tab": Qt.Key.Key_Tab}
            mod = Qt.KeyboardModifier.ShiftModifier if SHIFT in self.held else Qt.KeyboardModifier.NoModifier
            QTest.keyClick(self.vp, named.get(k) or Qt.Key(code), mod)
        self.pump(0.06)

    def hold(self, code: int, on: bool) -> None:
        if self.real:
            if on:
                self._mine()
            self.u.keybd_event(code, self.u.MapVirtualKeyW(code, 0), 0 if on else 2, 0)
        (self.held.add if on else self.held.discard)(code)
        self.pump(0.03)

    def let_go(self) -> None:
        if self.down:
            self.release()
        for k in list(self.held):
            self.hold(k, False)


class Run:
    def __init__(self, app, win, out: Path):
        self.w, self.v, self.e, self.out = win, win.viewport, win.engine, out
        self.h = Hand(app, win)
        self.rows: dict[str, dict] = {}
        self.lost = ""
        self.said: list[str] = []
        plain = win.notice
        win.notice = lambda text, ms=5000: (self.said.append(text), plain(text, ms))[1]

    def part(self, name: str, fn) -> None:
        """One check: what it answers goes in the report; a failure is written down and the next one still runs."""
        if self.lost:
            self.rows[name] = {"ok": None, "why": self.lost}
            return
        t = time.perf_counter()
        self.said.clear()
        try:
            self.rows[name] = {"ok": True, **(fn() or {})}
        except LostWindow as e:
            self.lost = str(e)
            self.rows[name] = {"ok": None, "why": self.lost}
        except Exception as e:  # the report says which, with its line
            self.rows[name] = {"ok": False, "why": f"{type(e).__name__}: {e}"[:400], "said": self.said[-3:],
                               "line": traceback.extract_tb(e.__traceback__)[1].lineno
                               if len(traceback.extract_tb(e.__traceback__)) > 1 else 0}  # fmt: skip
        self.h.let_go()
        if not self.lost:
            self.w.cut_mode.cancel()  # one part's failure must not leave a live cutter to the next
        self.rows[name]["s"] = round(time.perf_counter() - t, 1)
        print(f"  {name}: {json.dumps(self.rows[name])}", flush=True)
        self.shot(name)

    def shot(self, name: str) -> None:
        from vk_gate import _log_shot

        # the Vulkan view presents to the screen itself, so a grab of the window has none of it
        draw = getattr(self.v, "render_to_image", None)
        img = draw(chrome=True) if draw is not None else self.w.grab().toImage()
        img.save(str(self.out / f"{name}.png"))
        if self.h.real:
            _log_shot(name, img)

    # -- setting up --------------------------------------------------------------------------------------------------
    def nodes(self) -> dict:
        return self.e.scene.graph["nodes"]

    def outlines(self) -> list[str]:
        return [k for k, n in self.nodes().items() if n["type"] == "field_outline"]

    def show(self, node: str, yaw: float, pitch: float, dist: float, target=(0.0, 0.0, 0.0)) -> None:
        self.w.send("set_node_flag", node=node, flag="display")
        self.h.idle()
        c = self.v.camera
        c.target, c.yaw, c.pitch, c.distance = list(target), yaw, pitch, dist
        self.v.update()
        self.h.wait(lambda: self.v.overlay_field is not None and self.v.overlay_field.node == node, f"{node} in the view")

    def d(self, *p) -> float:
        """The distance to the shown part at a point: positive outside it."""
        return float(self.e.field(self.e.scene.graph["display"]).distance(np.array([p], float))[0])

    def landed(self, n: int) -> None:
        self.h.wait(lambda: len(self.outlines()) == n, f"{n} cutters in the scene")
        self.h.idle()

    # -- the live cutter -----------------------------------------------------------------------------------------------
    def plate(self) -> None:
        self.w.edit_mode.set_mode("object")
        self.w.send("create_node", type="field_box", name="plate", params={"size": [0.4, 0.3, 0.04]})
        self.show("plate", 0.9, 0.9, 0.8)
        self.w.set_draw_cut(shape="box", mode="cut", depth=0.01)

    def draw_and_confirm(self) -> dict:
        h, cm = self.h, self.w.cut_mode
        h.drag(h.px((-0.16, -0.1, TOP)), h.px((-0.06, -0.02, TOP)))
        assert cm.cut is not None, "the drawn box is not live"
        x, y = h.px((-0.06, -0.02, TOP))
        h.move((x, y + 15))
        h.move((x, y + 30))
        deep = cm.cut.depth
        assert cm.cut.mode == "cut" and deep > 0.012, f"down the screen gave {cm.cut.mode} {deep:.4f}"
        h.key("B")
        h.move((x + 25, y + 30))
        corner = cm.cut.p["corner"]
        assert corner > 0, "B gives no corners"
        h.key("C")
        assert cm.cut.p["corner_style"] == "flat", "C does not make them flat"
        h.click((x + 25, y + 30))
        self.landed(1)
        off = self.d(-0.11, -0.06, TOP - deep)
        assert abs(off) < 1e-5, f"the floor is {off:.6f} m off"
        return {"depth_mm": round(1000 * deep, 2), "corner_mm": round(1000 * corner, 2)}

    def raise_a_box(self) -> dict:
        h, cm = self.h, self.w.cut_mode
        n = len(self.outlines())
        h.drag(h.px((0.04, 0.0, TOP)), h.px((0.14, 0.09, TOP)))
        x, y = h.px((0.14, 0.09, TOP))
        for up in (30, 60, 90, 120):
            h.move((x, y - up))
        assert cm.cut is not None and cm.cut.mode == "join", "pulled past the face it is no block"
        high = cm.cut.depth
        h.key("enter")
        self.landed(n + 1)
        off = self.d(0.09, 0.045, TOP + high)
        assert abs(off) < 1e-5, f"its top is {off:.6f} m off"
        return {"high_mm": round(1000 * high, 2)}

    def pull_back_up(self) -> dict:
        h, cm = self.h, self.w.cut_mode
        first, second = self.outlines()[:2]
        floor = self.e._live_cut(first).depth
        h.move(h.px((-0.11, -0.06, TOP - floor)))
        h.key("L")
        assert cm.cut is not None and cm.cut.cutter == first, f"L took {getattr(cm.cut, 'cutter', None)}, not {first}"
        h.key("L")
        assert cm.cut.cutter == second, "L again does not step back"
        h.key("esc")
        assert cm.cut is None, "Esc does not give up"
        h.move(h.px((-0.11, -0.06, TOP - floor)))
        h.key("L")
        x, y = h.at
        h.move((x, y + 12))
        now = cm.cut.depth
        assert abs(now - floor) > 1e-4, "the reopened cut does not follow the mouse"
        h.key("enter")
        h.wait(lambda: abs(self.e._live_cut(first).depth - now) < 1e-9, "the new depth")
        h.idle()
        return {"from_mm": round(1000 * floor, 2), "to_mm": round(1000 * now, 2)}

    def top_and_lift(self) -> dict:
        h, cm = self.h, self.w.cut_mode
        n = len(self.outlines())
        h.drag(h.px((-0.14, 0.05, TOP)), h.px((-0.05, 0.12, TOP)))
        x, y = h.px((-0.05, 0.12, TOP))
        low, deep = cm.cut.lift, cm.cut.depth
        h.key("O")
        h.move((x, y - 40))
        assert cm.cut.lift > low + 0.005 and cm.cut.depth == deep, "O does not raise the top alone"
        z = float(cm.cut.at[2])
        h.key("Z")
        h.move((x, y - 52))
        up = float(cm.cut.at[2]) - z
        assert up > 1e-3, "Z does not lift the cutter"
        h.key("enter")
        self.landed(n + 1)
        return {"top_mm": round(1000 * cm.last.lift, 2), "lifted_mm": round(1000 * up, 2)}

    def repeat_last(self) -> dict:
        h, cm = self.h, self.w.cut_mode
        n, last = len(self.outlines()), cm.last
        h.hold(CTRL, True)
        h.double(h.px((0.1, -0.09, TOP)))
        h.hold(CTRL, False)
        assert cm.cut is not None and cm.cut.cutter is None, "Ctrl+double-click brings nothing back"
        assert cm.cut.p["size"] == last.p["size"] and abs(cm.cut.depth - last.depth) < 1e-9, "it is another cut"
        h.key("space")
        self.landed(n + 1)
        return {}

    def cut_speed(self) -> dict:
        """How soon the real cut shows after the mouse moved, and the longest the window stood still meanwhile."""
        h, cm, v = self.h, self.w.cut_mode, self.v
        h.drag(h.px((0.0, -0.13, TOP)), h.px((0.05, -0.08, TOP)))
        assert cm.cut is not None
        x, y = h.px((0.05, -0.08, TOP))
        took, still = [], 0.0
        for i in range(16):
            was, deep, t = v.overlay_field, cm.cut.depth, time.perf_counter()
            h.move((x, y + 4 + 2 * i))
            assert cm.cut.depth != deep, "the mouse moved and the cut did not"
            last = time.perf_counter()
            still = max(still, last - t)
            while v.overlay_field is was and last - t < 5:
                h.app.processEvents()
                now = time.perf_counter()
                still, last = max(still, now - last), now
            took.append(1000 * (last - t))
        h.key("esc")
        return {"preview_ms": round(float(np.median(took)), 1), "worst_ms": round(max(took), 1),
                "stood_still_ms": round(1000 * still, 1)}  # fmt: skip

    def edit_bevel(self) -> dict:
        h, v = self.h, self.v
        self.w.send("create_node", type="field_box", name="rim", params={"size": [0.4, 0.3, 0.04], "corner_radius": 0.01})
        self.show("rim", 0.9, 0.9, 0.8)
        s = 0.01 * (1 - math.sqrt(0.5))
        x = 0.2 * float(np.sign(v.camera.eye()[0]))
        spot = (x - math.copysign(s, x), 0.0, TOP - s)
        h.wait(lambda: abs(v.overlay_field.field.distance(np.array([spot]))[0]) < 1e-6, "the rounded rim")
        self.w.set_field_tool("editbevel")
        px, py = h.px(spot)
        h.move((px, py))
        h.press()
        for up in (7, 14, 20):
            h.move((px, py - up))
        h.wait(lambda: v.field_label is not None and "every edge" in v.field_label[0], "the bevel's tag")
        h.key("C")
        h.release()
        p = self.nodes()["rim"]["params"]
        h.wait(lambda: self.nodes()["rim"]["params"].get("corner_style") == "flat", "the flat bevel")
        h.idle()
        p = self.nodes()["rim"]["params"]
        assert abs(p["corner_radius"] - 0.01) > 2e-4, "its width did not follow the drag"
        h.move((px, py))
        return {"width_mm": round(1000 * p["corner_radius"], 2)}

    # -- sculpting -----------------------------------------------------------------------------------------------------
    def strokes(self) -> list:
        n = self.nodes().get(self.w.sculpt_mode.layer or "")
        return json.loads(n["params"]["strokes"]) if n else []

    def radial_and_health(self) -> dict:
        h, w, box, sm = self.h, self.w, self.w.sculpt_panel, self.w.sculpt_mode
        w.set_tool("select")
        w.send("create_node", type="field_sphere", name="dome", params={"radius": 0.15})
        self.show("dome", 0.35, 0.87, 0.75)
        w.stage.mode_actions["sculpt"].trigger()  # (an open menu would hold this script)
        h.wait(lambda: w.edit_mode.mode == "sculpt" if hasattr(w.edit_mode, "mode") else sm.active, "Sculpt mode")
        h.idle()
        f = box.radial
        h.drag((f.width() * 0.05, f.height() / 2), (f.width() * 0.05 + 60, f.height() / 2), widget=f)
        h.wait(lambda: sm.radial > 1, "dragging Radial to change it", 5)
        dragged, copies = sm.radial, 6  # the drag can reach 64, which only makes the stroke slow
        sm.set_radial(copies)
        for axis in "xz":
            box.radial_axis.setCurrentIndex("xyz".index(axis))
            box.radial_axis.activated.emit("xyz".index(axis))
            assert sm.radial_axis == axis, "the axis list does nothing"
        h.button(box.group_buttons["Add"])
        h.button(box.brush_buttons["clay"])
        W, H = self.v.width(), self.v.height()
        h.drag((0.5 * W, 0.46 * H), (0.52 * W, 0.53 * H), (0.5 * W, 0.6 * H))
        h.wait(lambda: bool(self.strokes()), "the stroke", 120)
        h.idle()
        assert self.strokes()[-1].get("radial") == copies, "the stroke has no radial copies"
        h.button(box.health_btn)
        h.wait(lambda: sm.health is not None, "the health reading", 90)
        return {"dragged_to": dragged, "copies": copies, "health": sm.health_word()}

    def project_onto(self) -> dict:
        from PySide6.QtCore import QTimer

        h, w, box, sm = self.h, self.w, self.w.sculpt_panel, self.w.sculpt_mode
        sm.set_radial(1, "z")
        w.edit_mode.set_mode("object")
        w.send("create_node", type="field_box", name="tile", params={"size": [0.4, 0.4, 0.05]})
        w.send("create_node", type="field_sphere", name="button", params={"radius": 0.09, "center": [0.0, 0.0, -0.03]})
        self.show("tile", 0.52, 0.7, 0.85)
        w.stage.mode_actions["sculpt"].trigger()  # (an open menu would hold this script)
        h.idle()
        h.button(box.group_buttons["Shape"])
        h.button(box.brush_buttons["project"])
        b, menu, seen = box.onto_btn, box.onto_menu, []

        def pick():  # the open menu runs a loop of its own, so the choice is made from inside it
            if not menu.isVisible():
                return
            tick.stop()
            a = next((a for a in menu.actions() if a.text() == "button"), None)
            seen.append([a.text() for a in menu.actions()])
            if a is None:
                menu.close()
                return
            c = menu.actionGeometry(a).center()
            h.click((c.x(), c.y()), menu)

        tick = QTimer(menu, interval=200)
        tick.timeout.connect(pick)
        tick.start()
        h.click((b.width() / 2, b.height() / 2), b)
        h.wait(lambda: bool(seen), "a click to open the Project Onto menu", 20)
        h.pump(0.8)
        assert "button" in sm.onto, f"the menu ({seen}) did not pick the ball"
        sm.strength = 1.0
        W, H = self.v.width(), self.v.height()
        h.drag((0.44 * W, 0.48 * H), (0.56 * W, 0.48 * H))
        h.wait(lambda: bool(self.strokes()), "the stroke", 120)
        h.idle()
        raised = max(-self.d(x, y, 0.028) for x in np.linspace(-0.04, 0.04, 9) for y in np.linspace(-0.04, 0.04, 9))
        assert raised > 0, "the surface did not move onto the ball"
        return {"raised_mm": round(1000 * raised, 2)}

    # -- curves and retopo -----------------------------------------------------------------------------------------------
    def nurbs_curve(self) -> dict:
        h, w = self.h, self.w
        w.edit_mode.set_mode("object")
        w.send("create_node", type="field_sphere", name="ball", params={"radius": 0.15})
        self.show("ball", 0.0, 0.17, 0.75)
        w.stage.mode_actions["curve"].trigger()  # (an open menu would hold this script)
        h.idle()
        cm = w.curve_mode
        W, H = self.v.width(), self.v.height()
        for x, y in ((0.44, 0.58), (0.46, 0.44), (0.54, 0.42), (0.56, 0.56)):
            h.click((x * W, y * H))
            h.idle()
        assert len(cm.data["points"]) == 4, f"four clicks gave {len(cm.data['points'])} points"
        xy, _ = cm.project(cm.cos())
        h.click(xy[1])
        h.idle()
        assert list(cm.picked) == [1], f"a click on point 2 picked {cm.picked}"
        was = cm.data["points"][1]["handle"]
        h.key("V")
        h.idle()
        handle = cm.data["points"][1]["handle"]
        assert handle != was, "V does not change the handles"
        for _ in range(2):
            h.key("T")
            h.idle()
        cm = w.curve_mode
        assert cm.describe()["type"] == "nurbs", f"T T gave {cm.describe()}"
        xy, _ = cm.project(cm.cos())
        h.click(xy[1])
        h.idle()
        before = cm.data["points"][1].get("weight", 1.0)
        h.key("W")
        h.idle()
        after = cm.data["points"][1].get("weight", 1.0)
        assert after != before, "W does not change the weight"
        return {"handle": handle, "weight": after}

    def nurbs_surface(self) -> dict:
        h, w = self.h, self.w
        w.edit_mode.set_mode("object")
        w.send("nurbs_new", name="leaf", shape="sheet")
        h.idle()
        lo, hi = self.e.field("leaf").bounds()
        self.show("leaf", 0.35, 0.7, 2.6 * float(np.max(np.subtract(hi, lo))), (np.add(lo, hi) / 2).tolist())
        w.stage.mode_actions["curve"].trigger()  # (an open menu would hold this script)
        h.idle()
        cm = w.curve_mode
        xy, _ = cm.project(cm.cos())
        z = cm.cos()[:, 2].copy()
        h.drag(xy[5], (xy[5][0], xy[5][1] - 100))
        h.idle()
        gone = cm.cos()[:, 2] - z
        assert gone[5] > 1e-3 and np.abs(np.delete(gone, 5)).max() < 1e-6, f"the drag moved {np.round(gone, 4).tolist()}"
        return {"lifted_mm": round(1000 * float(gone[5]), 1)}

    def retopo_radial(self) -> dict:
        h, w = self.h, self.w
        w.edit_mode.set_mode("object")
        self.show("ball", 0.0, 0.0, 0.75)
        w.stage.mode_actions["retopo"].trigger()  # (an open menu would hold this script)
        h.idle()
        rm = w.retopo_mode
        W, H = self.v.width(), self.v.height()
        for x, y in ((0.45, 0.42), (0.5, 0.42), (0.5, 0.52), (0.45, 0.52)):
            h.click((x * W, y * H))
            h.pump(0.1)
        h.idle()
        one = self.e.geometry(rm.node).counts()["prim"]
        assert one == 1, f"four clicks gave {one} faces"
        h.key("O")
        h.idle()
        copies, round_z = self.e.geometry(rm.node).counts()["prim"], rm.describe()
        assert copies > one, "O makes no radial copies"
        h.hold(SHIFT, True)
        h.key("O")
        h.hold(SHIFT, False)
        h.idle()
        assert rm.describe() != round_z, "Shift+O changes nothing"
        return {"faces": copies, "after": str(rm.describe())[:200]}


PARTS = ("draw_and_confirm", "raise_a_box", "pull_back_up", "top_and_lift", "repeat_last", "cut_speed", "edit_bevel",
         "radial_and_health", "project_onto", "nurbs_curve", "nurbs_surface", "retopo_radial")  # fmt: skip


def main(out: Path, parts=PARTS) -> int:
    out.mkdir(parents=True, exist_ok=True)
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orrunfx.app.main_window import MainWindow

    win = MainWindow(layout="stage")
    win.show()
    win.resize(1600, 1000)
    win.move(40, 20)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.02)
    try:
        run = Run(app, win, out)
    except LostWindow as e:
        print("MODELING_CLICKS " + json.dumps({"ok": None, "why": str(e)}))
        return 1
    run.plate()
    for name in parts:
        run.part(name, getattr(run, name))
    rep = {"real_mouse": run.h.real, "viewport": type(win.viewport).__name__,
           "ok": all(r["ok"] for r in run.rows.values()), "parts": run.rows}  # fmt: skip
    print("MODELING_CLICKS " + json.dumps(rep), flush=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    win.hide()
    sys.stdout.flush()
    import os

    os._exit(0 if rep["ok"] else 1)  # jobs still cooking a view must not hold the PC


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "modeling-clicks"), sys.argv[2:] or PARTS))
