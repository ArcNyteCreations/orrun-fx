# SPDX-License-Identifier: GPL-3.0-or-later
"""The live cutter and Edit Bevel in the 3D view (docs/plans/live-cutter.md). ``fields.live_cut`` holds the cutter and
its keys; this file gives it the mouse, shows the real cut while it moves, and confirms it as one undo step."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt

from ..fields import live_cut as LC
from ..fields.model import FieldError

HINT = ("Move: depth, up for a block  X cut/slice/inset  J join  B corners  Q floor  C round/flat  T wall  V copies  "
        "1 2 mirror  R turn  G move  Z raise  O top  Space: done")
SHIFT, CTRL, ALT = (Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.ControlModifier,
                    Qt.KeyboardModifier.AltModifier)  # fmt: skip
CLICK_PX = 4  # a hand that moved less than this has not set a depth yet


class CutMode(QObject):
    """The viewport's keys and mouse while a cutter is live, a Draw Cut drag runs, or Edit Bevel is on."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.cut: Any = None  # the LC.LiveCut while one is live
        self.paused = False
        self.moved = False  # the mouse has set something since the shape was drawn
        self.custom: list | None = None  # the custom shape: an outline taken from a cutter (Y)
        self.given = False  # it came with a depth: Space keeps it
        self.last: Any = None  # the last cut put in, to repeat (Ctrl+double-click)
        self.pos = (0.0, 0.0)  # the mouse, in the view's pixels
        self._anchor = (0.0, 0.0)
        self._mods = None
        self._swallow = False  # the release that belongs to a press we took
        self._part = None  # the view and the scene as they were before the cut went live
        self._scene: dict = {}
        self.view.installEventFilter(self)

    @property
    def view(self):
        return self.win.viewport

    # -- drawing the shape -----------------------------------------------------------------------------------------
    def drawn(self, fd: dict) -> dict:
        """What the Draw Cut drag has drawn so far (``gestures.draw_cut``). Alt: from the centre; Shift: square."""
        from ..fields import gestures as GS

        st, graph = self.win.field_tool_settings, self.win.engine.scene.graph
        f = fd.setdefault("field", self.view.overlay_field.field)
        if "frame" not in fd:
            fd["frame"] = GS.face_frame(f, graph, fd["origin"], fd["direction"])
        fr, shape = fd["frame"], st["shape"]
        pts = [np.asarray(q, float) for q in fd["points"]]
        if shape != "lasso" and len(pts) > 1:
            a, b = pts[0], pts[-1]
            if shape in ("box", "custom"):
                x, y = float((b - a) @ fr["x"]), float((b - a) @ fr["y"])
                if fd.get("square"):
                    s = max(abs(x), abs(y))
                    x, y = math.copysign(s, x), math.copysign(s, y)
                b = a + x * fr["x"] + y * fr["y"]
                if fd.get("centre"):
                    a = 2 * a - b
            pts = [a, b]
        return GS.draw_cut(f, graph, fd["origin"], fd["direction"], shape, [q.tolist() for q in pts],
                           st["cut_depth"], st["mode"], int(st["sides"]), st["grid"], 0.0, self.custom, fr)  # fmt: skip

    def begin(self, fd: dict) -> None:
        """The shape is drawn: it goes live."""
        st = self.win.field_tool_settings
        if st["shape"] != "lasso" and math.dist(fd["press"], fd.get("cursor", fd["press"])) < CLICK_PX:
            self.view.field_preview = self.view.field_label = None  # a click, not a drag: a hand is never quite still
            return
        try:
            got = self.drawn(fd)
        except FieldError as e:
            self.win.notice(str(e), 3000)
            self.view.field_preview = self.view.field_label = None
            return
        cut = LC.LiveCut.drawn(fd["node"], got, None, st["inset_width"])
        cut.p["corner"] = min(float(st["corner_radius"]), 0.5 * min(cut.p["size"][:2]))
        if st["bevel_mode"] == "chamfer":  # the bevel tools' choice of round or flat holds here too
            cut.p["corner_style"] = cut.p["cap_style"] = "flat"
        self.go_live(cut, fd.get("cursor", self.pos))

    def reopen(self) -> bool:
        """L: the cutter whose cut is under the mouse, else the picked one, else the last one put in, live again. L once
        more goes back to the one before it."""
        g = self.win.engine.scene.graph
        node = self.win.handle_target()
        if self.cut is not None:
            if self.cut.cutter is None or self.cut.state() != self._was:
                return True  # a new or a changed one: confirm or give it up first
            every = LC.cutters(g)
            name = every[(every.index(self.cut.cutter) + 1) % len(every)] if self.cut.cutter in every else ""
            self.cancel()
        else:
            name = self._under_mouse(g) or (node if node in g["nodes"] and g["nodes"][node]["type"] == "field_outline" else "")
        try:
            self.go_live(self.win.engine._live_cut(name), self.pos)
        except FieldError as e:
            self.win.notice(str(e), 3000)
        return True

    def _under_mouse(self, g: dict) -> str:
        """The drawn cutter that made the surface under the mouse ("" for none)."""
        from PySide6.QtCore import QPointF

        from ..fields import gestures as GS

        live = self.view.overlay_field
        if live is None or not self.view.rect().contains(int(self.pos[0]), int(self.pos[1])):
            return ""
        try:
            _, shape = GS.hit(live.field, *self.view._ray(QPointF(*self.pos)))
        except FieldError:
            return ""
        name = GS.node_of(g, shape)
        return name if name in LC.cutters(g) else ""

    def repeat(self, pos) -> bool:
        """Ctrl+double-click: the last cut once more, live, with its middle where the mouse is."""
        from PySide6.QtCore import QPointF

        from ..fields import gestures as GS

        live, last = self.view.overlay_field, self.last
        if last is None or live is None:
            self.win.notice("No cut to repeat yet: draw one first", 3000)
            return True
        try:
            fr = GS.face_frame(live.field, self.win.engine.scene.graph, *self.view._ray(QPointF(*pos)))
        except FieldError as e:
            self.win.notice(str(e), 3000)
            return True
        self.go_live(last.again(live.node, live.field, fr), pos)
        self.given = True  # Space puts it in as deep as the last one
        return True

    def take_shape(self) -> bool:
        """Y: a cutter's outline becomes the custom shape, stretched into the next box you draw."""
        g = self.win.engine.scene.graph
        node = self.win.handle_target()
        name = node if node in g["nodes"] and g["nodes"][node]["type"] == "field_outline" else LC.last_cutter(g)
        if self.cut is not None:
            p = self.cut.p
        elif name:
            p = {**LC.CT.DEFAULTS, **g["nodes"][name]["params"]}
        else:
            self.win.notice("No cutter to take a shape from yet: draw one first", 3000)
            return True
        self.custom = LC.unit_points(p)
        self.win.field_tool_settings["shape"] = self.view.field_draw_shape = "custom"
        self.win.notice("Custom shape taken: the next box you drag gets this outline", 3000)
        return True

    # -- live ------------------------------------------------------------------------------------------------------
    def go_live(self, cut: LC.LiveCut, pos) -> None:
        import copy

        self._part, self._scene = self.view.overlay_field, copy.deepcopy(self.win.engine.scene.graph)
        self.cut, self.paused, self.moved, self.pos = cut, False, False, tuple(pos)
        self.given, self._was = False, cut.state()
        self._regrab()
        self.show()
        self.win.notice(HINT, 15000)

    def _regrab(self) -> None:
        """What the mouse changes starts from here."""
        self.cut.grab(self.cut.drive)
        self._anchor, self._mods = self.pos, None

    def _pixels(self, p) -> np.ndarray:
        xy, _ = self.view.camera.project(np.asarray(p, float).reshape(1, 3), self.view.width(), self.view.height())
        return np.asarray(xy, float).reshape(-1)[:2]

    def _on_face(self, pos) -> np.ndarray | None:
        """Where the mouse is on the face's plane, as (x, y) metres in it."""
        from PySide6.QtCore import QPointF

        o, d = (np.asarray(v, float) for v in self.view._ray(QPointF(*pos)))
        n = self.cut.R[:, 2]
        den = float(d @ n)
        if abs(den) < 0.02:
            return None
        t = float((self.cut._from["at"] - o) @ n) / den
        return self.cut.R[:, :2].T @ (o + t * d) if t > 0 else None

    def _mouse(self, pos, mods) -> None:
        self.pos = pos
        if self.paused:
            return
        keys = (bool(mods & SHIFT), bool(mods & CTRL))
        if self._mods is not None and keys != self._mods:  # fine or whole numbers from here, with no jump
            self._regrab()
        self._mods = keys
        cut = self.cut
        go = np.subtract(pos, self._anchor)
        if not self.moved and np.hypot(*go) < CLICK_PX:
            return
        along, across = 0.0, (0.0, 0.0)
        if cut.drive in ("depth", "top", "raise"):
            # along the face's normal as it runs on screen; where it points at you, down is into the part
            at = cut._from["at"]
            unit = 2.0 * math.tan(0.5 * self.view.camera.fov) / max(1, self.view.height()) \
                * float(np.linalg.norm(self.view.camera.eye() - at))  # metres a pixel at the cutter  # fmt: skip
            step = 20.0 * unit
            run = (self._pixels(at + step * cut.R[:, 2]) - self._pixels(at)) / 20.0
            size = float(np.hypot(*run))
            out = float(go @ run) / size / max(size, 0.5) if size > 0.25 else -float(go[1])
            along = out * unit * (1.0 if cut.drive != "depth" or cut._from["mode"] in ("join", "make") else -1.0)
        else:
            a, b = self._on_face(self._anchor), self._on_face(pos)
            if a is None or b is None:
                return
            across = tuple(b - a)
        self.moved = True
        cut.drag(along, across, fine=keys[0], snap=keys[1])
        self.show()

    def show(self) -> None:
        """The outline, the tag and the real cut."""
        cut, v = self.cut, self.view
        v.field_preview = cut.outlines()
        more = "\nPaused (Tab)" if self.paused else "\nSpace: right through" if self._goes_through() else ""
        self.win._field_dims({"cursor": self.pos}, cut.text() + more)

        def change(g):
            out = cut.put(g)
            if cut.mode == "make" and cut.cutter is None:  # a loose part: shown standing on its face
                from ..fields.commands import _insert_after

                b = g.add_node("field_boolean", g.unique_id("live", numbered=True), {"mode": "union"})
                _insert_after(g, cut.node, b, "a")
                g.connect(out["outline"], "field", b, "b")

        self.win._preview_change(change, float(self.win.slider.value()))

    def key(self, letter: str) -> None:
        """One of the live cutter's letters."""
        if letter in "LY":
            self.reopen() if letter == "L" else self.take_shape()
            return
        try:
            if not self.cut.key(letter):
                return
        except FieldError as e:
            self.win.notice(str(e), 2500)
            return
        self._regrab()
        self.show()

    def pause(self) -> None:
        self.paused = not self.paused
        self._regrab()
        self.show()

    def _goes_through(self) -> bool:
        return not (self.moved or self.given) and self.cut.cutter is None and self.cut.mode in ("cut", "slice")

    def confirm(self, through: bool = False) -> None:
        """One undo step with what the view shows."""
        cut = self.last = self.cut
        self._end()
        st = self.win.field_tool_settings
        if cut.cutter is None:
            st["mode"] = cut.chosen
            if not through and cut.mode == cut.chosen:  # not a block's height, pulled up from a cut
                st["cut_depth"] = cut.depth  # the next cut starts as deep
            args = {"node": cut.node, "params": cut.params(), "mode": cut.mode, "depth": cut.depth,
                    "inset_width": cut.inset_width}  # fmt: skip
            self.win.send_args("field_cut_live", args)
        else:
            was = self.win.engine._live_cut(cut.cutter)
            move = (cut.at - was.at) @ was.R
            style = {k: v for k, v in cut.p.items() if k in (*LC.STYLE, *LC.OUTLINE, "size")}
            self.win.send_args("field_cut_edit", {"cutter": cut.cutter, "depth": cut.depth, "mode": cut.mode,
                                                  "style": style, "move": [float(v) for v in move], "top": cut.lift})  # fmt: skip
        self.win.notice("Cut done: draw the next one, or L to change this one (Ctrl+Z undoes it)", 4000)

    def confirm_through(self) -> None:
        """Space: done; before the mouse has set a depth, right through the part."""
        through = self._goes_through()
        if through:
            self.cut.through(self.win.engine._gesture_field(self.cut.node, float(self.win.slider.value())))
        self.confirm(through)

    def cancel(self) -> None:
        """Nothing changes, and the view goes back to the part."""
        if self.cut is None:
            return
        self._end()
        self.view.overlay_field = self._part  # at once: the next shape is drawn on the part, not on the preview
        self.win.status_left.setText("Cut given up")
        self.win._refresh_flags()

    def scene_changed(self) -> None:
        """After any change to the scene: a live cut whose part (or cutter) is gone or was changed is given up."""
        if self.cut is None or self.win.pending:  # the cut before this one may still be on its way in
            return
        now, was = self.win.engine.scene.graph["nodes"], self._scene["nodes"]
        for k in {self.cut.node, self.cut.cutter or self.cut.node}:
            if k in now and now[k] == was.get(k, now[k]):
                continue
            self._end()
            self.win.notice("The part changed, so the live cut was given up", 4000)
            return

    def refreshed(self) -> None:
        """The view was cooked again (another frame): the live cut goes back into it."""
        if self.cut is not None:
            self._part = self.view.overlay_field
            self.show()

    def _end(self) -> None:
        self.cut, self.paused = None, False
        self.view.field_preview = self.view.field_label = None
        self.win._preview_pending = None
        self.win._preview_run += 1  # one still cooking is not shown any more
        self.view.update()

    # -- Edit Bevel ------------------------------------------------------------------------------------------------
    def bevel_drag(self, fd: dict) -> None:
        """Edit Bevel drags: find whose bevel this is (once, off the UI thread), then show it at its new width."""
        from ..fields import bevel_edit as BE

        win = self.win
        if "bevel" not in fd:
            fd["bevel"] = None
            engine, frame = win.engine, float(win.slider.value())
            ray = (fd["node"], fd["origin"], fd["direction"], frame)

            def work():
                from ..core.commands import CommandError

                try:
                    return engine._bevel_at(*ray)[0]
                except CommandError as e:
                    return str(e)

            def found(b):
                fd["bevel"] = b
                if isinstance(b, str):
                    win.notice(b, 3000)
                    if self.view.field_drag is fd:
                        self.view.field_drag = None
                    self.view.field_label = None
                    self.view.update()
                elif fd.get("released"):
                    self.bevel_release(fd)
                elif self.view.field_drag is fd:
                    self.bevel_drag(fd)

            win.geo_jobs.submit("bevel_at", work, found)
        b = fd["bevel"]
        if not isinstance(b, BE.Bevel):
            return
        width, style = self._bevel_now(fd)
        win._field_dims(fd, f"{b.what}\n{style.title()} {1000 * width:.1f} mm" if width else f"{b.what}\nNo bevel")
        try:
            new = BE.values(win.engine.scene.graph, b, width, fd.get("style"))
            frame, fps = float(win.slider.value()), win.engine.scene.settings.fps
            win._preview_change(lambda g: BE.write(g, b.node, new, frame, fps), frame)
        except (FieldError, KeyError) as e:
            win.notice(str(e), 2500)

    @staticmethod
    def _bevel_now(fd: dict) -> tuple[float, str]:
        b = fd["bevel"]
        return float(np.clip(b.width + fd["amount"], 0.0, 1.0)), fd.get("style") or b.style

    def bevel_release(self, fd: dict) -> None:
        fd["released"] = True
        if "bevel" not in fd:
            self.bevel_drag(fd)
        b = fd.get("bevel")
        if b is None or isinstance(b, str):  # still looking (found() comes back here), or there is none
            return
        width, _ = self._bevel_now(fd)
        self._bevel_send(fd, width=width, **({"style": fd["style"]} if fd.get("style") else {}))

    def _bevel_send(self, fd: dict, **change) -> None:
        self.win.send_args("field_bevel_edit", {"node": fd["node"], "origin": fd["origin"], "direction": fd["direction"],
                                                **change, "frame": float(self.win.slider.value())})  # fmt: skip

    def _bevel_key(self, k) -> bool:
        """C switches the bevel under the mouse between round and flat, Delete (or X) takes it away."""
        from PySide6.QtCore import QPointF

        fd, live = self.view.field_drag, self.view.overlay_field
        flat = k == Qt.Key.Key_C
        if fd is not None:
            if flat and fd.get("bevel") is not None and not isinstance(fd["bevel"], str):
                fd["style"] = "round" if self._bevel_now(fd)[1] == "flat" else "flat"
                self.bevel_drag(fd)
            return True
        if live is None:
            return True
        o, d = self.view._ray(QPointF(*self.pos))
        at = {"node": live.node, "origin": [float(v) for v in o], "direction": [float(v) for v in d]}
        self._bevel_send(at, **({"style": "switch"} if flat else {"width": 0.0}))
        return True

    # -- events ----------------------------------------------------------------------------------------------------
    def _draw_tool(self) -> bool:
        return self.view.tool == "field" and self.view.field_kind == "draw"

    def _drawing(self) -> bool:
        fd = self.view.field_drag
        return fd is not None and fd["kind"] == "draw"

    def eventFilter(self, obj, e) -> bool:  # noqa: N802 - Qt's name
        t = e.type()
        if t == QEvent.Type.MouseMove:
            return self._move(e)
        if t in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            job = self._key_job(e)
            if job is None:
                return False
            e.accept()
            if t == QEvent.Type.KeyPress and not e.isAutoRepeat():
                job()
            return True
        if t == QEvent.Type.Wheel:
            return self._wheel(e)
        if (t == QEvent.Type.MouseButtonDblClick and self.cut is None and self.last is not None
                and e.button() == Qt.MouseButton.LeftButton and e.modifiers() & CTRL and self._draw_tool()):
            self._swallow = True
            p = e.position()
            return self.repeat((p.x(), p.y()))
        if t in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick) and self.cut is not None:
            if e.button() == Qt.MouseButton.RightButton:
                self._swallow = True
                self.cancel()
                return True
            if e.button() == Qt.MouseButton.LeftButton and not e.modifiers() & ALT:
                self._swallow = True
                self.pause() if self.paused else self.confirm()
                return True
            return False  # orbit and pan
        if t == QEvent.Type.MouseButtonRelease and self._swallow:
            self._swallow = False
            return True
        return False

    def _move(self, e) -> bool:
        pos = (e.position().x(), e.position().y())
        if self.cut is None:
            self.pos = pos
            if self._drawing():
                fd = self.view.field_drag
                fd["square"], fd["centre"] = bool(e.modifiers() & SHIFT), bool(e.modifiers() & ALT)
            return False
        if e.buttons():  # orbiting: the cutter waits, and goes on from where the mouse comes back
            self.pos = pos
            self._regrab()
            return False
        self._mouse(pos, e.modifiers())
        return True

    def _wheel(self, e) -> bool:
        by = 1 if e.angleDelta().y() > 0 else -1
        if self.cut is not None:
            if not e.modifiers() and not self.paused and self.cut.wheel(by):
                self.show()
                return True
            self._regrab()  # zoomed: a pixel is another length now
            return False
        st = self.win.field_tool_settings
        if self._drawing() and st["shape"] == "ngon":
            st["sides"] = int(np.clip(int(st["sides"]) + by, 3, 64))
            self.win._field_gesture_preview("draw", self.view.field_drag)
            return True
        return False

    def _key_job(self, e):
        """What a key does now, or None when it is not ours."""
        k, mods = e.key(), e.modifiers()
        v = self.view
        letter = chr(k) if 48 <= k <= 90 else ""
        if self.cut is not None:
            if mods & CTRL:
                return self.cancel if k == Qt.Key.Key_Z else None
            if mods & ALT:
                return None
            if k == Qt.Key.Key_Space:
                return self.confirm_through
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                return self.confirm
            if k == Qt.Key.Key_Escape:
                return self.cancel
            if k == Qt.Key.Key_Tab:
                return self.pause
            if Qt.Key.Key_F1 <= k <= Qt.Key.Key_F35 or k in (Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt):
                return None
            # every other key does nothing: Delete or a tool's letter must not change the scene under a live cutter
            return lambda: self.key(letter) if letter else None
        if mods & CTRL or v.tool != "field":
            return None
        if self._drawing():
            if k == Qt.Key.Key_Escape:
                return self._drop_drag
            return (lambda: self._draw_key(letter)) if letter and letter in "CXJA" else None
        if mods & (ALT | SHIFT):
            return None
        if v.field_kind == "draw" and v.field_drag is None and letter and letter in "LY":
            return self.reopen if letter == "L" else self.take_shape
        if v.field_kind == "editbevel" and k in (Qt.Key.Key_C, Qt.Key.Key_Delete, Qt.Key.Key_X):
            return lambda: self._bevel_key(k)
        if k == Qt.Key.Key_Escape and v.field_drag is not None:
            return self._drop_drag
        return None

    def _drop_drag(self) -> None:
        self.view.field_drag = None
        self.win._field_gesture_preview(None, None)
        self.view.update()

    def _draw_key(self, letter: str) -> None:
        """While the shape is being dragged out: C the next shape, X J A the mode."""
        st, fd = self.win.field_tool_settings, self.view.field_drag
        if letter == "C":
            shapes = [s for s in ("box", "circle", "ngon", "custom") if s != "custom" or self.custom]
            now = st["shape"]
            st["shape"] = self.view.field_draw_shape = shapes[(shapes.index(now) + 1) % len(shapes)] if now in shapes else "box"
            fd["points"] = [fd["points"][0], fd["points"][-1]]
        elif letter == "X":
            st["mode"] = LC.CUTS[(LC.CUTS.index(st["mode"]) + 1) % 3] if st["mode"] in LC.CUTS else "cut"
        else:
            st["mode"] = {"J": "join", "A": "make"}[letter]
        self.win._field_gesture_preview("draw", fd)


__all__ = ["HINT", "CutMode"]
