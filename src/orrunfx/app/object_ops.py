# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole objects in the window: which one is picked, and G, R, S, Shift+D, I and X on it, as in Blender.

A shape (the end of a chain of nodes, core/scene_objects.py) and a simulated object (a rigid box, a garment) answer the
same keys. A move, turn or scale follows the mouse with no button held until a click or Return keeps it and Esc or a
right-click drops it; X, Y or Z keeps it on that axis, digits type the amount, Shift is fine and Ctrl snaps.
"""

from __future__ import annotations

from typing import Any

import math

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication

from .. import lengths
from ..core import scene_objects as SO
from ..core.commands import CommandError
from .object_pick import BoxPick, Picks
from .reference_view import ReferencePictures

WORDS = {"move": "Moving", "turn": "Rotating", "scale": "Scaling"}
KEYS = {Qt.Key.Key_X: 0, Qt.Key.Key_Y: 1, Qt.Key.Key_Z: 2}
NUDGE = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, 1), Qt.Key.Key_Down: (0, -1)}
OTHER = {Qt.Key.Key_G: "move", Qt.Key.Key_R: "turn", Qt.Key.Key_S: "scale"}
SNAP = {"move": 0.1, "turn": 5.0, "scale": 0.1}


def rotation(axis, degrees: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    a = np.asarray(axis, float)
    return Rotation.from_rotvec(a / max(float(np.linalg.norm(a)), 1e-12) * math.radians(degrees)).as_matrix()


class ObjectOps(QObject, Picks):
    """The window's hands on whole objects."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self._told: tuple | None = None  # the scene in which say_what_passes_through spoke
        self.box = BoxPick(self)
        self.pictures = ReferencePictures()
        self.many: list[str] = []  # the objects that follow the mouse together, when there are several
        self.copied_at: QPoint | None = None
        self.copying = False  # the move under way places a fresh copy
        self.kind: Any = None  # the move, turn or scale that follows the mouse now
        self.travel = False  # the move is to where it goes (Animate to Point), not of the thing itself

    # -- which object ---------------------------------------------------------------------------------
    @property
    def graph(self) -> dict:
        return self.win.engine.scene.graph or {"nodes": {}, "links": []}

    def current(self) -> tuple[str, bool] | None:
        """(the picked object, whether it is a shape), or None."""
        w = self.win
        if w.selected:
            return w.selected, False
        node = w.selected_node
        if node is None or node not in self.graph["nodes"]:
            return None
        key = SO.of_node(self.graph, node)
        if key is None and self.graph.get("display") in self.graph["nodes"]:  # a lone shown node and its steps
            lone = self.graph["display"]
            key = lone if node == lone or node in SO.upstream(self.graph, lone) else None
        return None if key is None else (key, True)

    def picked(self, why: str) -> tuple[str, bool] | None:
        """:meth:`current`, saying what to do when nothing is picked."""
        got = self.current()
        if got is None:
            self.win.notice(f"Select an object to {why}: click it in the view or in the list", 4000)
        return got

    def label(self, key: str) -> str:
        return SO.shown_name(self.graph, key)

    def end(self, key: str) -> str | None:
        return SO.end_of(self.graph, key) or (key if key in self.graph["nodes"] else None)

    def select(self, key: str) -> None:
        """Pick a shape: it becomes the active one, and its settings fill the sidebar."""
        node = self.end(key)
        if node is None:
            return
        w = self.win
        w.node_view.select_node(node)
        w._on_graph_node(node)
        self.activate(key)
        w._mark_rows()
        w._stage_sync()

    def activate(self, key: str) -> None:
        node = self.end(key)
        now = self.graph.get("display")
        if node is None or node == now or (now in self.graph["nodes"] and SO.of_node(self.graph, now) == key):
            return
        self.win.send("activate_object", object=key)

    # -- one-shot edits -------------------------------------------------------------------------------
    def duplicate(self) -> None:
        self.copied_at = QCursor.pos()  # the copy follows the mouse from here, however long making it takes
        got = self.picked("duplicate it")
        if got is not None and len(self.several()) > 1:
            self.win._graph_edit("duplicate_objects", objects=self.several())
        elif got is not None:
            self.win._graph_edit("duplicate_object", object=got[0])

    def others(self, key: str | None = None) -> list[tuple[str, str]]:
        """(id, name) of every solid shape the picked one (or ``key``) can be cut with or joined to."""
        got = self.current() if key is None else (key, True)
        if got is None or not got[1]:
            return []
        rows = [o for o in self.win.engine.list_objects()["objects"] if o["node"] and o["kind"] == "field"]
        if not any(o["id"] == got[0] for o in rows):
            return []
        return [(o["id"], o["name"]) for o in rows if o["id"] != got[0] and not o["inside"]]

    def combine(self, other: str, how: str) -> None:
        got = self.picked("cut or join it")
        if got is not None:
            self.win._graph_edit("combine_objects", object=got[0], other=other, how=how)

    def join(self, keys: list[str] | None = None) -> None:
        """Ctrl+J: the picked shapes become one object, the active one's (the last picked), as in Blender."""
        keys = keys or self.several()
        if len(keys) < 2:
            self.win.notice("Join needs two shapes or more: Shift+click them, then Ctrl+J", 5000)
            return
        looks = [SO.look(self.graph, k) for k in keys]
        self.win._graph_edit("join_objects", objects=keys[::-1], frame=float(self.win.slider.value()))
        if any(x != looks[-1] for x in looks):
            self.win.notice(f"One object has one material: all of it takes {self.label(keys[-1])}'s", 7000)

    def rename(self, key: str, text: str) -> None:
        text = text.strip()
        if text and text != SO.label(self.graph, key):  # (typing the name on show keeps it as the name)
            self.win.send("rename_object", object=key, name=text)

    def show(self, key: str, view: bool | None = None, render: bool | None = None) -> None:
        self.win.send("show_object", object=key, **{k: v for k, v in (("view", view), ("render", render)) if v is not None})

    def look(self, key: str, **values) -> None:
        """Colour and material: the shot's frames stay, since only the picture changes."""
        self.win.send("object_look", object=key, **values)

    def collides(self, key: str, on: bool, friction: float | None = None) -> None:
        self.win._graph_edit("object_collides", object=key, on=on, **({} if friction is None else {"friction": friction}))

    def say_what_passes_through(self) -> None:
        """Something simulated was added: which shapes it would fall through, said once a scene."""
        g = self.graph
        off = [k for k, r in SO.records(g).items() if r.get("node") in g["nodes"] and "collides" not in r and k not in SO.parents(g)]
        if off and self._told != (self.win.scene_path,):
            self._told = (self.win.scene_path,)
            names = ", ".join(self.label(k) for k in off[:3]) + ("..." if len(off) > 3 else "")
            self.win.notice(f"It passes through {names} until you tick Collision (select the shape, then Physics in the sidebar)", 9000)

    def say_what_passes_it(self, key: str) -> None:
        """A shape was added to something simulated: that this falls through it, said once a scene."""
        if self.win.engine.scene.object_names() and "collides" not in SO.records(self.graph).get(key, {}) and self._told != (self.win.scene_path,):
            self._told = (self.win.scene_path,)
            self.win.notice(f"What is simulated passes through {self.label(key)} until you tick Collision (Physics in the sidebar)", 9000)

    def shown(self, key: str, what: str = "view") -> bool:
        return bool(SO.records(self.graph).get(key, {}).get(what, True))

    def key(self, what: str = "all") -> None:
        """I: key the picked object's place at the current frame."""
        w = self.win
        lamp = getattr(getattr(w, "lighting_panel", None), "light_name", None)
        if self.current() is None and lamp:
            w.notice(f"{lamp} can't be keyed: lights have no keyframes. To move it over time, parent it to an object that has them "
                     "(Object > Parent)", 7000)
            return
        got = self.picked("key it")
        if got is None:
            return
        frame = float(w.slider.value())
        names = w.engine.scene.object_names()
        many = [k for k in self.several() if k not in names]
        if len(self.several()) > 1 and many:
            w._graph_edit("key_objects", objects=many, frame=frame, what=what)
            w.notice(f"Keyed {len(many)} objects at frame {frame:g}", 4000)
            return
        if not got[1]:
            w.notice(f"{self.label(got[0])} is moved by the simulation, so its place can't be keyed. Key a shape instead "
                     "(Add > Cube)", 6000)  # fmt: skip
            return
        w._graph_edit("key_object", object=got[0], frame=frame, what=what)
        w.notice(f"Keyed {self.label(got[0])}'s {'location, rotation and scale' if what == 'all' else what} at frame {frame:g}", 4000)

    # -- G, R, S --------------------------------------------------------------------------------------
    @property
    def moving(self) -> bool:
        return self.kind is not None

    def start(self, kind: str, drag: bool = False, travel: bool = False, at: QPoint | None = None) -> bool:
        """``drag``: with a tool, the button held; letting go keeps it. Else until a click. ``travel``: a move that
        becomes a way from here to there, over time. ``at``: where the mouse was (on the screen) when it was asked for."""
        if self.moving:
            self.cancel()
        got = self.picked({"move": "move it", "turn": "rotate it", "scale": "scale it"}[kind])
        if got is None:
            return False
        w, v = self.win, self.win.viewport
        self.key_, self.shape = got
        sc = w.engine.scene
        many = self.several()
        led = set(sc.object_names()) - {x.name for x in (*sc.animated_boxes, *sc.characters)}
        stuck = next((k for k in (many or [got[0]]) if k in led), None) if travel else None
        if stuck is not None:
            w.notice(f"{self.label(stuck)} is simulated, so the simulation decides where it goes. Push it with Add > Force, or move a "
                     "shape instead", 6000)  # fmt: skip
            return False
        w.stop()
        self.frame = float(w.slider.value())
        self.many = many if len(many) > 1 else []
        self.about: np.ndarray | None = None  # the point several turn about (None: each its own middle)
        try:
            if self.many:
                self.about = w.engine.pivot_of(self.many, self.pivot_at, self.frame)
                self.pivot = np.asarray(self.about if self.about is not None else w.engine.pivot_of(self.many, "middle", self.frame), float)
                self.tops = w.engine._tops(self.many)
                self.middles = {k: np.add(*w.engine.object_box(k, self.frame)) / 2 for k in self.tops if k in w.engine.scene.object_names()}
            else:
                self.pivot = np.asarray(self._middle(), float)
        except (CommandError, ValueError) as e:
            w.notice(str(e), 5000)
            return False
        if self.shape:
            self.activate(self.key_)
        elif not self.many and kind == "turn" and "rotation" not in (self._params() or {}):
            w.notice(f"{self.label(self.key_)} has no rotation of its own yet", 5000)
            return False
        self.kind, self.drag, self.travel = kind, drag, travel
        self.axis: int | None = None
        self.typed = ""
        self.nudge = np.zeros(3)
        now = v.mapFromGlobal(QCursor.pos())
        self.at = QPointF(now) if v.in_view(now) else QPointF(self._screen(self.pivot)[0] + 80.0, self._screen(self.pivot)[1])
        asked = v.mapFromGlobal(at) if at is not None else now
        self.press = QPointF(asked) if v.in_view(asked) and v.in_view(now) else QPointF(self.at)
        self.turned = 0.0  # added up move by move, so a turn can pass 180 degrees
        self.mods = Qt.KeyboardModifier.NoModifier
        v.setFocus()
        app: Any = QApplication.instance()
        app.installEventFilter(self)
        self._update()
        return True

    def _params(self) -> dict | None:
        n = self.graph["nodes"].get(self.key_)
        return n["params"] if n else None

    def _middle(self) -> list[float]:
        if self.shape:
            return self.win.engine.object_middle(self.key_, self.frame)
        from .picking import object_boxes

        v = self.win.viewport
        for n, c, _R, _h in object_boxes(v.scene, v.snapshot, set()):
            if n == self.key_:
                return [float(x) for x in c]
        raise CommandError(f"{self.label(self.key_)} can't be moved this way; change its settings in the sidebar")

    def _screen(self, p) -> np.ndarray:
        v = self.win.viewport
        return v.project(p)[0][0]

    def _on_plane(self, pos: QPointF, normal) -> np.ndarray | None:
        o, d = (np.asarray(x, float) for x in self.win.viewport._ray(pos))
        den = float(d @ normal)
        return None if abs(den) < 1e-9 else o + float((self.pivot - o) @ normal) / den * d

    def _number(self) -> float | None:
        if self.kind == "move":
            return lengths.parse(self.typed)
        try:
            return float(self.typed)
        except ValueError:
            return None

    def _snap(self, x: float) -> float:
        step = SNAP[self.kind or "move"] * (0.1 if self.mods & Qt.KeyboardModifier.ShiftModifier else 1.0)
        return round(x / step) * step if self.mods & Qt.KeyboardModifier.ControlModifier else x

    def amounts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """(move, rotation matrix, scale, the words for it) for where the mouse, the axis and the typed number are."""
        v = self.win.viewport
        f, r, u = (np.asarray(x, float) for x in v.camera.basis())
        d, R, s = np.zeros(3), np.eye(3), np.ones(3)
        n = self._number()
        ax = "" if self.axis is None else f" along {'XYZ'[self.axis]}" if self.kind != "turn" else f" about {'XYZ'[self.axis]}"
        fine = 0.1 if self.mods & Qt.KeyboardModifier.ShiftModifier else 1.0
        if self.kind == "move":
            if n is not None:
                d[self.axis or 0] = n
            elif self.axis is not None:
                e = np.eye(3)[self.axis]
                normal = f - (f @ e) * e  # the plane through the axis that faces the viewer
                if np.linalg.norm(normal) > 1e-6:
                    a, b = self._on_plane(self.press, normal), self._on_plane(self.at, normal)
                    if a is not None and b is not None:
                        d = float((b - a) @ e) * fine * e
            else:
                a, b = self._on_plane(self.press, f), self._on_plane(self.at, f)
                if a is not None and b is not None:
                    d = (b - a) * fine
            d = np.array([self._snap(float(x)) for x in d + self.nudge])
            text = "Δ " + "  ".join(f"{x / lengths.size():+.{lengths.places(3)}f}" for x in d) + f" {lengths.shown()}"
        elif self.kind == "turn":
            deg = n if n is not None else self._snap(self.turned)
            axis = np.eye(3)[self.axis] if self.axis is not None else -f
            if self.axis is not None and n is None and float(axis @ f) > 0:
                deg = -deg  # the far side: it still follows the mouse
            R, text = rotation(axis, deg), f"{deg:+.1f}°"
        else:
            c = self._screen(self.pivot)
            far = lambda p: max(math.hypot(p.x() - c[0], p.y() - c[1]), 1e-3)  # noqa: E731
            k = n if n is not None else self._snap(1.0 + (far(self.at) / max(far(self.press), 8.0) - 1.0) * fine)
            k = max(k, 1e-3)
            s = np.full(3, k) if self.axis is None else np.where(np.arange(3) == self.axis, k, 1.0)
            text = f"× {k:.3f}"
        return d, R, s, text + ax

    def _update(self) -> None:
        w, v = self.win, self.win.viewport
        d, R, s, text = self.amounts()
        self.now = (d, R, s)
        typed = f"   [{self.typed}]" if self.typed else ""
        word = f"Pick where {self._who()} {'go' if self.many else 'goes'}" if self.travel else f"{WORDS[self.kind]} {self._who()}"
        w.notice(f"{word}   {text}{typed}   ·   click or Return keeps it, Esc or right-click "
                 "cancels, X Y Z an axis, digits an amount", 600000)  # fmt: skip
        if self.many:
            try:
                changes = self._changes(d, R, s)
            except CommandError as e:
                w.notice(str(e), 5000)
                return
            v.ghosts = {k: (self._shift(c, d, R, s), R, s) for k, c in self.middles.items()}
            v.update()
            if changes:
                w._preview_change(lambda g: [c(g) for c in changes], self.frame, self.tops)
        elif self.shape:
            try:
                _word, change = w.engine.transform_change(self.key_, d, R, s, self.pivot, self.frame)
            except CommandError as e:
                w.notice(str(e), 5000)
                return
            w._preview_change(change, self.frame, [self.key_])
            if self.kind == "move":
                w._grab_moved(self.key_, d)
        elif self.kind == "move":
            v.ghost = (self.key_, d)
            v.update()
            if v.on_grab_move is not None:
                v.on_grab_move(self.key_, d)
        else:
            v.ghost, v.ghost_form = (self.key_, np.zeros(3)), (self.key_, R, s)
            v.update()

    def _who(self) -> str:
        return f"{len(self.many)} objects" if self.many else self.label(self.key_)

    def _changes(self, d, R, s) -> list:
        e = self.win.engine
        return [*(e.transform_change(k, d, R, s, self.about, self.frame)[1] for k in self.tops if k not in self.middles),
                *e.together(self.many, self.tops, d, R, s, self.about, self.frame)]

    def _shift(self, c, d, R, s) -> np.ndarray:
        """How far the middle of a simulated object goes."""
        P = c if self.about is None else self.about
        return P + R @ (s * (c - P)) + d - c

    def finish(self) -> None:
        d, R, s = self.now
        if self.many:
            self._finish_many(d, R, s)
            return
        if self.shape:  # what cannot be done says why before anything is sent
            try:
                self.win.engine.transform_change(self.key_, d, R, s, self.pivot, self.frame)
            except CommandError as e:
                self.cancel()
                self.win.notice(str(e), 6000)
                return
        kind, key, travel, copied = self.kind, self.key_, self.travel, self.copying
        self._end()
        if np.allclose(d, 0) and np.allclose(R, np.eye(3)) and np.allclose(s, 1.0):
            self.win._refresh_flags()
            self.win.notice("Copied, in the same place" if copied else "Nothing changed", 2500 if copied else 1500)
            return
        if travel:
            self._send_off([key], d)
            return
        if kind == "move" and not self.shape:
            self.win.viewport.on_move(key, [float(x) for x in d])
            self.win.notice(f"Moved {self.label(key)}", 2500)
            return
        args = self._args(kind, d, R, s)
        self.win._graph_edit("transform_object", object=key, pivot=[float(x) for x in self.pivot], frame=self.frame, **args)
        self.win.notice(f"{ {'move': 'Moved', 'turn': 'Rotated', 'scale': 'Scaled'}[kind]} {self.label(key)}", 2500)

    def _send_off(self, keys: list[str], d) -> None:
        """The place was picked: they go there from the frame on screen; one that has a move already goes there instead."""
        self.win._graph_edit("animate_objects", objects=keys, by=[round(float(x), 6) for x in d], frame=self.frame)
        who = f"{len(keys)} objects go" if len(keys) > 1 else f"{self.label(keys[0])} goes"
        self.win.notice(f"{who} there. Play shows it; the time and easing are in the sidebar, and the dots on the way can be dragged", 8000)

    @staticmethod
    def _args(kind: str, d, R, s) -> dict:
        from ..core.field_nodes import _euler

        if kind == "move":
            return {"move": [float(x) for x in d]}
        return {"turn": [float(x) for x in _euler(R)]} if kind == "turn" else {"scale": [float(x) for x in s]}

    def _finish_many(self, d, R, s) -> None:
        try:
            self._changes(d, R, s)
        except CommandError as e:
            self.cancel()
            self.win.notice(str(e), 6000)
            return
        kind, keys, about, travel, copied = self.kind, self.many, self.about, self.travel, self.copying
        self._end()
        if np.allclose(d, 0) and np.allclose(R, np.eye(3)) and np.allclose(s, 1.0):
            self.win._refresh_flags()
            self.win.notice("Copied, in the same place" if copied else "Nothing changed", 2500 if copied else 1500)
            return
        if travel:
            self._send_off(keys, d)
            return
        self.win._graph_edit("transform_objects", objects=keys, pivot="own" if about is None else [float(x) for x in about], frame=self.frame,
                             **self._args(kind, d, R, s))
        self.win.notice(f"{ {'move': 'Moved', 'turn': 'Rotated', 'scale': 'Scaled'}[kind]} {len(keys)} objects", 2500)

    def cancel(self) -> None:
        self.box.end()
        if not self.moving:
            return
        who = self._who()
        self.win._grab_ended(self.key_, False)
        self._end()
        self.win._refresh_flags()
        self.win.notice(f"{who} {'are' if self.many else 'is'} back where {'they were' if self.many else 'it was'}", 2000)

    def _end(self) -> None:
        self.kind, self.travel, self.copying = None, False, False
        self.win._grab_ended(self.key_, True)
        self.win._preview_pending = None
        app: Any = QApplication.instance()
        app.removeEventFilter(self)
        v = self.win.viewport
        v.ghost = v.ghost_form = None
        v.ghosts = {}
        if not self.many and not self.shape and v.on_grab_end is not None:
            v.on_grab_end(self.key_, False)
        v.update()

    # -- the mouse and keys while it follows ----------------------------------------------------------
    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        t = e.type()
        if self.kind is None:
            return False
        if t in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            took = self._takes(e)
            if took and t == QEvent.Type.KeyPress:
                self._key(e)
            if took:
                e.accept()
            return took
        if t in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick):
            if not obj.isWidgetType() and not obj.isWindowType():
                return False
            if t == QEvent.Type.MouseMove:
                self._mouse(QPointF(self.win.viewport.mapFromGlobal(e.globalPosition())), e.modifiers())
            elif t == QEvent.Type.MouseButtonPress:
                self._mouse(QPointF(self.win.viewport.mapFromGlobal(e.globalPosition())), e.modifiers())
                self.finish() if e.button() == Qt.MouseButton.LeftButton else self.cancel()
            elif t == QEvent.Type.MouseButtonRelease and self.drag and e.button() == Qt.MouseButton.LeftButton:
                self._mouse(QPointF(self.win.viewport.mapFromGlobal(e.globalPosition())), e.modifiers())
                self.finish()
                return False  # the view hears the button go up too
            return True
        return False

    def _mouse(self, at: QPointF, mods) -> None:
        if self.kind == "turn":
            c = self._screen(self.pivot)
            a = math.atan2(self.at.y() - c[1], self.at.x() - c[0])
            b = math.atan2(at.y() - c[1], at.x() - c[0])
            step = math.degrees((a - b + math.pi) % (2 * math.pi) - math.pi)  # counter-clockwise on screen is positive
            self.turned += step * (0.1 if mods & Qt.KeyboardModifier.ShiftModifier else 1.0)
        self.at, self.mods = at, mods
        self._update()

    def _takes(self, e) -> bool:
        if e.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Backspace) or e.key() in KEYS or e.key() in OTHER:
            return True
        if e.key() in NUDGE:
            return self.kind == "move"
        if self.kind == "move" and self.typed and e.text() in ("m", "c"):
            return True  # a unit: 5mm, 5cm
        return bool(e.text()) and e.text() in "0123456789.,-"

    def _key(self, e) -> None:
        k = e.key()
        if k == Qt.Key.Key_Escape:
            self.cancel()
            return
        if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish()
            return
        if k == Qt.Key.Key_Backspace:
            self.typed = self.typed[:-1]
        elif self.kind == "move" and self.typed and e.text() in ("m", "c") and lengths.begun(self.typed + e.text()):
            self.typed += e.text()  # the unit of the length typed: 5mm, 5cm
        elif k in KEYS:
            self.axis = None if self.axis == KEYS[k] else KEYS[k]
        elif k in OTHER:
            if OTHER[k] != self.kind:  # another of the three: start over with that one
                self._end()
                self.win._refresh_flags()
                self.start(OTHER[k], self.drag)
                return
        elif k in NUDGE:
            sx, sy = NUDGE[k]
            f, r, _u = (np.asarray(x, float) for x in self.win.viewport.camera.basis())
            way = sx * r[:2] + sy * f[:2]
            i = int(np.argmax(np.abs(way)))  # along the nearest ground axis: Up goes away from the viewer
            self.nudge[i] += math.copysign(SNAP["move"] * (0.1 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0), way[i])
        elif e.text() == "-":
            self.typed = self.typed[1:] if self.typed.startswith("-") else "-" + self.typed
        else:
            self.typed += e.text().replace(",", ".")
        self._update()


__all__ = ["ObjectOps", "rotation"]
