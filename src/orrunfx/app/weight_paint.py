# SPDX-License-Identifier: GPL-3.0-or-later
"""Painting which bones carry which skin (docs/POSING.md, "Skin weights").

The body shows how much of its skin follows the bone picked in the list: blue none, green half, red all. Drag on it to paint; the
skin moves with the pose it is in as you do, so a fold or a lump goes away under the brush. Ctrl takes away, Shift smooths, F and
Shift+F change size and strength, I picks the strongest bone under the mouse, X mirrors. A stroke is one ``weight_paint``."""

from __future__ import annotations

from typing import Any
import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QDialogButtonBox, QGridLayout, QLabel, QSlider, QVBoxLayout, QWidget

from ..character import weights as W
from ..character.controls import bare, label
from .joint_tree import JointTree, Row
from .slider_field import NumberBox
from .stage import dialogs as DLG
from .widgets import section_head
from .widgets import RealSpinBox

HOW = {"add": ("Add", "Drag: this bone carries more of the skin"), "subtract": ("Take away", "Drag: this bone carries less (Ctrl while you add)"),
       "set": ("Set", "Drag: this bone carries exactly the share below"), "smooth": ("Smooth", "Drag: evens out all the bones there (Shift, whatever the brush)")}  # fmt: skip
SIZE, POWER = (0.003, 0.25), (0.02, 1.0)
STEP = 0.25  # of the brush's radius, between two points of a stroke
KEYS = (Qt.Key.Key_F, Qt.Key.Key_I, Qt.Key.Key_X, Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight, Qt.Key.Key_Escape)
# tool -> (button, tip, whether it is about the picked bone, the dialog's fields: argument -> (label, lo, hi, start))
MORE = {
    "smooth": ("Smooth", "Even this bone's edge out everywhere", True, {"amount": ("How much", 0.0, 1.0, 0.5)}),
    "levels": ("Levels…", "Shares below the low end go to nothing, above the high end to all", True,
               {"low": ("Nothing below", 0.0, 0.99, 0.0), "high": ("All above", 0.01, 1.0, 1.0), "amount": ("Middle", 0.1, 5.0, 1.0)}),
    "envelope": ("By distance…", "Give it the skin within reach of the bone", True, {"radius": ("Reach [m]", 0.005, 1.0, 0.06)}),
    "invert": ("Invert", "What it carried it lets go, and the other way round", True, {}),
    "release": ("Carry nothing", "Its skin goes to the bone it hangs from", True, {}),
    "mirror": ("Mirror", "The painted side onto the other", False, {}),
    "limit": ("Limit…", "Only the strongest few bones at every point, as games ask", False, {"amount": ("Bones", 1, 8, 4)}),
    "clean": ("Clean…", "Drop shares too small to see", False, {"amount": ("Below", 0.0, 0.5, 0.01)}),
}  # fmt: skip


class WeightPaint(QObject):
    """What is being painted, and the mouse on the body. The Pose page shows ``section``."""

    def __init__(self, window):
        super().__init__(window)
        self.win, self.on = window, False
        self.joint: Any = None  # the picked bone's name
        self.how, self.radius, self.strength, self.value, self.mirror, self.through = "add", 0.03, 0.3, 1.0, False, False
        self.clothes, self._outfit = False, ({}, None)  # whether the clothes are shown over the skin, and what they are in this pose
        self.net: Any = None
        self.ch: Any = None
        self.w: Any = np.zeros((0, 0))  # every place's shares, as drawn
        self.name = ""
        self._stamp: tuple | None = None
        self._bones = np.zeros((0, 4, 4))
        self._root: Any = None
        self._stroke: Any = None  # (how, rest points)
        self._path: list[np.ndarray] = []
        self._was: Any = None  # the shares before the stroke
        self._dirty = np.zeros(0, int)
        self._adjust: Any = None
        self._mouse = QPointF()
        self._hover = None  # (the point on the body, its rest point, the places round it, their parts)
        self.tree = JointTree("weights_joints")
        self.tree.picked.connect(self.pick, Qt.ConnectionType.QueuedConnection)
        self.tree.hide()
        self.here: QLabel | None = None
        self._filtered = None

    # ---------------------------------------------------------------- on and off
    def set_on(self, on: bool) -> None:
        rig, view = self.win.rig, self.win.viewport
        if on and rig.lim is None:
            return
        self.on, self._stroke, self._adjust, self._hover = bool(on), None, None, None
        if on:
            if self._filtered is not view:
                view.installEventFilter(self)
                self._filtered = view
            view.setMouseTracking(True)
            if rig.flesh is not None:
                rig._clear_flesh()
            joint = rig.joint_of(rig.part) if rig.part else None
            if joint is not None:
                self.joint = joint
            self.show()
        else:
            view.brush_ring = None
            self._stamp = None
            rig._clear_flesh()
            rig._show_flesh()
        self.win._refresh_handles()
        view.update()

    def toggle(self, on: bool) -> None:
        self.set_on(on)
        self.win._fill_props()

    def pick(self, joint: str) -> None:
        if self.net is None or joint not in self.net.joints or joint == self.joint:
            return
        self.joint = joint
        self.show()
        self.win.pose_page.reload()

    # ---------------------------------------------------------------- the body
    def show(self) -> None:
        """The body as the controls have it, coloured by the picked bone."""
        if self._stroke is not None:
            return
        from ..character.core.skinning import world_from_spec
        from ..solvers.character import live_outfit, load_character, worn_pose
        from .rig_controls import control_euler

        rig = self.win.rig
        c = self.win.engine.scene.find(rig.name) if rig.name else None
        if c is None or rig.lim is None:
            return self.set_on(False)
        ch = load_character(c)
        if ch.body.joint_indices is None:
            return self.set_on(False)
        if ch is not self.ch or self.net is None:
            self.ch, self.net = ch, W.net_of(ch)
            self.w = W.dense(ch.body, len(ch.skeleton.joints))[self.net.first]
        self.name = rig.name
        if self.joint not in self.net.joints:
            self.joint = next((j for j in self.net.joints if self.w[:, self.net.bone(j)].any()), self.net.joints[0])
        euler = worn_pose(c, control_euler(rig.lim, rig.q), rig.time(), root=tuple(rig.root4))
        self._bones = world_from_spec(ch, euler) @ np.linalg.inv(np.asarray(ch.skeleton.bind, float))
        self._root = tuple(rig.root4)
        self._outfit = (live_outfit(c, rig.time(), euler, self._root) if self.clothes else None) or ({}, None)
        self._draw(None)

    def _posed(self, at) -> np.ndarray:
        """Places of the skin where the pose has them, in the scene."""
        from ..solvers.character import place_points

        x, w = self.net.x[self.net.first[at]], self.w[at]
        use = np.flatnonzero(w.any(0))
        p = sum(w[:, [k]] * (x @ self._bones[k, :3, :3].T + self._bones[k, :3, 3]) for k in use) if len(use) else x
        off = np.asarray(self.win.rig.offset, float)
        return place_points(p + off, off, self._root if any(self._root) else None)

    def share(self) -> np.ndarray:
        """(places,) how much of the skin follows the picked bone."""
        return self.w[:, self.net.section(self.joint)].sum(1)

    def _draw(self, at) -> None:
        """Show the body anew; ``at``: only these places changed."""
        view, live = self.win.viewport, None
        if at is not None:
            live = (view.live_characters or {}).get(self.name)
        if live is None:
            self._pts = self._posed(np.arange(len(self.net.first)))
            self._rgb = W.colours(self.share())
        elif len(at):
            self._pts, self._rgb = self._pts.copy(), self._rgb.copy()
            self._pts[at] = self._posed(at)
            self._rgb[at] = W.colours(self.w[at][:, self.net.section(self.joint)].sum(1))
        one = self.net.one
        mesh = {"points": self._pts[one].astype(np.float32), "triangles": self.net.faces.astype(np.uint32), "rgb": self._rgb[one]}
        view.live_characters = {self.name: {"mesh": mesh, "source": "pose", "hair": None, "outfit": self._outfit}}
        view.update()

    # ---------------------------------------------------------------- the mouse
    def hit(self, pos: QPointF):
        """(the point on the drawn body, the same at rest, the places of its triangle, their parts) under the mouse, or None."""
        from ..cloth.tools import ray_hit

        o, d = self.win.viewport._ray(pos)
        got = ray_hit(self._pts, self.net.one[self.net.faces], o, d)
        if got is None:
            return None
        tri, bary, _far = got
        f = self.net.faces[tri]
        return bary @ self._pts[self.net.one[f]], bary @ self.net.x[f], self.net.one[f], bary

    def shares_at(self, hit) -> list[tuple[str, float]]:
        """The bones that carry the skin there, strongest first; the twist bones of a limb as the limb."""
        w, out = hit[3] @ self.w[hit[2]], []
        done: set[int] = set()
        for j in self.net.joints:
            if "twist" in j:
                continue
            ks = self.net.section(j)
            done |= set(ks)
            out.append((j, float(w[ks].sum())))
        out += [(j, float(w[k])) for k, j in enumerate(self.net.joints) if k not in done]
        return sorted((x for x in out if x[1] >= 0.005), key=lambda x: -x[1])

    def eventFilter(self, obj, e) -> bool:
        if not self.on or obj is not self.win.viewport:
            return False
        t = e.type()
        if t in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            if e.key() not in KEYS or e.modifiers() & ~(Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.KeypadModifier):
                return False
            if t == QEvent.Type.ShortcutOverride:
                e.accept()
                return True
            return self.key(e.key(), bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        if t == QEvent.Type.Leave and self._stroke is None and self._adjust is None:
            self._hover = None
            self._ring()
        if t == QEvent.Type.MouseMove:
            self._mouse = e.position()
            if self._adjust is not None:
                self._adjusting(e.position().x())
                return True
            if self._stroke is not None:
                self._on_the_way(e.position())
                return True
            if not e.buttons():
                self._hover = self.hit(e.position())
                self._ring()
                self._say()
            return False
        if t == QEvent.Type.MouseButtonPress:
            if self._adjust is not None:
                self._end_adjust(e.button() == Qt.MouseButton.LeftButton)
                return True
            if self._stroke is not None:  # another button calls the stroke off
                self.cancel()
                return True
            if e.button() != Qt.MouseButton.LeftButton or e.modifiers() & Qt.KeyboardModifier.AltModifier:
                return False
            return self._begin(e)
        if t == QEvent.Type.MouseButtonRelease and self._stroke is not None and e.button() == Qt.MouseButton.LeftButton:
            self._end()
            return True
        return False

    def _begin(self, e) -> bool:
        hit = self.hit(e.position())
        if hit is None:
            return False  # beside the body the view turns and picks as always
        how = self.how
        if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            how = "smooth"
        elif e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            how = "add" if how == "subtract" else "subtract"
        if how != "smooth" and self.joint in self.locks():
            self.win.notice(f"{label(self.joint)} is locked: unlock it on the Pose page to paint it", 4000)
            return True
        self._stroke, self._path, self._was, self._dirty = (how, [hit[1]]), [hit[1]], self.w, np.zeros(0, int)
        self._hover = hit
        self._try()
        return True

    def _on_the_way(self, pos: QPointF) -> None:
        hit = self.hit(pos)
        if hit is None:
            return
        self._hover = hit
        if np.linalg.norm(hit[1] - self._path[-1]) >= STEP * self.radius:
            self._path.append(hit[1])
            self._try()
        self._ring()
        self._say()

    def _args(self) -> dict:
        return {"radius": self.radius, "value": self.value if self._stroke[0] == "set" else 1.0, "strength": self.strength, "how": self._stroke[0],
                "mirror": self.mirror, "through": self.through}  # fmt: skip

    def _try(self) -> None:
        """The stroke so far, on the body."""
        at, rows = W.touched(self.net, self._was, self.joint, np.array(self._path), locks=self.locks(), **self._args())
        changed = np.union1d(at, self._dirty)
        self.w = self._was.copy() if self.w is self._was else self.w
        self.w[changed] = self._was[changed]
        self.w[at] = rows
        self._dirty = at
        self._draw(changed)

    def _end(self) -> None:
        args, path = self._args(), [[round(float(v), 5) for v in p] for p in self._path]
        self._stroke = None
        self.win._graph_edit("weight_paint", name=self.name, joint=self.joint, path=path, **args)

    def cancel(self) -> None:
        if self._stroke is not None:
            self._stroke, self.w = None, self._was
            self._draw(self._dirty)

    # ---------------------------------------------------------------- keys
    def key(self, key, shift: bool) -> bool:
        if key == Qt.Key.Key_Escape:
            if self._adjust is not None:
                self._end_adjust(False)
            elif self._stroke is not None:
                self.cancel()
            else:
                self.toggle(False)
        elif key == Qt.Key.Key_F:
            v = self.strength if shift else self.radius
            self._adjust = ("strength" if shift else "radius", self._mouse.x(), v)
        elif key == Qt.Key.Key_I and self._hover is not None:
            if got := self.shares_at(self._hover):
                self.pick(got[0][0])
        elif key == Qt.Key.Key_X:
            self.set("mirror", not self.mirror)
        elif key in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            self.set("radius", self.radius * (0.87 if key == Qt.Key.Key_BracketLeft else 1.15))
        return True

    def _adjusting(self, x: float) -> None:
        what, x0, v0 = self._adjust
        self.set(what, v0 * 1.01 ** (x - x0) if what == "radius" else v0 + (x - x0) / 300)

    def _end_adjust(self, keep: bool) -> None:
        (what, _x, v0), self._adjust = self._adjust, None
        if not keep:
            self.set(what, v0)

    def set(self, what: str, v) -> None:
        """One of the brush's settings, from a key or the page."""
        if what in ("radius", "strength", "value"):
            lo, hi = {"radius": SIZE, "strength": POWER}.get(what, (0.0, 1.0))
            v = float(np.clip(v, lo, hi))
        setattr(self, what, v)
        if what == "clothes" and self.on:
            self.show()
        self._ring()
        self.follow()

    # ---------------------------------------------------------------- what is said
    def _ring(self) -> None:
        view = self.win.viewport
        if self._hover is None or not self.on:
            view.brush_ring = None if not self.on else np.zeros((0, 3), np.float32)
        else:
            at = self._hover[0]
            to = view.camera.eye() - at
            to = to / max(np.linalg.norm(to), 1e-12)
            a = np.cross(to, [0.0, 0.0, 1.0] if abs(to[2]) < 0.9 else [1.0, 0.0, 0.0])
            a /= np.linalg.norm(a)
            b, t = np.cross(to, a), np.linspace(0, 2 * np.pi, 49)
            rings = [at + r * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b) for r in (self.radius, self.radius * self.strength)]
            view.brush_ring = np.concatenate([np.stack([c[:-1], c[1:]], 1).reshape(-1, 3) for c in rings]).astype(np.float32)
        view.update()

    def _say(self) -> None:
        if self.here is None:
            return
        try:
            self.here.setText("Under the mouse: nothing" if self._hover is None else
                              "Under the mouse: " + ", ".join(f"{label(j)} {round(100 * v)}%" for j, v in self.shares_at(self._hover)[:3]))
        except RuntimeError:  # the page was built anew
            self.here = None

    def locks(self) -> list[str]:
        c = self.win.engine.scene.find(self.name) if self.name else None
        return list(c.rig.get(W.LOCKS, ())) if c is not None else []

    def lock(self, on: bool) -> None:
        now = set(self.locks())
        self.win._graph_edit("rig_setup", name=self.name, weight_locks=sorted(now | {self.joint} if on else now - {self.joint}))

    def run(self, tool: str) -> None:
        """One of the buttons under the brush: straight away, or after its few numbers."""
        _word, _tip, own, asks = MORE[tool]
        args = {"joint": self.joint} if own else {}
        if tool == "mirror":
            args["side"] = "r" if self.joint and bare(self.joint)[0] == "r" else "l"
        if not asks or tool == "smooth":
            return self._run(tool, {**args, **{k: x[3] for k, x in asks.items()}})
        self._ask(tool, args)

    def _run(self, tool: str, args: dict) -> None:
        self.win._graph_edit("weight_tool", name=self.name, tool=tool, **args)

    def _ask(self, tool: str, args: dict) -> None:
        word, tip, own, asks = MORE[tool]
        title = word.rstrip("…")
        dlg = DLG.StageDialog(self.win, "options")
        dlg.setWindowTitle(f"{title}: {label(self.joint)}" if own else title)
        dlg.setObjectName(f"weights_{tool}_dialog")
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(12, 12, 12, 8)
        lay.addWidget(DLG.words_label(tip + "."))
        grid, boxes = QGridLayout(), {}
        for i, (k, (name, lo, hi, start)) in enumerate(asks.items()):
            b = RealSpinBox()
            whole = isinstance(start, int)
            b.setDecimals(0 if whole else 3)
            b.setSingleStep(1 if whole else 0.01)
            b.setRange(lo, hi)
            b.setValue(start)
            b.setObjectName(f"weights_{k}")
            b.setAccessibleName(name)
            grid.addWidget(QLabel(name), i, 0)
            grid.addWidget(b, i, 1)
            boxes[k] = b
        lay.addLayout(grid)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        box.button(QDialogButtonBox.StandardButton.Ok).setText(title)
        box.accepted.connect(dlg.accept)
        box.rejected.connect(dlg.reject)
        lay.addWidget(box)
        dlg.accepted.connect(lambda: self._run(tool, {**args, **{k: b.value() for k, b in boxes.items()}}))
        dlg.open()
        self.dialog = dlg

    # ---------------------------------------------------------------- on the Pose page
    def rows(self) -> list[Row]:
        """The bones for the list; one that carries no skin is faint."""
        from .rig_controls import side_token

        net, locked = self.net, set(self.locks())
        full = {j: bool(self.w[:, net.section(j)].any()) for j in net.joints}
        shown = [j for j in net.joints if "twist" not in j and not j.endswith("_null")]
        out = []
        for j in shown:
            p = net.parents[net.bone(j)]
            while p >= 0 and net.joints[p] not in shown:
                p = net.parents[p]
            out.append(Row(j, label(j), net.joints[p] if p >= 0 else None, side_token(j), not full[j], "locked" if j in locked else ""))
        return out

    def section(self, page) -> None:
        """The painting tools, in place of the controls' rows."""
        from .pose_page import _button, _faint

        page.lay.addWidget(section_head("Skin Weights"))
        page.lay.addWidget(_faint("Blue skin doesn't follow the picked bone, red follows it all the way. Drag on the body to paint."))
        self.tree.fill(self.rows(), self.joint, shut=[j for j in self.net.joints if j.endswith("_wrist")])
        page.lay.addWidget(self.tree)
        self.tree.show()
        self.here = _faint("Under the mouse: nothing")
        page.lay.addWidget(self.here)
        self.hows = {k: _button(word, tip, lambda _on, k=k: self._how(k), f"weights_{k}", k == self.how) for k, (word, tip) in HOW.items()}
        page._row(*self.hows.values())
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        self.sliders = {}
        for i, (what, word, tip) in enumerate((("radius", "Size", "How wide the brush is (F, or [ and ])"), ("strength", "Strength", "How much one stroke does (Shift+F)"),
                                               ("value", "Share", "What Set brings the bone's share to"))):  # fmt: skip
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, 1000)
            s.setObjectName(f"weights_{what}_slider")
            s.setToolTip(tip)
            s.setAccessibleName(word)
            n = NumberBox(s, lambda v, what=what: self._ticks(what, v))
            s.valueChanged.connect(lambda v, what=what: self.set(what, self._from(what, v)))
            grid.addWidget(QLabel(word), i, 0)
            grid.addWidget(s, i, 1)
            grid.addWidget(n, i, 2)
            self.sliders[what] = s, n
        page.lay.addWidget(box)
        self.checks = {}
        for what, word, tip in (("mirror", "X-Axis Mirror", "Paint the other side at the same time (X)"),
                                ("through", "Through", "Reach skin that is near but not joined on, as the far side of a thin ear"),
                                ("clothes", "Clothes", "Show what they wear over the skin")):  # fmt: skip
            c = QCheckBox(word)
            c.setObjectName(f"weights_{what}")
            c.setToolTip(tip)
            c.toggled.connect(lambda on, what=what: self.set(what, on))
            self.checks[what] = c
        lock = QCheckBox("Lock Weights")
        lock.setObjectName("weights_lock")
        lock.setToolTip("No stroke or tool changes what it carries")
        lock.setChecked(self.joint in self.locks())
        lock.toggled.connect(self.lock)
        page._row(self.checks["mirror"], self.checks["through"])
        page._row(self.checks["clothes"], lock)
        for own, head in ((True, "This bone"), (False, "The whole body")):
            page.lay.addWidget(section_head(head))
            row = [_button(word, tip, lambda t=t: self.run(t), f"weights_tool_{t}") for t, (word, tip, mine, _a) in MORE.items() if mine == own]
            row.append(_button("Undo all painting" if not own else "As it came", "Back to the weights the body came with", (lambda own=own: self._run("restore", {"joint": self.joint} if own else {})),
                               "weights_restore" if own else "weights_restore_all"))  # fmt: skip
            for k in range(0, len(row), 3):
                page._row(*row[k : k + 3])
        c = self.win.engine.scene.find(self.name)
        if c is not None and c.tier == "tissue":
            page.lay.addWidget(_faint("With muscles and fat on, the flesh moves most of the skin by itself. These weights then carry the head, hands and feet, and the body wherever muscles are off."))
        self.follow()

    def _how(self, k: str) -> None:
        self.how = k
        self.follow()

    @staticmethod
    def _from(what: str, v: int) -> float:
        lo, hi = SIZE
        return lo * (hi / lo) ** (v / 1000) if what == "radius" else v / 1000

    @staticmethod
    def _ticks(what: str, v: float) -> float:
        lo, hi = SIZE
        return 1000 * (float(np.log(max(v, lo) / lo) / np.log(hi / lo)) if what == "radius" else v / 100)

    def follow(self) -> None:
        """The page's rows as the brush is now."""
        if not getattr(self, "sliders", None):
            return
        try:
            for what, (s, n) in self.sliders.items():
                v = getattr(self, what)
                with QSignalBlocker(s):
                    s.setValue(round(1000 * np.log(v / SIZE[0]) / np.log(SIZE[1] / SIZE[0])) if what == "radius" else round(1000 * v))
                n.setText(f"{100 * v:.1f} cm" if what == "radius" else f"{round(100 * v)}%")
                s.setEnabled(what != "value" or self.how == "set")
            for k, b in self.hows.items():
                b.setChecked(k == self.how)
            for what, c in self.checks.items():
                with QSignalBlocker(c):
                    c.setChecked(getattr(self, what))
        except RuntimeError:  # the page was built anew
            self.sliders = {}
