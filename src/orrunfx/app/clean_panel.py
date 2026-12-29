# SPDX-License-Identifier: GPL-3.0-or-later
"""The Clean Up menu of Curves and the Dope Sheet, and Curves' Modifiers panel, with Blender's settings (docs/ANIMATION.md).

Both only read the scene and send commands: anim_clean_up, anim_smooth, anim_decimate, anim_fix_flips, anim_bake_channels and
anim_set_channel."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialogButtonBox, QHBoxLayout, QLabel, QMenu, QPushButton, QScrollArea, QToolButton, QVBoxLayout, QWidget

from ..anim import curve as C
from ..anim import keys as K
from ..anim import modifiers as M
from ..scene.object_props import PropDef
from .lens_trays import PropRow
from .stage import dialogs as DLG


def number(key: str, word: str, tip: str, default: float, lo: float, hi: float, decimals: int = 2, step: float = 0.1) -> PropDef:
    return PropDef(key, word, "OBJECT", "Curves", "float", default, "none", help=tip, lo=lo, hi=hi, decimals=decimals, step=step)


def whole(key: str, word: str, tip: str, default: int, lo: int, hi: int) -> PropDef:
    return PropDef(key, word, "OBJECT", "Curves", "int", default, "none", help=tip, lo=lo, hi=hi)


def yes(key: str, word: str, tip: str, default: bool) -> PropDef:
    return PropDef(key, word, "OBJECT", "Curves", "bool", default, "none", help=tip)


def choice(key: str, word: str, tip: str, default: str, options: tuple[str, ...]) -> PropDef:
    return PropDef(key, word, "OBJECT", "Curves", "enum", default, "none", options=options, help=tip)


FACTOR = number("factor", "Factor", "How much of it: 0 none, 1 all", 1.0, 0.0, 1.0, step=0.05)
# name: (menu word, tip, command, what is always sent, settings)
TOOLS: dict[str, tuple[str, str, str, dict[str, Any], tuple[PropDef, ...]]] = {
    "clean_up": ("Clean Up Motion", "Takes out shake and flips, keeps few keys, each a whole pose, and holds the feet still", "anim_clean_up", {}, (
        number("shake", "Shake", "How strongly to take out each joint's own shake: 0 none, 1 usual", 1.0, 0.0, 5.0),
        number("sigma", "Sigma", "Light smoothing after that, in frames: 0 none, more is softer", 0.7, 0.0, 50.0),
        number("allowed", "Allowed Change", "Degrees a joint may stray so that fewer keys are needed; 0 keeps every key", 2.0, 0.0, 90.0),
        yes("feet", "Keep Feet Still", "Feet that stand stay where they stand", True))),
    "smooth": ("Smooth (Gaussian)", "Evens out the values; the keys stay on their frames", "anim_smooth", {"method": "gaussian"}, (
        FACTOR,
        number("sigma", "Sigma", "Frames it evens out over; more is softer", 2.0, 0.01, 128.0),
        whole("width", "Filter Width", "How many frames it looks to either side", 6, 1, 256))),
    "butterworth": ("Butterworth Smooth", "Takes out what shakes fast and keeps slow movement as it is", "anim_smooth", {"method": "butterworth"}, (
        number("cutoff", "Frequency Cutoff", "What shakes more often a second than this goes", 3.0, 0.01, 1e4),
        whole("order", "Filter Order", "Higher cuts off more sharply", 4, 1, 16),
        whole("samples", "Samples per Frame", "How finely the curve is read", 1, 1, 32),
        FACTOR,
        number("blend_in_out", "Blend In/Out", "Frames over which it comes in at the ends", 0.0, 0.0, 1e5, 1, 1.0))),
    "decimate": ("Decimate (Allowed Change)", "The fewest keys that stay this close to the curve", "anim_decimate", {"mode": "error"}, (
        number("allowed", "Max Error Margin", "How far the curve may move, in its own units", 0.5, 1e-6, 1e9, 4),)),
    "decimate_ratio": ("Decimate (Ratio)", "This share of the keys, as near to the curve as they get", "anim_decimate", {"mode": "ratio"}, (
        number("ratio", "Ratio", "How many of the keys stay: 0.5 is half", 0.5, 0.001, 1.0, step=0.05),)),
    "clean": ("Clean Keyframes", "Takes away keys that change nothing", "anim_decimate", {"mode": "clean"}, (
        number("threshold", "Threshold", "Changes smaller than this count as none", 0.001, 0.0, 1e9, 4, 0.001),)),
    "flips": ("Discontinuity (Euler) Filter", "Repairs turns that jump round between keys", "anim_fix_flips", {}, ()),
    "bake": ("Bake Channels", "A key every few frames of what plays, modifiers included", "anim_bake_channels", {}, (
        number("step", "Step", "Frames from one key to the next", 1.0, 0.01, 1e5, 2, 1.0),
        choice("interpolation", "Interpolation", "How the curve leaves each key", "linear", K.INTERPOLATIONS),
        yes("bake_modifiers", "Bake Modifiers", "Puts modifiers into the keys and takes them off", True),
        yes("remove_outside", "Remove Outside Range", "Keys before and after go", False))),
}  # fmt: skip


class SettingsDialog(DLG.StageDialog):
    """A few settings. It does not stop the app; OK sends them all at once, which is one undo step."""

    def __init__(self, win, title: str, about: str, rows: list[tuple[PropDef, Any]], send: Callable[[dict], None]):
        super().__init__(win)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        lay = QVBoxLayout(self)
        intro = QLabel(about)
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.values: dict[str, Any] = {p.key: v for p, v in rows}
        for p, v in rows:
            row = PropRow(p, v, False, title, self._set)
            row.setToolTip(p.help)
            row.editor.setAccessibleName(p.label)
            lay.addWidget(row)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.accepted.connect(lambda: send(dict(self.values)))

    def _set(self, key: str, value) -> None:
        self.values[key] = value


def run(win, name: str, paths: list[str], span: tuple[float, float] | None, ask: bool = True) -> SettingsDialog | None:
    """Ask for a tool's settings, then send it for ``paths``, on the keys from ``span[0]`` to ``span[1]`` (None: all of them)."""
    word, tip, command, always, fields = TOOLS[name]
    part = {} if span is None else {"start": span[0], "end": span[1]}
    owner = paths[0].rpartition("/")[0] if name == "clean_up" else None

    def send(values: dict) -> None:
        win._graph_edit(command, **({"name": owner} if owner else {"channels": paths}), **always, **values, **part)

    if not fields or not ask:
        send({p.key: p.default for p in fields})
        return None
    who = owner or (paths[0] if len(paths) == 1 else f"{len(paths)} channels")
    where = "all keys" if span is None else f"frames {span[0]:g} to {span[1]:g}"
    dlg = SettingsDialog(win, word, f"{tip}. For {who}, {where}.", [(p, p.default) for p in fields], send)
    dlg.open()
    return dlg


def fill(win, menu: QMenu, paths: list[str], span: tuple[float, float] | None) -> QMenu:
    """The Clean Up menu for channels and a stretch of frames."""
    sub = menu.addMenu("Decimate")
    sub.setToolTipsVisible(True)
    owners = {p.rpartition("/")[0] for p in paths}
    person = len(owners) == 1 and next(iter(owners)) in {c.name for c in win.engine.scene.characters}
    for name, (word, tip, _command, _always, fields) in TOOLS.items():
        if name == "clean_up" and not person:
            continue
        a = sub.addAction(word + ("…" if fields else ""), lambda n=name: run(win, n, paths, span))
        a.setToolTip(tip)
        a.setEnabled(bool(paths))
    return sub


def path_of(node: str, chan: str) -> str:
    """A channel of Curves or the Dope Sheet the way commands name it. A constraint's: "constraint:<object>/<id>.<setting>"."""
    chan = chan.removeprefix("joint:")
    return f"constraint:{node}/{chan.removeprefix('constraint:')}" if chan.startswith("constraint:") else f"{node}/{chan}"


# -- modifiers -----------------------------------------------------------------------------------------------------------------
NAMES = {"cycles": ("Cycles", "Repeats the keys before the first and after the last"),
         "envelope": ("Envelope", "Fits the curve between a lowest and a highest value that change over time"),
         "function": ("Built-in Function", "A sine, cosine or other wave"),
         "generator": ("Generator", "A polynomial of the frame"),
         "lag": ("Lag", "Trails behind the keys"),
         "limits": ("Limits", "Never below or above these"),
         "noise": ("Noise", "Random shake"),
         "smooth": ("Smooth (Gaussian)", "Evens out shake as it plays; the keys stay as they are"),
         "spring": ("Spring", "Overshoots and wobbles as it settles"),
         "stepped": ("Stepped Interpolation", "Holds each value for a few frames")}  # fmt: skip
WORDS = {"sigma": ("Sigma", "Frames it evens out over"), "width": ("Filter Width", "How many frames it looks to either side"),
         "before": ("Before", "What comes before the first key"), "after": ("After", "What comes after the last key"),
         "before_cycles": ("Before Count", "How many times; 0 for ever"), "after_cycles": ("After Count", "How many times; 0 for ever"),
         "damping": ("Damping", "0.05 swings for long, 1 doesn't swing"), "blend": ("Blend Type", "How it goes together with the keys"),
         "scale": ("Scale", "Frames from one bump to the next; bigger is slower"), "additive": ("Additive", "On top of the keys, not in their place"),
         "blend_in": ("Blend In", "Frames over which it comes in after Start"), "blend_out": ("Blend Out", "Frames over which it goes before End"),
         "influence": ("Influence", "How much of it: 0 none, 1 all"), "step": ("Step Size", "Frames each value is held"),
         "min": ("Minimum", "The lowest value"), "max": ("Maximum", "The highest value"), "min_frame": ("Minimum Frame", "Before it, this frame's value"),
         "max_frame": ("Maximum Frame", "After it, this frame's value"), "start": ("Start", "It does nothing before this frame"),
         "end": ("End", "It does nothing after this frame"), "reference": ("Reference Value", "The middle that Minimum and Maximum are measured from"),
         "points": ("Control Points", "frame min max, one after another, with semicolons: 0 -1 1; 24 -2 2"),
         "coefficients": ("Coefficients", "Numbers with commas: a constant, times the frame, times its square ..."),
         "phase": ("Phase", "Another part of the same noise"), "seed": ("Seed", "Another noise")}  # fmt: skip
EXTRAPOLATION = {"hold": "Constant", "linear": "Linear", "cycle": "Cycle", "cycle_offset": "Cycle with Offset", "bounce": "Cycle Mirrored"}
STRETCH = ("influence", "start", "end", "blend_in", "blend_out")


def _prop(type_: str, key: str) -> PropDef:
    row: Any = {**M.COMMON, **M.FIELDS[type_]}[key]
    kind, default, lo, hi = row
    word, tip = WORDS.get(key, (key.replace("_", " ").title(), NAMES[type_][1]))
    if key == "frames":
        word, tip = ("Frames", "How far it trails behind") if type_ == "lag" else ("Swing", "Frames one swing takes")
    if isinstance(kind, tuple):
        return choice(key, word, tip, default, kind)
    if kind == "yes":
        return yes(key, word, tip, default)
    if kind == "whole":
        return whole(key, word, tip, default, int(lo), int(hi))
    if kind == "number" and default is not None:
        return number(key, word, tip, default, lo, hi, 3, 0.1)
    return PropDef(key, word, "OBJECT", "Curves", "text", "", "none", help=tip + (". Empty: none" if kind == "number" else ""), most=20000)


def _text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return "; ".join(" ".join(f"{x:g}" for x in p) for p in v) if v and isinstance(v[0], (list, tuple)) else ", ".join(f"{x:g}" for x in v)
    return f"{v:g}"


def _read(kind: str, text: str):
    """What was typed: a number (or none), numbers or points. ValueError when it is none of them."""
    if kind == "number":
        return float(text) if text.strip() else None
    if kind == "numbers":
        return [float(x) for x in text.replace(",", " ").split()]
    return [[float(x) for x in p.replace(",", " ").split()] for p in text.split(";") if p.strip()]


class ModifierPanel(QScrollArea):
    """The modifiers of the channel chosen in Curves, first to last, and how it goes on past its keys."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setObjectName("curveModifiers")
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedWidth(270)
        self.shown: tuple | None = None
        self.opened: set[tuple[str, int]] = set()

    def channel(self) -> str | None:
        ed = self.win.curves
        return ed.selected[0] if ed.selected else next(iter(ed.channels), None)

    def refresh(self) -> None:
        """Fill it in again when the channel, or what is on it, is another."""
        if self.isHidden():
            return
        ed, chan = self.win.curves, self.channel()
        how = (ed.channels.get(chan) or {}).get("how") or {} if chan else {}
        now = (ed.node, chan, repr(how))
        if now == self.shown:
            return
        self.shown = now
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        if ed.node is None or chan is None:
            hint = QLabel("Select a keyed channel")
            hint.setWordWrap(True)
            lay.addWidget(hint)
        else:
            self._fill(lay, path_of(ed.node, chan), how)
        lay.addStretch(1)
        old = self.takeWidget()  # (setWidget would delete it at once, under the field that called this)
        self.setWidget(page)
        if old is not None:
            old.hide()
            old.deleteLater()

    def _fill(self, lay: QVBoxLayout, path: str, how: dict) -> None:
        mods = [dict(m) for m in how.get("modifiers") or []]
        title = QLabel(path.rpartition("/")[2])
        title.setToolTip(path)
        lay.addWidget(title)
        past = QComboBox()
        past.setAccessibleName("Extrapolation")
        past.setToolTip("What it does before its first key and after its last")
        for k in C.EXTRAPOLATIONS:
            past.addItem(EXTRAPOLATION[k], k)
        past.setCurrentIndex(past.findData(how.get("extrapolation", "hold")))
        past.activated.connect(lambda _i: self.win._graph_edit("anim_set_channel", path=path, extrapolation=past.currentData()))
        line = QHBoxLayout()
        line.addWidget(QLabel("Extrapolation"))
        line.addWidget(past, 1)
        lay.addLayout(line)
        for i, m in enumerate(mods):
            lay.addWidget(self._one(path, mods, i, m))
        add = QPushButton("Add Modifier")
        menu = QMenu(add)
        menu.setToolTipsVisible(True)
        for t, (word, tip) in sorted(NAMES.items(), key=lambda x: x[1][0]):
            menu.addAction(word, lambda t=t: self._send(path, [*mods, {"type": t}])).setToolTip(tip)
        add.setMenu(menu)
        self.add_menu = menu
        lay.addWidget(add)

    def _send(self, path: str, mods: list[dict]) -> None:
        self.win._graph_edit("anim_set_channel", path=path, modifiers=mods)

    def _one(self, path: str, mods: list[dict], i: int, m: dict) -> QWidget:
        t = m["type"]
        box = QWidget()
        box.setObjectName(f"modifier_{i}_{t}")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.setSpacing(4)

        def change(key: str, value) -> None:
            new = dict(m)
            kind = {**M.COMMON, **M.FIELDS[t]}[key][0]
            if value is not None and kind in ("number", "numbers", "points") and isinstance(value, str):
                try:
                    value = _read(kind, value)
                except ValueError:
                    self.win.notice(f"{_prop(t, key).label}: {_prop(t, key).help}", 5000)
                    self.shown = None
                    return
            if value is None:
                new.pop(key, None)
            else:
                new[key] = value
            self._send(path, [*mods[:i], new, *mods[i + 1:]])

        head = QHBoxLayout()
        on = QCheckBox(NAMES[t][0])
        on.setChecked(not m.get("mute"))
        on.setToolTip("Off: it does nothing for now")
        on.clicked.connect(lambda yes_: change("mute", not yes_))
        head.addWidget(on, 1)
        if len(mods) > 1:
            up = _button("↑", "Moves this modifier earlier in the stack", lambda: self._send(path, [*mods[:i - 1], m, mods[i - 1], *mods[i + 1:]]))
            up.setEnabled(i > 0)
            head.addWidget(up)
        head.addWidget(_button("×", "Remove", lambda: self._send(path, [*mods[:i], *mods[i + 1:]])))
        lay.addLayout(head)
        for key in M.FIELDS[t]:
            lay.addWidget(self._row(m, t, key, change))
        more = QWidget()
        ml = QVBoxLayout(more)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(4)
        for key in STRETCH:
            ml.addWidget(self._row(m, t, key, change))
        b = _button("Influence and Frame Range", "Influence, and the frame range it covers", lambda: None)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        b.setCheckable(True)
        b.setChecked((path, i) in self.opened)

        def show(yes_: bool) -> None:
            b.setArrowType(Qt.ArrowType.DownArrow if yes_ else Qt.ArrowType.RightArrow)
            more.setVisible(yes_)
            (self.opened.add if yes_ else self.opened.discard)((path, i))

        show(b.isChecked())
        b.toggled.connect(show)
        lay.addWidget(b)
        lay.addWidget(more)
        return box

    @staticmethod
    def _row(m: dict, t: str, key: str, change) -> PropRow:
        p = _prop(t, key)
        v = M.of(m, key)
        row = PropRow(p, _text(v) if p.kind == "text" else v, key in m, key, change)
        row.setToolTip(p.help)
        row.editor.setAccessibleName(p.label)
        return row


def _button(text: str, tip: str, slot) -> QToolButton:
    b = QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setAccessibleName(tip.partition(":")[0])
    b.clicked.connect(lambda _on=False: slot())
    return b


__all__ = ["TOOLS", "ModifierPanel", "SettingsDialog", "fill", "path_of", "run"]
