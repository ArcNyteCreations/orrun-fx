# SPDX-License-Identifier: GPL-3.0-or-later
"""The breathing window (docs/POSING.md, "Breathing"): how a person breathes, on top of whatever pose or motion they are in.

One big slider goes from asleep to gasping. The picture above it is the air in their lungs before and after the playhead, so a held
breath, a sigh or a spoken line shows where it is. The rest is for who wants it: quicker, deeper, more chest or belly, how much shows."""

from __future__ import annotations
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QSlider, QVBoxLayout, QWidget

from ..character import breath as B
from .pose_page import _button, _faint
from .slider_field import NumberBox
from .stage import dialogs as DLG
from .theme import TOKENS
from .widgets import box_up, section_head

BEFORE, AFTER = 4.0, 10.0  # [s] of the picture
HOLD = 3.0  # [s] a new held breath lasts
# dial -> (label, tip, slider units for 1)
KEYED = {"speed": ("Speed", "How often they breathe, beside what the effort asks for", 100), "depth": ("Depth", "How deep each breath is", 100),
         "chest": ("Belly or Chest", "-100%: all in the belly. 0: as people do. 100%: all in the chest", 100)}  # fmt: skip
PLAIN = {"uneven": ("Unevenness", "How much one breath differs from the next", 100), "body": ("Body Movement", "How far ribs, belly and shoulders move", 100),
         "face": ("Face Movement", "How far the mouth opens and the nostrils flare when they breathe hard", 100)}  # fmt: skip


class Lungs(QWidget):
    """The air in the lungs round the playhead."""

    def __init__(self):
        super().__init__()
        self.setObjectName("breath_picture")
        self.setMinimumHeight(110)
        self.setAccessibleName("The air in their lungs, before and after the playhead")
        self.t, self.v = np.zeros(0), np.zeros(0)
        self.now, self.marks = 0.0, []

    def show_track(self, track, now: float) -> None:
        self.now = now
        self.t = np.linspace(now - BEFORE, now + AFTER, 420)
        self.v = np.array([track.litres(x)[0] if x >= 0 else np.nan for x in self.t]) if track is not None else np.zeros(0)
        self.marks = [] if track is None else [(a, b, k) for a, b, k in track.said if b > self.t[0] and a < self.t[-1]]
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        x = lambda t: (t - self.now + BEFORE) / (BEFORE + AFTER) * w  # noqa: E731
        for a, b, kind in self.marks:
            c = QColor(TOKENS["accent"] if kind == "speak" else TOKENS["rig.middle"])
            c.setAlphaF(0.18)
            r = QRectF(x(a), 0, max(x(b) - x(a), 3), h)
            p.fillRect(r, c)
            p.setPen(QColor(TOKENS["text.dim"]))
            p.drawText(r.adjusted(4, 2, 60, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, {"speak": "Talking", "sigh": "Sigh"}.get(kind, "Held"))
        if len(self.v):
            top = max(1.0, float(np.nanmax(self.v)) * 1.15)
            low = min(-0.1, float(np.nanmin(self.v)) * 1.2)
            y = lambda v: h - 6 - (v - low) / (top - low) * (h - 28)  # noqa: E731
            path, on = QPainterPath(), False
            for t, v in zip(self.t, self.v, strict=True):
                if np.isnan(v):
                    continue
                q = QPointF(x(t), y(v))
                path.lineTo(q) if on else path.moveTo(q)
                on = True
            p.setPen(QPen(QColor(TOKENS["rig.left"]), 2))
            p.drawPath(path)
        p.setPen(QPen(QColor(TOKENS["text"]), 1))
        p.drawLine(QPointF(x(self.now), 0), QPointF(x(self.now), h))


class BreathWindow(DLG.StageDialog):
    def __init__(self, win):
        super().__init__(win, "pose_hlt")
        self.win = win
        self.setObjectName("breath_window")
        self.setModal(False)
        self.setWindowTitle("Breathing")
        self.name: str | None = None
        self.got: dict = {}
        self.sliders: dict[str, QSlider] = {}
        self.values: dict[str, NumberBox] = {}
        self.keys: dict[str, Any] = {}
        self._build()
        self.resize(560, 640)
        win.slider.valueChanged.connect(lambda _v: self.isVisible() and self.reload())

    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 4, 12, 12)
        lay.setSpacing(8)
        self.note = _faint()
        lay.addWidget(self.note)
        self.page = QWidget()
        lay.addWidget(self.page, 1)
        v = QVBoxLayout(self.page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        self.on = QCheckBox("Breathing")
        self.on.setObjectName("breath_on")
        self.on.setToolTip("Ribs, belly, shoulders, muscles, fat and clothes move with every breath, on top of any pose or motion")
        self.on.clicked.connect(lambda x: self._send(on=bool(x)))
        self.says = _faint()
        self.says.setWordWrap(False)
        row = QHBoxLayout()
        row.addWidget(self.on)
        row.addStretch(1)
        row.addWidget(self.says)
        v.addLayout(row)
        self.lungs = Lungs()
        v.addWidget(self.lungs)
        v.addWidget(section_head("Exertion"))
        g = QGridLayout()
        g.setColumnStretch(1, 1)
        g.setHorizontalSpacing(8)
        self._row(g, 0, "effort", "Effort", "From asleep to gasping", 0, 100, key=True)
        v.addLayout(g)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.words = {}
        for e, word in B.WORDS.items():
            b = self.words[word] = _button(word, f"{word}: {round(B.rate(e))} breaths a minute", lambda _on=False, e=e: self._send(effort=e), f"breath_{word.lower()}", False)
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        self.running = QCheckBox("Exertion from Running")
        self.running.setObjectName("breath_running")
        self.running.setToolTip("How fast and how long they have been going raises the effort by itself, and standing still brings it down again")
        self.running.clicked.connect(lambda x: self._send(running=bool(x)))
        row.addWidget(self.running)
        row.addSpacing(12)
        g = QGridLayout()
        g.setColumnStretch(1, 1)
        self._row(g, 0, "tiring", "Rate", "Left: as in life, about a minute of running. Right: within seconds, for a short shot", 0, 100)
        row.addLayout(g, 1)
        v.addLayout(row)
        v.addWidget(section_head("At Current Frame"))
        row = QHBoxLayout()
        row.setSpacing(4)
        self.hold_full = _button("Hold Breath", f"They breathe in and hold it from here, for {HOLD:g} seconds", lambda: self._mark("full"), "breath_hold")
        self.hold_empty = _button("Hold Breath (Empty Lungs)", f"They breathe out and wait from here, for {HOLD:g} seconds", lambda: self._mark("empty"), "breath_hold_empty")
        self.sigh = _button("Sigh", "One deep breath, released slowly", lambda: self._mark("sigh"), "breath_sigh")
        self.end = _button("Hold to Current Frame", "The held breath before the playhead lasts until the playhead", self._until, "breath_until")
        self.off = _button("Remove", "Take the held breath or the sigh at the playhead away", self._take_off, "breath_take_off")
        for b in (self.hold_full, self.hold_empty, self.sigh, self.end, self.off):
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        v.addWidget(section_head("Breathing Style"))
        g = QGridLayout()
        g.setColumnStretch(1, 1)
        g.setHorizontalSpacing(8)
        for i, (k, (label, tip, n)) in enumerate((*KEYED.items(), *PLAIN.items())):
            _usual, lo, hi = {**B.DIALS, **B.PLAIN}[k]
            self._row(g, i, k, label, tip, round(lo * n), round(hi * n), key=k in KEYED)
        v.addLayout(g)
        self.hands = QCheckBox("Hands Resting")
        self.hands.setObjectName("breath_hands")
        self.hands.setToolTip("The hands stay where they are while the shoulders rise: hands on knees, on a wall, on a table")
        self.hands.clicked.connect(lambda x: self._send(hands=bool(x)))
        row = QHBoxLayout()
        row.addWidget(self.hands)
        row.addStretch(1)
        row.addWidget(_button("Reset", "Speed, depth and the rest back to a usual person's", self._usual, "breath_usual"))
        v.addLayout(row)
        v.addStretch(1)
        box_up(v)

    def _row(self, g: QGridLayout, i: int, k: str, label: str, tip: str, lo: int, hi: int, key: bool = False) -> None:
        g.addWidget(QLabel(label), i, 0)
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(lo, hi)
        s.setObjectName(f"breath_{k}")
        s.setToolTip(tip)
        s.setAccessibleName(f"{label}: {tip}")
        s.valueChanged.connect(lambda _x: self._slid(k))
        s.sliderReleased.connect(lambda: self._send(**{k: self._value(k)}))
        g.addWidget(s, i, 1)
        self.sliders[k] = s
        n = self.values[k] = NumberBox(s, lambda v: self._ticks(k, v), width=84)
        g.addWidget(n, i, 2)
        if key:
            b = self.keys[k] = _button("Key", f"Key {label.lower()} at the playhead, so that it changes through the shot", lambda _on=False: self._key(k), f"breath_key_{k}", False)
            g.addWidget(b, i, 3)

    # -- values ---------------------------------------------------------------------------------------------------------
    def _value(self, k: str) -> float:
        x = self.sliders[k].value() / 100
        return float(np.exp(x * np.log(20.0))) if k == "tiring" else x

    @staticmethod
    def _ticks(k: str, v: float) -> float:
        """The slider's value for a typed number: a share in percent, or how many times the usual."""
        return v if k in ("uneven", "effort", "chest") else 100 * (np.log(max(v, 1e-6)) / np.log(20.0) if k == "tiring" else v)

    def _text(self, k: str) -> str:
        v = self._value(k)
        if k == "effort":
            return B.word(v)
        if k == "chest":
            return f"{v:+.0%}" if abs(v) >= 0.005 else "0%"  # signed, so that typing over it means what it shows
        return f"{v:.0%}" if k == "uneven" else "Default" if abs(v - 1) < 0.005 else f"{v:.2g} times"

    def _slid(self, k: str) -> None:
        self.values[k].setText(self._text(k))
        if not self.sliders[k].isSliderDown():  # an arrow key or a click beside the handle
            self._send(**{k: self._value(k)})

    def _frame(self) -> float:
        return float(self.win.slider.value())

    def _send(self, **what) -> None:
        if self.name is not None:
            self.win._graph_edit("character_breathing", name=self.name, frame=self._frame(), **{"on": self.got.get("on", False) or "on" not in what, **what})

    def _key(self, k: str) -> None:
        keyed = self.got.get("keyed", {}).get(k, [])
        if any(abs(x - self._frame()) < 0.5 for x in keyed) and len(keyed) == 1:
            self._send(unkey=[k])
        else:
            self._send(key=True, **{k: self.got["settings"][k]})

    def _usual(self) -> None:
        self._send(**{k: usual for k, (usual, _lo, _hi) in {**B.DIALS, **B.PLAIN}.items() if k not in ("effort", "tiring")}, unkey=list(KEYED), hands=False)

    # -- held breaths and sighs --------------------------------------------------------------------------------------------
    def _mark(self, kind: str) -> None:
        if not self.got:
            return
        f, s = self._frame(), self.got["settings"]
        if kind == "sigh":
            self._send(sighs=[*s["sighs"], f])
            return
        end = f + HOLD * float(self.win.engine.scene.settings.fps)
        self._send(holds=sorted([*(h for h in s["holds"] if h[1] <= f or h[0] >= end), [f, end, kind]]))

    def _held(self) -> list | None:
        """The held breath the playhead is in, or the last one before it."""
        return next((h for h in reversed(self.got.get("settings", {}).get("holds", [])) if h[0] < self._frame()), None)

    def _until(self) -> None:
        h = self._held()
        if h is not None:
            f = self._frame()
            self._send(holds=[[h[0], f, h[2]] if x is h else x for x in self.got["settings"]["holds"] if x is h or not h[0] < x[0] < f])

    def _take_off(self) -> None:
        f, s, near = self._frame(), self.got.get("settings", {}), 1.5 * float(self.win.engine.scene.settings.fps)
        self._send(holds=[h for h in s.get("holds", []) if not h[0] - 0.5 <= f <= h[1] + 0.5], sighs=[x for x in s.get("sighs", []) if not x - 0.5 <= f <= x + near])

    # -- whose ------------------------------------------------------------------------------------------------------------
    def open(self, name: str | None = None) -> None:
        self.show()
        self.pick(name)
        self.raise_()

    def pick(self, name: str | None) -> None:
        self.name = name if any(c.name == name for c in self.win.engine.scene.characters) else None
        self.reload()

    def reload(self) -> None:
        c = next((c for c in self.win.engine.scene.characters if c.name == self.name), None)
        try:
            self.got = self.win.engine.breathing_at(self.name, self._frame()) if c is not None else {}
        except Exception as e:  # noqa: BLE001 - a body without a skeleton that breathes
            self.got, c = {}, None
            self.note.setText(str(e))
        else:
            self.note.setText("Pick a person to set how they breathe.")
        self.page.setVisible(c is not None)
        self.note.setVisible(c is None)
        self.setWindowTitle(f"{self.name}: Breathing" if c is not None else "Breathing")
        if c is None:
            return
        got, s = self.got, self.got["settings"]
        self.on.setChecked(got["on"])
        self.running.setChecked(s["running"])
        self.hands.setChecked(s["hands"])
        for k, slider in self.sliders.items():
            if not slider.isSliderDown():
                with QSignalBlocker(slider):
                    slider.setValue(round(100 * (np.log(max(s[k], 1.0)) / np.log(20.0) if k == "tiring" else s[k])))
                self.values[k].setText(self._text(k))
        self.sliders["tiring"].setEnabled(s["running"])
        for k, b in self.keys.items():
            keyed = got["keyed"].get(k, [])
            b.setText("Keyed" if keyed else "Key")
            b.setChecked(any(abs(x - self._frame()) < 0.5 for x in keyed))
        for word, b in self.words.items():
            b.setChecked(got["on"] and word == B.word(s["effort"]))
        h = self._held()
        self.end.setEnabled(h is not None)
        f = self._frame()
        self.off.setEnabled(any(a - 0.5 <= f <= b + 0.5 for a, b, _k in s["holds"]) or any(x - 0.5 <= f <= x + 1.5 * float(self.win.engine.scene.settings.fps) for x in s["sighs"]))
        self.says.setText("Off" if not got["on"] else "Talking" if got["speaking"] else f"{got['word']}, {got['breaths']:.0f} breaths a minute")
        lim = self.win.rig.lim if self.win.rig.name == self.name else None
        fps = float(self.win.engine.scene.settings.fps)
        self.lungs.show_track(B.track(c, B.height(lim.ch) if lim is not None else self._tall(c)), f / fps)

    @staticmethod
    def _tall(c) -> float:
        from ..solvers.character import load_character

        return B.height(load_character(c))


__all__ = ["BreathWindow", "Lungs"]
