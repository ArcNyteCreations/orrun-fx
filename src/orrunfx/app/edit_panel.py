# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit mode's edit box: the selection, its live readouts, the op it made and the Field Edit op list.

It takes the object edit box's place while Edit mode is on (the same glass, the same leader rules): the title says
what is selected ("3 faces of hull"), the readouts under it are live values (wall thickness, inside-corner stress,
size), drawn in signal cyan because they are live data; nothing else in the box is cyan. Under them the active op's
value scrubs like any edit box field, with a Key button for the Timeline. The op list names every op of the Field
Edit node with its state as a word and a glyph (never colour alone): ok, moved, red, blocked, off, rolled back.
A row's menu repairs it (rebind to the nearest feature, disable, move, remove, roll back to here, insert here).
When an edit turned a primitive into a poly cage (M2), a badge says so and Back to Parametric turns that op off:
the shape is its box or cylinder again, and the ops that needed the cage wait (blocked) until it is back on.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QMenu, QVBoxLayout, QWidget

from ..core.params import ParamSpec
from .stage.components import GlassFrame, StageButton, ui_font
from .stage.editbox import BOX_W, ScrubField
from .stage.selection import leader, place_box
from .theme import TOKENS

GLYPH = {"ok": "✓", "moved": "↷", "red": "✕", "blocked": "⊘", "off": "–", "rolled back": "↶"}
STATE_COLOUR = {"ok": "text.dim", "moved": "state.warning", "red": "state.error", "blocked": "state.error",
                "off": "text.faint", "rolled back": "text.faint"}  # fmt: skip
OP_WORDS = {"move": "Move", "rotate": "Rotate", "scale": "Scale", "extrude": "Extrude", "inset": "Inset",
            "bevel": "Bevel", "loopcut": "Loop cut", "rip": "Rip", "fill": "Grid fill", "delete": "Delete",
            "cage": "Cage", "knife": "Knife", "bridge": "Bridge", "slide": "Edge slide", "merge": "Merge",
            "dissolve": "Dissolve", "spin": "Spin", "crease": "Crease"}  # fmt: skip
# the value each op's scrub field shows: (label, unit, factor from the stored value, spec)
VALUE = {
    "move": ("Distance", "mm", 1000.0, ParamSpec("Distance", "mm", -10000, 10000, -50, 50, 0.5, 2)),
    "extrude": ("Depth", "mm", 1000.0, ParamSpec("Depth", "mm", -10000, 10000, -50, 50, 0.5, 2)),
    "inset": ("Depth", "mm", 1000.0, ParamSpec("Depth", "mm", -10000, 10000, -50, 50, 0.5, 2)),
    "bevel": ("Radius", "mm", 1000.0, ParamSpec("Radius", "mm", 0, 10000, 0, 20, 0.1, 2)),
    "loopcut": ("Cuts", "", 1.0, ParamSpec("Cuts", "", 1, 64, 1, 8, 1, 0, integer=True)),
    "slide": ("Slide", "", 1.0, ParamSpec("Slide", "", -0.99, 0.99, -0.99, 0.99, 0.01, 2)),
    "spin": ("Angle", "°", 1.0, ParamSpec("Angle", "°", -359.0, 359.0, -180, 180, 1.0, 1)),
    "crease": ("Weight", "", 1.0, ParamSpec("Weight", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2)),
}
MAX_ROWS = 8  # the op list shows the last rows; the Graph's Field Edit node holds all of them


def _rgb(key: str) -> str:
    return str(TOKENS[key])


def _short(name: str, most: int = 22) -> str:
    """A long feature name (a cage's op-made faces: hull.hull_edit:3#0|hull.hull_edit:6#0) cut in the middle."""
    return name if len(name) <= most else name[: most // 2 - 1] + "…" + name[-(most // 2 - 1):]


class EditPanel(GlassFrame):
    """The Edit mode box. ``sync()`` re-reads the mode's selection and the node's ops and places the box."""

    def __init__(self, viewport: QWidget, mode, stage=None):
        super().__init__("chrome", viewport)
        self.setObjectName("stageEditModeBox")
        self.setFixedWidth(BOX_W + 40)
        self.viewport = viewport
        self.mode = mode
        self.stage = stage
        if stage is not None:
            self.backdrop = stage.backdrop
            stage.backdrop.panels.append(self)
        lay = QVBoxLayout(self)
        rim = int(TOKENS["rim.width"]) + 3
        lay.setContentsMargins(rim + 4, rim, rim + 4, rim)
        lay.setSpacing(int(TOKENS["space.1"]))
        head = QHBoxLayout()
        head.setSpacing(int(TOKENS["space.1"]))
        self.title = QLabel("")
        self.title.setObjectName("editBoxTitle")
        self.title.setFont(ui_font("size.md", bold=True))
        self.title.setWordWrap(True)
        self.kind = QLabel("Edit")
        self.kind.setObjectName("editBoxKind")
        self.kind.setFont(ui_font("size.xs"))
        head.addWidget(self.title, 1)
        head.addWidget(self.kind)
        lay.addLayout(head)
        self.readouts = QLabel("")  # live values: cyan (signal), mono
        self.readouts.setObjectName("editModeReadouts")
        self.readouts.setFont(ui_font("size.sm", mono=True))
        self.readouts.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.readouts)
        self.op_row = QWidget(self)
        ol = QGridLayout(self.op_row)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setHorizontalSpacing(int(TOKENS["space.1"]))
        self.op_label = QLabel("")
        self.op_label.setObjectName("editBoxLabel")
        self.op_label.setFont(ui_font("size.xs"))
        ol.addWidget(self.op_label, 0, 0, 1, 2)
        self.scrub: ScrubField | None = None
        self.key_btn = StageButton("Key", "Key this op's value at the current frame (the Timeline shows it)")
        self.key_btn.setObjectName("editModeKey")
        self.key_btn.clicked.connect(self._key)
        ol.addWidget(self.key_btn, 1, 1)
        self._ol = ol
        lay.addWidget(self.op_row)
        self.list_label = QLabel("")
        self.list_label.setObjectName("editBoxLabel")
        self.list_label.setFont(ui_font("size.xs"))
        lay.addWidget(self.list_label)
        self.why = QLabel("")  # the first op that needs a fix, and why (the row's word says the state)
        self.why.setObjectName("editModeWhy")
        self.why.setFont(ui_font("size.xs"))
        self.why.setWordWrap(True)
        self.why.setStyleSheet(f"color: {_rgb('state.error')};")
        lay.addWidget(self.why)
        self.rows = QWidget(self)
        self.rows_lay = QVBoxLayout(self.rows)
        self.rows_lay.setContentsMargins(0, 0, 0, 0)
        self.rows_lay.setSpacing(2)
        lay.addWidget(self.rows)
        acts = QHBoxLayout()
        acts.setSpacing(int(TOKENS["space.1"]))
        self.expand_btn = StageButton("Expand", "Split the op list into one Field Edit node per op (Collapse joins them)")
        self.expand_btn.clicked.connect(lambda: self._send("field_edit_expand"))
        self.collapse_btn = StageButton("Collapse", "Join a chain of Field Edit nodes back into one")
        self.collapse_btn.clicked.connect(lambda: self._send("field_edit_collapse"))
        self.insert_btn = StageButton("", "Where the next op goes in the list. Click: back to the end")
        self.insert_btn.clicked.connect(self._insert_end)
        self.cage_badge = QLabel("")  # a promoted primitive says so in words (never colour alone)
        self.cage_badge.setObjectName("editModeCageBadge")
        self.cage_badge.setFont(ui_font("size.xs"))
        self.cage_badge.setWordWrap(True)
        lay.insertWidget(lay.count(), self.cage_badge)
        self.param_btn = StageButton("Back to Parametric", "Turn the cage op off: the shape is its primitive again and "
                                     "the ops that needed the cage wait until it is back on (Enable)")  # fmt: skip
        self.param_btn.setObjectName("editModeBackToParametric")
        self.param_btn.clicked.connect(self._back_to_parametric)
        self._cage_op: int | None = None
        for b in (self.expand_btn, self.collapse_btn, self.insert_btn, self.param_btn):
            acts.addWidget(b)
        acts.addStretch(1)
        lay.addLayout(acts)
        self._ops: dict | None = None
        self._op_key = None
        self.line = None
        self.hide()

    # -- reading -----------------------------------------------------------------------------------------
    def _engine(self):
        return self.mode.win.engine

    def _frame(self) -> float:
        return float(self.mode.win.slider.value())

    def ops(self) -> dict | None:
        en = self.mode.edit_node()
        if en is None:
            return None
        try:
            return self._engine().field_edit_ops(en, frame=self._frame())
        except Exception:  # noqa: BLE001 - a node mid-edit; the box shows nothing for it
            return None

    def _readouts(self) -> str:
        sel = self.mode.selection
        node = self.mode.node()
        if not sel or node is None:
            return ""
        try:
            rows = self._engine().field_measure(node, sel[:4], frame=self._frame())["readouts"]
        except Exception:  # noqa: BLE001 - a name gone stale between the selection and this read
            return ""
        cyan, dim = _rgb("signal"), _rgb("text.dim")
        out = []
        for r in rows:
            bits = []
            if "wall" in r and r["wall"] is not None:
                bits.append(f"wall <span style='color:{cyan}'>{r['wall'] * 1000:.2f} mm</span>")
            if "stress_kt" in r and r.get("inside_corner"):
                bits.append(f"stress ×<span style='color:{cyan}'>{r['stress_kt']:.1f}</span>")
            if "length" in r:
                bits.append(f"length <span style='color:{cyan}'>{r['length'] * 1000:.1f} mm</span>")
            if "size" in r:
                bits.append("size <span style='color:{}'>{}</span> mm".format(
                    cyan, " × ".join(f"{v * 1000:.1f}" for v in r["size"])))
            if bits:
                name = r["name"] if len(rows) > 1 else ""
                out.append((f"<span style='color:{dim}'>{name}</span> " if name else "") + " · ".join(bits))
        return "<br>".join(out)

    # -- showing -----------------------------------------------------------------------------------------
    def sync(self) -> None:
        m = self.mode
        if m.mode != "edit":
            self.hide()
            return
        self.title.setText(m.summary().removeprefix("Edit · "))
        self.readouts.setText(self._readouts())
        self.readouts.setVisible(bool(self.readouts.text()))
        data = self.ops()
        self._ops = data
        self._fill_op(data)
        self._fill_rows(data)
        has = data is not None and bool(data["ops"])
        self.expand_btn.setVisible(has)
        self.collapse_btn.setVisible(self._chain())
        at = m.insert_at
        self.insert_btn.setVisible(has and at >= 0)
        self.insert_btn.setText(f"Insert at {at + 1}" if at >= 0 else "")
        self._fill_cage(data)
        self.show()
        self._fit()
        QTimer.singleShot(0, self, self._fit)  # new rows lay out on the next tick: fit again then

    def _fit(self) -> None:
        """Size the box to its contents at its fixed width (wrapped readouts and the cage badge need the height
        for that width, which adjustSize alone misses), then place it."""
        lay = self.layout()
        if not self.isVisible() or lay is None:
            return
        h = lay.totalHeightForWidth(self.width())
        if h > 0 and h != self.height():
            self.setFixedHeight(h)
        self.place()

    def _fill_cage(self, data) -> None:
        """The badge and Back to Parametric for the selection's shape when an op turned it into a cage."""
        from ..fields import features as F

        self._cage_op = None
        owners = {F.owners_of(n)[0] for n in self.mode.selection[:64]}
        if data and data["ops"]:
            for i, op in enumerate(data["ops"]):
                if op["op"] == "cage" and op.get("on", True) and (op["target"] in owners or not owners):
                    self._cage_op = i
        names = [op["target"] for op in (data or {}).get("ops", []) if op["op"] == "cage" and op.get("on", True)]
        self.cage_badge.setText(f"Cage: {', '.join(names)} (box-modelled; Ctrl+Z or Back to Parametric undoes it)"
                                if names else "")  # fmt: skip
        self.cage_badge.setVisible(bool(names))
        self.param_btn.setVisible(self._cage_op is not None)

    def _back_to_parametric(self) -> None:
        if self._cage_op is not None:
            self._send("field_edit_repair", index=self._cage_op, action="disable")

    def _chain(self) -> bool:
        en = self.mode.edit_node()
        if en is None:
            return False
        g = self._engine().scene.graph
        return any(lk["to"] == en and g["nodes"].get(lk["from"], {}).get("type") == "field_edit" for lk in g["links"])

    def _fill_op(self, data) -> None:
        i = self.mode.active_op
        op = data["ops"][i] if data and i is not None and 0 <= i < len(data["ops"]) else None
        self.op_row.setVisible(op is not None and op["op"] in VALUE)
        if op is None or op["op"] not in VALUE:
            return
        label, _unit, k, spec = VALUE[op["op"]]
        raw = op.get("count", 1) if op["op"] == "loopcut" else op.get("value", 0.0)
        if isinstance(raw, list):  # a part move: no single number
            self.op_row.setVisible(False)
            return
        self.op_label.setText(f"Op {i + 1} · {OP_WORDS[op['op']]} {_short(op['target'])}  ·  {label}"
                              + (f"  {spec.unit}" if spec.unit else ""))
        key = (op["id"], op["op"])
        if self.scrub is None or key != self._op_key:
            if self.scrub is not None:
                self.scrub.flush()
                self.scrub.hide()
                self.scrub.deleteLater()
            self.scrub = ScrubField(spec, float(raw) * k, label, self.op_row)
            self.scrub.committed.connect(self._commit)
            self._ol.addWidget(self.scrub, 1, 0)
            self._op_key = key
        else:
            self.scrub.set_value(float(raw) * k)
        keyed = bool(op.get("keys"))
        self.key_btn.setText("Keyed" if keyed else "Key")
        self.key_btn.setToolTip("This value has keys on the Timeline; click to key it at this frame too" if keyed
                                else "Key this op's value at the current frame (the Timeline shows it)")

    def _fill_rows(self, data) -> None:
        while self.rows_lay.count():
            item = self.rows_lay.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.hide()
                w.deleteLater()
        if not data or not data["ops"]:
            self.why.setVisible(False)
            self.list_label.setText("No edits yet: E extrude, I inset, Ctrl+B bevel, Ctrl+R loop cut, G move")
            return
        c = data["counts"]
        bad = c.get("red", 0) + c.get("blocked", 0)
        self.list_label.setText(f"{self.mode.edit_node()} · {len(data['ops'])} ops"
                                + (f" · {bad} need a fix" if bad else ""))
        rep = {r["index"]: r for r in data["report"]}
        bad_row = next((r for r in data["report"] if r["status"] in ("red", "blocked")), None)
        self.why.setText(f"Op {bad_row['index'] + 1} {bad_row['status']}: {bad_row['reason']}. Right-click it to "
                         "repair" if bad_row else "")
        self.why.setVisible(bad_row is not None)
        start = max(0, len(data["ops"]) - MAX_ROWS)
        for i in range(start, len(data["ops"])):
            op = data["ops"][i]
            row = rep.get(i, {"status": "off", "reason": ""})
            st = row["status"]
            b = StageButton("", f"Op {i + 1}: {st}" + (f": {row['reason']}" if row.get("reason") else "")
                            + ". Click: show it; right-click: repair")  # fmt: skip
            b.setObjectName("editModeOp")
            b.setText(f"{GLYPH[st]} {i + 1} {OP_WORDS[op['op']]} {_short(op['target'])}  ·  {st}")
            b.setStyleSheet(f"color: {_rgb(STATE_COLOUR[st])}; text-align: left;")
            b.setCheckable(True)
            b.setChecked(i == self.mode.active_op)
            b.setAccessibleName(f"Op {i + 1} {OP_WORDS[op['op']]} {op['target']}, {st}")
            b.clicked.connect(lambda _=False, k=i: self._pick(k))
            b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda _p, k=i: self.repair_menu(k).popup(QCursor.pos()))
            self.rows_lay.addWidget(b)

    def place(self) -> None:
        if self.property("docked"):  # on the sidebar's Tool page (stage/sidebar.py lays it)
            return
        st = self.stage
        v = self.viewport
        if st is not None:
            free = QRect(QPoint(st.left_x(), st.top_y()), QPoint(st.right_x(), st.floor_y()))
            blocked = [r.adjusted(-8, -8, 8, 8) for r in st.slots().values()]
        else:
            free, blocked = v.rect().adjusted(8, 8, -8, -8), []
        target = self.mode.selection_rect()
        whole = self.mode.model_rect()  # keep clear of the whole model where there is room, not only the selection
        pl = place_box(target, self.size(), free, blocked + ([whole.toAlignedRect()] if whole is not None else []))
        if pl.side == "park" and whole is not None:  # no room beside the model: beside the selection then
            pl = place_box(target, self.size(), free, blocked)
        if self.pos() != pl.rect.topLeft():
            self.move(pl.rect.topLeft())
        self.raise_()
        a = QPointF(self.geometry().left(), self.geometry().center().y())
        if target is not None and target.center().x() > self.geometry().center().x():
            a = QPointF(self.geometry().right() + 1, self.geometry().center().y())
        self.line = leader(a, target, QRectF(self.geometry())) if target is not None else None

    # -- acting ------------------------------------------------------------------------------------------
    def _send(self, cmd: str, **args) -> None:
        en = self.mode.edit_node()
        if en is not None:
            self.mode.win.send_args(cmd, {"node": en, **args})

    def _commit(self, shown: float) -> None:
        i = self.mode.active_op
        data = self._ops
        if i is None or not data or i >= len(data["ops"]):
            return
        op = data["ops"][i]
        _label, _unit, k, _spec = VALUE[op["op"]]
        key = "count" if op["op"] == "loopcut" else "value"
        val = int(round(shown)) if key == "count" else shown / k
        self._send("field_edit_set", index=i, changes={key: val}, frame=self._frame())

    def _key(self) -> None:
        i = self.mode.active_op
        if i is not None:
            self._send("field_edit_key", index=i, frame=self._frame())

    def _pick(self, i: int) -> None:
        self.mode.active_op = i
        data = self._ops
        if data and i < len(data["ops"]):
            row = next((r for r in data["report"] if r["index"] == i), None)
            name = (row or {}).get("resolved") or data["ops"][i]["target"]
            self.mode.select([name] if "." in name or "|" in name else [name], "set")
        self.sync()

    def _insert_end(self) -> None:
        self.mode.insert_at = -1
        self.sync()

    def repair_menu(self, i: int) -> QMenu:
        """The repair menu of op ``i`` (a red op's fixes come first)."""
        data = self._ops or {"ops": [], "report": [], "rollback": -1}
        row = next((r for r in data["report"] if r["index"] == i), {"status": "ok"})
        op = data["ops"][i] if i < len(data["ops"]) else {}
        m = QMenu(self)
        if row["status"] in ("red", "moved"):
            m.addAction("Rebind to the Nearest Feature", lambda: self._send("field_edit_repair", index=i,
                                                                            action="rebind", frame=self._frame()))
        off = op.get("on", True) is False
        m.addAction("Enable" if off else "Disable",
                    lambda: self._send("field_edit_repair", index=i, action="enable" if off else "disable"))
        if i > 0:
            m.addAction("Move Up", lambda: self._send("field_edit_repair", index=i, action="move", to=i - 1))
        if i < len(data["ops"]) - 1:
            m.addAction("Move Down", lambda: self._send("field_edit_repair", index=i, action="move", to=i + 1))
        m.addAction("Insert the Next Op Here", lambda: self._set_insert(i))
        if data.get("rollback", -1) == i:
            m.addAction("Clear the Rollback",
                        lambda: self._send("field_edit_repair", index=i, action="clear_rollback"))
        else:
            m.addAction("Roll Back from Here",
                        lambda: self._send("field_edit_repair", index=i, action="rollback"))
        m.addSeparator()
        m.addAction("Remove", lambda: self._send("field_edit_repair", index=i, action="remove"))
        return m

    def _set_insert(self, i: int) -> None:
        self.mode.insert_at = i
        self.mode.win.notice(f"The next op goes in at {i + 1} (the box's Insert button puts it back at the end)", 4000)
        self.sync()
