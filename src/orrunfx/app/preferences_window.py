# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit > Preferences (Ctrl+,): every setting of app/prefs.py, by section or by a search over all of them. A setting changes at once;
the arrow beside a changed one puts it back. The rows are drawn from the list in prefs.py, so a new setting needs no code here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QColor, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import keymap as KM
from . import prefs as P
from . import prefs_names as N
from . import theme as T
from .icons import icon
from .stage import dialogs as DLG
from .widgets import RealSpinBox, WholeSpinBox

FIELD_W = 260
CONTEXT_WORDS = {
    "window": "Everywhere", "viewport": "View: Object Mode", "viewport.model": "View: Modeling", "viewport.edit": "View: Edit Mode",
    "viewport.parts": "View: Parts Mode", "viewport.rig": "View: Rig Mode", "viewport.sculpt": "View: Sculpt Mode", "viewport.pose": "View: Pose Mode", "viewport.paint": "View: Texture Paint",
    "viewport.groom": "View: Groom", "viewport.cloth": "View: Cloth", "node_editor": "Node Editor", "scene_map": "Scene Map", "timeline": "Timeline",
    "graph_editor": "Graph Editor", "pattern": "Pattern", "spreadsheet": "Spreadsheet", "outliner": "Object List", "palette": "Search",
}
COLOUR_GROUPS = {"bg": "Background", "text": "Text", "border": "Borders", "accent": "Accent", "state": "States", "button": "Buttons", "socket": "Node Sockets",
                 "wire": "Node Wires", "node": "Nodes", "panel": "Panels", "card": "Boxes", "slider": "Sliders", "axis": "Axes"}


class _NoWheel(QObject):
    """A wheel turn over a field scrolls the page: a number or a list changes by the wheel only once it was clicked."""

    def eventFilter(self, obj, e) -> bool:  # noqa: N802 - Qt's name
        if e.type() == QEvent.Type.Wheel and isinstance(obj, QWidget) and not obj.hasFocus():
            e.ignore()
            return True
        return False


def tool(art: str, tip: str, do: Callable[[], Any]) -> QToolButton:
    b = QToolButton()
    b.setAutoRaise(True)
    b.setIcon(icon(art, "text.dim"))
    b.setFixedSize(28, 28)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.clicked.connect(lambda _=False: do())
    return b


class Swatch(QPushButton):
    """A colour to click."""

    def __init__(self, value: str, tip: str):
        super().__init__()
        self.setFixedSize(64, 24)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.show_colour(value)

    def show_colour(self, value: str) -> None:
        self.value = value
        self.setStyleSheet(f"QPushButton {{ background: {value}; border: 1px solid {T.TOKENS['border.strong']}; border-image: none; min-height: 0; padding: 0; margin: 0; }}")


class Row(QObject):
    """One setting: its name, its field and the arrow that puts it back."""

    def __init__(self, page: PreferencesWindow, s: P.Setting):
        super().__init__(page)
        self.page, self.s, self.prefs = page, s, page.prefs
        self._filling = False
        self.mark = QFrame()  # the white bar of a changed setting, as in the sidebar
        self.mark.setFixedWidth(2)
        self.mark.setStyleSheet(f"background: {T.TOKENS['text.hi']};")
        self.name = QLabel(N.setting(s.key))
        self.name.setToolTip(N.tip(s.key))
        self.field = self._field()
        self.field.setObjectName(f"pref:{s.key}")
        self.field.setAccessibleName(N.setting(s.key))
        self.field.setToolTip(N.tip(s.key))
        self.back = tool("loop_back", f"Reset {N.setting(s.key)} to its default", lambda: self.prefs.reset(s.key))
        for w in (self.mark, self.back):  # the fields stay in line whether they show or not
            keep = w.sizePolicy()
            keep.setRetainSizeWhenHidden(True)
            w.setSizePolicy(keep)
        self.show_value()

    def _put(self, value: Any) -> None:
        if self._filling:
            return
        try:
            self.prefs.set(self.s.key, value)
        except ValueError as e:
            self.page.say(str(e))
        self.show_value()

    def _field(self) -> QWidget:
        s, k = self.s, self.s.kind
        if k == "bool":
            w: Any = QCheckBox()
            w.toggled.connect(self._put)
            return w
        if k in ("int", "float"):
            lo, hi = -1e9 if s.lo is None else s.lo, 1e9 if s.hi is None else s.hi
            if k == "int":
                w = WholeSpinBox()
                w.setRange(int(lo), int(hi))
                w.setSingleStep(int(s.step or 1))
            else:
                step = s.step or 0.1
                w = RealSpinBox()
                w.setRange(lo, hi)
                w.setDecimals(0 if step >= 1 and float(s.default).is_integer() and s.unit != "°" else 1 if step >= 0.1 else 2 if step >= 0.01 else 3)
                w.setSingleStep(s.step or 1)
            w.setSuffix(f" {s.unit}" if s.unit and s.unit not in "°×" else s.unit)
            w.setKeyboardTracking(False)
            w.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            w.setAlignment(Qt.AlignmentFlag.AlignRight)
            w.valueChanged.connect(self._put)
        elif k == "choice":
            box = w = QComboBox()
            for o in s.options():
                box.addItem(N.choice(s.key, o), o)
            box.activated.connect(lambda i: self._put(box.itemData(i)))
        else:
            self.edit = QLineEdit()
            self.edit.editingFinished.connect(lambda: self._put(self.edit.text()))
            if k != "path":
                w = self.edit
            else:
                self.edit.setPlaceholderText(str(P.default_folder(s.key)))
                w = QWidget()
                lay = QHBoxLayout(w)
                lay.setContentsMargins(0, 0, 0, 0)
                lay.setSpacing(4)
                lay.addWidget(self.edit, 1)
                lay.addWidget(tool("file_folder", "Choose a folder", self._folder))
        w.setMinimumWidth(FIELD_W)
        w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        w.installEventFilter(self.page.no_wheel)
        return w

    def _folder(self) -> None:
        got = QFileDialog.getExistingDirectory(self.page, N.setting(self.s.key), self.edit.text() or str(P.default_folder(self.s.key)))
        if got:
            self._put(got)

    def show_value(self) -> None:
        self._filling = True
        try:
            v, w, k = self.prefs.get(self.s.key), self.field, self.s.kind
            if isinstance(w, QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                w.setValue(v)
            elif isinstance(w, QComboBox):
                w.setCurrentIndex(max(0, w.findData(v)))
            elif k in ("text", "path"):
                self.edit.setText(v)
        finally:
            self._filling = False
        changed = self.s.key in self.prefs.values
        self.mark.setVisible(changed)
        self.back.setVisible(changed)


class Colours(QWidget):
    """Themes > Custom Colours: every colour of the theme, a swatch each."""

    def __init__(self, page: PreferencesWindow):
        super().__init__()
        self.page, self.prefs = page, page.prefs
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.finder = QLineEdit()
        self.finder.setPlaceholderText("Search Colors")
        self.finder.setMaximumWidth(420)
        self.finder.setClearButtonEnabled(True)
        self.finder.textChanged.connect(self._filter)
        lay.addWidget(self.finder)
        self.rows: dict[str, tuple[QWidget, Swatch, QToolButton]] = {}
        self.heads: dict[str, QLabel] = {}
        keys = [k for k, v in T.FACTORY.items() if isinstance(v, str) and P._HEX.match(v)]
        order = list(COLOUR_GROUPS)
        keys.sort(key=lambda k: (order.index(k.split(".")[0]) if k.split(".")[0] in order else len(order), k))
        for key in keys:
            head = key.split(".")[0]
            if head not in self.heads:
                self.heads[head] = QLabel(COLOUR_GROUPS.get(head, head.title()))
                self.heads[head].setObjectName("prefGroup")
                lay.addWidget(self.heads[head])
            w = QWidget()
            line = QHBoxLayout(w)
            line.setContentsMargins(12, 2, 0, 2)
            word = key[len(head) + 1:].replace(".", " ").replace("_", " ").title() or COLOUR_GROUPS.get(head, head.title())
            name = QLabel(word)
            name.setMinimumWidth(200)
            sw = Swatch(str(T.TOKENS[key]), f"Change {word}")
            sw.clicked.connect(lambda _=False, k=key, word=word: self._ask(k, word))
            back = tool("loop_back", f"Reset {word} to the theme's color", lambda k=key: self.put(k, None))
            line.addWidget(name)
            line.addWidget(sw)
            line.addWidget(back)
            line.addStretch(1)
            lay.addWidget(w)
            self.rows[key] = (w, sw, back)
        self.show_values()

    def _filter(self, text: str) -> None:
        words = text.lower().split()
        seen = set()
        for key, (w, _s, _b) in self.rows.items():
            head = key.split(".")[0]
            on = all(x in f"{key} {COLOUR_GROUPS.get(head, '')}".lower() for x in words)
            w.setVisible(on)
            if on:
                seen.add(head)
        for head, lab in self.heads.items():
            lab.setVisible(head in seen)

    def _ask(self, key: str, word: str) -> None:
        from .widgets import pick_colour

        got = pick_colour(QColor(self.rows[key][1].value), self.page, word)
        if got.isValid():
            self.put(key, got.name())

    def put(self, key: str, value: str | None) -> None:
        own = self.prefs.get("theme.colours")
        own.pop(key, None)
        if value is not None:
            own[key] = value
        self.prefs.set("theme.colours", own)

    def show_values(self) -> None:
        own = self.prefs.get("theme.colours")
        for key, (_w, sw, back) in self.rows.items():
            sw.show_colour(str(T.TOKENS[key]))
            back.setVisible(key in own)


class KeyBox(DLG.StageDialog):
    """Press the new key of an action. A key that is taken is named and not accepted."""

    def __init__(self, parent, k: KM.Key, prefs: P.Preferences):
        super().__init__(parent, "options")
        self.k, self.prefs, self.keys = k, prefs, None
        self.setWindowTitle(k.action)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 8, 16, 12)
        lay.setSpacing(8)
        self.shown = QLabel("Press the New Key")
        self.shown.setObjectName("prefKey")
        self.shown.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.shown.setMinimumSize(320, 52)
        lay.addWidget(self.shown)
        self.words = QLabel(f"{CONTEXT_WORDS.get(k.context, k.context)}. Its own key is {k.keys}.")
        self.words.setWordWrap(True)
        lay.addWidget(self.words)
        box = QDialogButtonBox()
        none = box.addButton("No Key", QDialogButtonBox.ButtonRole.ResetRole)
        self.ok = box.addButton("Use This Key", QDialogButtonBox.ButtonRole.AcceptRole)
        cancel = box.addButton(QDialogButtonBox.StandardButton.Cancel)
        for b in (none, self.ok, cancel):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Return and Space are keys to give, not to press a button with
        none.clicked.connect(lambda: self.take(""))
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        self.ok.setEnabled(False)
        DLG.dress(box)
        lay.addWidget(box)

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ShortcutOverride:  # the window's own shortcuts wait
            e.accept()
            return True
        if e.type() == QEvent.Type.KeyPress and isinstance(e, QKeyEvent):  # Tab too
            self.pressed(e)
            return True
        return super().event(e)

    def pressed(self, e) -> None:
        if e.key() == Qt.Key.Key_Escape and not e.modifiers() and self.k.keys != "Esc":
            self.reject()
        elif e.key() not in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta, Qt.Key.Key_AltGr, Qt.Key.Key_unknown):
            self.take(KM.key_text(QKeySequence(e.keyCombination()).toString()))

    def take(self, keys: str) -> None:
        own = {**self.prefs.get("keymap.overrides"), KM.row_id(self.k): keys}
        if keys == self.k.keys:
            own.pop(KM.row_id(self.k))
        bad = KM.override_problems(own)
        self.keys = None if bad else keys
        self.shown.setText(keys or "No key")
        taken = KM.taken_by(KM.row_id(self.k), own) if KM.row_id(self.k) in own else None
        if taken is not None:
            self.words.setText(f"{keys} is already {taken.action} ({CONTEXT_WORDS.get(taken.context, taken.context)}). Change that one first.")
        elif bad:
            self.words.setText(bad[0])
        else:
            self.words.setText("The action keeps its place in the menus." if not keys else "This key is free.")
        self.ok.setEnabled(not bad)


class Keymap(QWidget):
    """Keymap: every key of the app by editor. A double click gives an action another key."""

    def __init__(self, page: PreferencesWindow):
        super().__init__()
        self.page, self.prefs = page, page.prefs
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        self.finder = QLineEdit()
        self.finder.setPlaceholderText("Find by name or by key, such as Ctrl+D")
        self.finder.setClearButtonEnabled(True)
        self.finder.textChanged.connect(self._filter)
        top.addWidget(self.finder, 1)
        self.change = QPushButton("Change Key…")
        self.change.clicked.connect(lambda: self.ask(self.tree.currentItem()))
        self.reset = QPushButton("Reset Key")
        self.reset.clicked.connect(self._reset)
        top.addWidget(self.change)
        top.addWidget(self.reset)
        lay.addLayout(top)
        self.tree = QTreeWidget()
        self.tree.setObjectName("prefKeymap")
        self.tree.setHeaderLabels(["Action", "Key", "In Blender"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.setColumnWidth(1, 150)
        self.tree.setColumnWidth(2, 170)
        self.tree.header().setStretchLastSection(False)
        self.tree.setMinimumHeight(380)
        self.tree.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.tree.itemDoubleClicked.connect(lambda it, _c: self.ask(it))
        self.tree.currentItemChanged.connect(lambda *_: self._buttons())
        lay.addWidget(self.tree, 1)
        self.items: dict[str, QTreeWidgetItem] = {}
        self.keys = {KM.row_id(k): k for k in KM.KEYMAP if k.status == "live"}
        for c in KM.CONTEXTS:
            mine = [k for k in self.keys.values() if k.context == c]
            if not mine:
                continue
            head = QTreeWidgetItem([CONTEXT_WORDS.get(c, c)])
            head.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.tree.addTopLevelItem(head)
            for k in mine:
                it = QTreeWidgetItem([k.action, k.keys, k.keys if k.blender == "=" else k.blender])
                it.setData(0, Qt.ItemDataRole.UserRole, KM.row_id(k))
                if not KM.rebindable(k):
                    it.setToolTip(1, "This one is a gesture and stays as it is")
                head.addChild(it)
                self.items[KM.row_id(k)] = it
            head.setExpanded(c in ("window", "viewport"))
        self.show_values()

    def show_values(self) -> None:
        own = self.prefs.get("keymap.overrides")
        for rid, it in self.items.items():
            it.setText(1, own.get(rid, self.keys[rid].keys) or "none")
            f = it.font(1)
            f.setBold(rid in own)
            it.setFont(1, f)
            on = rid in own
            it.setForeground(1, QColor(T.TOKENS["text.hi" if on else "text" if KM.rebindable(self.keys[rid]) else "text.dim"]))
        self._buttons()

    def _picked(self) -> str | None:
        it = self.tree.currentItem()
        return it.data(0, Qt.ItemDataRole.UserRole) if it is not None else None

    def _buttons(self) -> None:
        rid = self._picked()
        self.change.setEnabled(rid is not None and KM.rebindable(self.keys[rid]))
        self.reset.setEnabled(rid in self.prefs.get("keymap.overrides"))

    def _filter(self, text: str) -> None:
        words = text.lower().split()
        for i in range(self.tree.topLevelItemCount()):
            head = self.tree.topLevelItem(i)
            if head is None:
                continue
            some = False
            for it in filter(None, (head.child(j) for j in range(head.childCount()))):
                hay = f"{it.text(0)} {it.text(1)}".lower()
                on = all(w in hay for w in words)
                it.setHidden(not on)
                some |= on
            head.setHidden(not some)
            if words:
                head.setExpanded(some)

    def ask(self, it: QTreeWidgetItem | None) -> None:
        rid = it.data(0, Qt.ItemDataRole.UserRole) if it is not None else None
        if rid is None or not KM.rebindable(self.keys[rid]):
            return
        d = KeyBox(self.page, self.keys[rid], self.prefs)
        if d.exec() == KeyBox.DialogCode.Accepted and d.keys is not None:
            self.put(rid, d.keys)
        d.deleteLater()

    def put(self, rid: str, keys: str | None) -> None:
        own = self.prefs.get("keymap.overrides")
        own.pop(rid, None)
        if keys is not None and keys != self.keys[rid].keys:
            own[rid] = keys
        bad = KM.override_problems(own)
        if bad:  # its own key was given to another action meanwhile
            self.page.say(f"Not changed: {bad[0]}")
            return
        self.prefs.set("keymap.overrides", own)

    def _reset(self) -> None:
        if (rid := self._picked()) is not None:
            self.put(rid, None)


class PreferencesWindow(DLG.StageDialog):
    def __init__(self, win, prefs: P.Preferences):
        super().__init__(win, "options")
        self.win, self.prefs = win, prefs
        self.setWindowTitle("Preferences")
        self.setObjectName("preferences")
        self.no_wheel = _NoWheel(self)
        self.rows: dict[str, Row] = {}
        self.extra: Any = None  # the keymap or the colours, while they show
        self.section = P.SECTIONS[0]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 4, 12, 12)
        lay.setSpacing(12)
        body = QHBoxLayout()
        body.setSpacing(12)
        left = QVBoxLayout()
        self.finder = QLineEdit()
        self.finder.setPlaceholderText("Search all settings")
        self.finder.setClearButtonEnabled(True)
        self.finder.setFixedWidth(210)
        self.finder.textChanged.connect(lambda _t: self.fill())
        self.list = QListWidget()
        self.list.setObjectName("prefSections")
        self.list.setFixedWidth(210)
        for s in P.SECTIONS:
            self.list.addItem(N.section(s))
            self.list.item(self.list.count() - 1).setSizeHint(QSize(0, 32))
        self.list.setCurrentRow(0)
        self.list.currentRowChanged.connect(self._picked)
        self.list.itemClicked.connect(lambda _it: self.finder.clear())
        left.addWidget(self.finder)
        left.addWidget(self.list, 1)
        body.addLayout(left)
        self.scroller = QScrollArea()
        self.scroller.setWidgetResizable(True)
        self.scroller.setFrameShape(QFrame.Shape.NoFrame)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body.addWidget(self.scroller, 1)
        lay.addLayout(body, 1)
        self.said = QLabel()
        self.said.setObjectName("prefSaid")
        self.said.setWordWrap(True)
        lay.addWidget(self.said)
        foot = QHBoxLayout()
        self.buttons: dict[str, QPushButton] = {}
        for key, word, do, tip in (
            ("import", "Import…", self.import_file, "Take the settings of a file over your own"),
            ("export", "Export…", self.export_file, "Write your changed settings to a file, to keep or to share"),
            ("factory", "Load Factory Preferences…", self.factory, "Every setting back to how the app came"),
            ("section", "Reset Section", self.reset_section, "Every setting of this section back to how the app came"),
            ("save", "Save Preferences", self.save, "Write them now: Auto-Save Preferences is off"),
        ):
            b = QPushButton(word)
            b.setToolTip(tip)
            b.setAutoDefault(False)
            b.clicked.connect(lambda _=False, do=do: do())
            self.buttons[key] = b
            foot.addWidget(b)
            if key == "factory":
                foot.addStretch(1)
        self.buttons["save"].setProperty("role", "main")
        lay.addLayout(foot)
        self.resize(920, 660)
        self.setMinimumSize(720, 460)
        self.unwatch = prefs.watch(self._changed)
        self.fill()

    # -- what shows -----------------------------------------------------------------------------------
    def _picked(self, i: int) -> None:
        self.section = P.SECTIONS[max(0, i)]
        if self.finder.text():
            self.finder.clear()  # fills
        else:
            self.fill()

    def open_section(self, name: str) -> None:
        self.finder.clear()
        self.list.setCurrentRow(P.SECTIONS.index(name))

    def fill(self) -> None:
        text = self.finder.text().strip()
        found = self.prefs.search(text) if text else self.prefs.section(self.section)
        for r in self.rows.values():
            r.deleteLater()
        self.rows, self.extra = {}, None
        page = QWidget()
        page.setObjectName("prefPage")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 0, 12, 8)
        lay.setSpacing(8)
        head = QLabel(f"“{text}”" if text else N.section(self.section))
        head.setObjectName("prefHead")
        lay.addWidget(head)
        grid: QGridLayout | None = None
        under: Any = None
        for s in found:
            if s.kind == "map":
                continue
            here = (s.section, s.group)
            if grid is None or here != under:
                under = here
                title = N.group(s.section, s.group) if s.group else ""
                if text:
                    title = " › ".join(x for x in (N.section(s.section), title) if x)
                if title:
                    lab = QLabel(title)
                    lab.setObjectName("prefGroup")
                    lay.addWidget(lab)
                grid = QGridLayout()
                grid.setHorizontalSpacing(8)
                grid.setVerticalSpacing(8)
                grid.setColumnMinimumWidth(0, 4)
                grid.setColumnMinimumWidth(1, 220)
                grid.setColumnMinimumWidth(3, 28)
                grid.setColumnStretch(4, 1)
                lay.addLayout(grid)
            r = self.rows[s.key] = Row(self, s)
            i = grid.rowCount()
            grid.setRowMinimumHeight(i, 32)
            grid.addWidget(r.mark, i, 0)
            grid.addWidget(r.name, i, 1)
            grid.addWidget(r.field, i, 2)
            grid.addWidget(r.back, i, 3)
            if s.restart:
                note = QLabel("at the next start")
                note.setObjectName("prefNote")
                grid.addWidget(note, i, 4)
        maps = {s.key for s in found if s.kind == "map"}
        if text and maps:
            for key, word in (("keymap.overrides", "keymap"), ("theme.colours", "themes")):
                if key in maps:
                    b = QPushButton(f"Open {N.section(word)}")
                    b.clicked.connect(lambda _=False, word=word: self.open_section(word))
                    lay.addWidget(b, 0, Qt.AlignmentFlag.AlignLeft)
        elif "keymap.overrides" in maps:
            self.extra = Keymap(self)
            lay.addWidget(self.extra, 1)
        elif "theme.colours" in maps:
            lab = QLabel(N.setting("theme.colours"))
            lab.setObjectName("prefGroup")
            lay.addWidget(lab)
            self.extra = Colours(self)
            lay.addWidget(self.extra)
        if not text and self.section == "components":
            b = QPushButton("Tools and Models…")
            b.setToolTip("What is installed, and what can be")
            b.clicked.connect(lambda _=False: self.win.show_components())
            lay.addWidget(b, 0, Qt.AlignmentFlag.AlignLeft)
        if text and not found:
            lay.addWidget(QLabel("No setting matches. Try another word, such as zoom, undo or color."))
        if not isinstance(self.extra, Keymap):
            lay.addStretch(1)
        old = self.scroller.takeWidget()  # (setWidget would delete it at once, under the field that called this)
        self.scroller.setWidget(page)
        if old is not None:
            old.hide()
            old.deleteLater()
        self._foot()

    def _foot(self) -> None:
        text = self.finder.text().strip()
        self.buttons["section"].setVisible(not text)
        self.buttons["section"].setEnabled(any(self.prefs.settings[k].section == self.section for k in self.prefs.values))
        self.buttons["factory"].setEnabled(bool(self.prefs.values))
        self.buttons["save"].setVisible(not self.prefs.get("save.auto_save_prefs"))
        self.buttons["save"].setEnabled(self.prefs.dirty)
        self.said.setVisible(bool(self.said.text()))

    def say(self, text: str) -> None:
        self.said.setText(text)
        self._foot()

    def _changed(self, key: str, _value: Any) -> None:
        self.said.clear()
        if key in self.rows:
            self.rows[key].show_value()
        if self.extra is not None and key.startswith(("keymap.", "theme.")):
            self.extra.show_values()
        self._foot()

    # -- the buttons ----------------------------------------------------------------------------------
    def save(self) -> None:
        self.say("Saved" if self.prefs.save() else "Not saved: the file can't be written. The app keeps your settings until it closes")

    def reset_section(self) -> None:
        self.prefs.reset_all(self.section)

    def factory(self) -> None:
        n = len(self.prefs.values)
        if DLG.confirm(self, "Load Factory Preferences", f"This puts {n} changed setting{'s' if n != 1 else ''} back to how the app came. "
                       "Export them first if you may want them again.", "Load Factory Preferences", True):
            self.prefs.reset_all()

    def export_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Preferences", "orrun-preferences.json", "Preferences (*.json)")
        if path:
            self.export_to(path)

    def export_to(self, path: str) -> None:
        dirty = self.prefs.dirty
        try:
            self.prefs.export(path)
            self.say(f"Exported to {path}")
        except OSError as e:
            self.say(f"Not exported: {e}")
        self.prefs.dirty = dirty

    def import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Preferences", "", "Preferences (*.json)")
        if path:
            self.import_from(path)

    def import_from(self, path: str) -> None:
        rep = self.prefs.import_file(path)
        words = f"Took {len(rep.taken)} setting{'s' if len(rep.taken) != 1 else ''}"
        self.say(words + (f". Left out: {'; '.join(rep.skipped[:3])}" if rep.skipped else ""))

    def done(self, r: int) -> None:
        self.unwatch()
        self.unwatch = lambda: None
        super().done(r)

    def closeEvent(self, e) -> None:  # noqa: N802 - Qt's name
        self.unwatch()
        self.unwatch = lambda: None
        super().closeEvent(e)


__all__ = ["CONTEXT_WORDS", "KeyBox", "Keymap", "PreferencesWindow"]
