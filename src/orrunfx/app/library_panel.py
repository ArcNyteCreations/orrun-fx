# SPDX-License-Identifier: GPL-3.0-or-later
"""The Library: every reusable thing with its picture, and the shot a drag away (docs/LIBRARY.md).

One listing for what the app ships (lighting, smoke and fire, terrains, scenes, smart materials, skies), the free
materials of Poly Haven and ambientCG, and what the person saved. A double-click, Add or a drag into the shot sends
the command an agent would use, so each is one undo step. Lists of the sites, pictures and downloads come from worker
threads; the scene never waits for them.
"""

from __future__ import annotations

import copy
import os
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QAbstractListModel, QMimeData, QModelIndex, QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFontMetrics, QImage, QImageReader, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QProgressBar,
    QSlider,
    QStyle,
    QStyledItemDelegate,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..library import sources as SRC
from ..library import store as S
from ..library.commands import MODELS, SKIES, uses_in
from ..library.files import size_text
from ..library.props import bytes_of
from . import icons
from .glass_tokens import qcolor
from .theme import TOKENS
from .ui_results import UiResults
from .stage import dialogs as DLG

MIME = "application/x-orrunfx-library"  # a library ref, dragged out of the panel
ICONS = {"object": "object_data", "model": "outliner_ob_mesh", "material": "shading_texture", "lighting": "radiobut_on",
         "sky": "shading_rendered", "effect": "particles", "terrain": "mesh_grid", "plant": "outliner_data_curve", "building": "mesh_cube", "scene": "scene_data", "node": "nodetree"}
VIEWS = (("All", ""), ("Favourites", "favourites"), ("Recent", "recent"), ("My library", "mine"))
WEB = 60  # free materials listed for one search
SIZES = (84, 200)  # tile width in px, smallest and largest
KEPT = 600  # pictures kept in memory
WHERE = Qt.ItemDataRole.UserRole


class Rows(QAbstractListModel):
    """The items shown. Pictures arrive later (``pictured``)."""

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.rows: list[dict] = []

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: B008, N802 - Qt's signature
        return 0 if parent.isValid() else len(self.rows)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= len(self.rows):
            return None
        r = self.rows[index.row()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole):
            return r["name"]
        if role == Qt.ItemDataRole.ToolTipRole:
            return "\n".join(x for x in (r["name"], r["about"], "  ·  ".join(x for x in (r["source"], r["licence"]) if x)) if x)
        return r if role == WHERE else None

    def flags(self, index):
        f = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        return f | Qt.ItemFlag.ItemIsDragEnabled if index.isValid() and not self.rows[index.row()]["look_only"] else f

    def mimeTypes(self) -> list[str]:  # noqa: N802
        return [MIME]

    def mimeData(self, indexes):  # noqa: N802
        md = QMimeData()
        md.setData(MIME, self.panel.chosen(self.rows[indexes[0].row()]).encode())
        return md

    def show(self, rows: list[dict]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def pictured(self, ref: str) -> None:
        for i, r in enumerate(self.rows):
            if r["ref"] == ref:
                self.dataChanged.emit(self.index(i), self.index(i))


class Tile(QStyledItemDelegate):
    """A picture with its name under it, and marks: a star for a favourite, a word for look-only and not-here items."""

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        w = self.panel.cell()
        return QSize(w, int(w * 0.68) + 24)

    def paint(self, p: QPainter, option, index) -> None:
        r = index.data(WHERE)
        if r is None:
            return
        box = option.rect.adjusted(3, 3, -3, -3)
        pic = QRect(box.left(), box.top(), box.width(), box.height() - 20)
        picked = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(pic, qcolor(str(TOKENS["glass.bed"])))
        px = self.panel.picture(r)
        if px is not None:
            s = px.size().scaled(pic.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding)
            p.setClipRect(pic)
            p.drawPixmap(QRect(pic.center() - QPoint(s.width() // 2, s.height() // 2), s), px)
            p.setClipping(False)
        else:
            side = min(40, pic.height() // 2)
            p.drawPixmap(pic.center().x() - side // 2, pic.center().y() - side // 2,
                         icons.pixmap(ICONS[r["kind"]], "text.faint", side))
        f = option.font
        f.setPixelSize(int(TOKENS["size.xs"]))
        p.setFont(f)
        fm = QFontMetrics(f)
        if r["ref"] in self.panel.liked:
            p.drawPixmap(pic.right() - 17, pic.top() + 3, icons.pixmap("marker_hlt", "active", 14))
        word = "Look only" if r["look_only"] else "Not installed" if r["kind"] == "sky" and not r["here"] else ""
        if word:
            tag = QRect(pic.left(), pic.bottom() - 17, fm.horizontalAdvance(word) + 10, 18)
            p.fillRect(tag, qcolor(str(TOKENS["glass.plate"])))
            p.setPen(QColor(TOKENS["state.warning"]))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, word)
        if picked or hover:
            p.setPen(QColor(TOKENS["border.focus" if picked else "border.strong"]))
            p.drawRect(pic.adjusted(0, 0, -1, -1))
            if picked:
                p.drawRect(pic.adjusted(1, 1, -2, -2))
        p.setPen(QColor(TOKENS["text.hi" if picked else "text"]))
        under = QRect(box.left(), pic.bottom() + 1, box.width(), 20)
        p.drawText(under, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   fm.elidedText(r["name"], Qt.TextElideMode.ElideRight, under.width()))
        p.restore()


class SaveDialog(DLG.GlassDialog):
    """Name, words and licence of something about to be saved."""

    def __init__(self, parent, what: str, name: str = "", now: dict | None = None):
        super().__init__(parent)
        self.set_art("filebrowser")
        self.setObjectName("librarySave")
        self.setWindowTitle(what)
        now = now or {}
        f = QFormLayout(self)
        self.name = QLineEdit(name or now.get("name", ""))
        self.name.setObjectName("librarySaveName")
        self.tags = QLineEdit(" ".join(now.get("tags", [])))
        self.tags.setPlaceholderText("prop metal small")
        self.about = QLineEdit(now.get("about", ""))
        self.licence = QComboBox()
        self.licence.setEditable(True)
        self.licence.addItems(["", "My own work", "CC0", "CC-BY 4.0", "Bought: my projects only"])
        self.licence.setCurrentText(now.get("licence", ""))
        self.source = QLineEdit(now.get("source", "") if now.get("source") != "My library" else "")
        self.source.setPlaceholderText("Who made it, or a link")
        self.look = QCheckBox("Look reference only: never placed or shared")
        self.look.setChecked(bool(now.get("look_only")))
        for label, w in (("Name", self.name), ("Tags", self.tags), ("About", self.about), ("License", self.licence),
                         ("Source", self.source), ("", self.look)):
            f.addRow(label, w)
        self.same = QLabel("")
        self.same.setObjectName("faint")
        self.same.setWordWrap(True)
        f.addRow(self.same)
        b = self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        f.addRow(b)
        self.resize(420, self.sizeHint().height())
        self.name.textChanged.connect(self._named)
        self._named(self.name.text())

    def _named(self, text: str) -> None:
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(bool(text.strip()))

    def values(self) -> dict:
        return {"name": self.name.text().strip(), "tags": self.tags.text().replace(",", " ").split(),
                "about": self.about.text().strip(), "licence": self.licence.currentText().strip(),
                "source": self.source.text().strip(), "look_only": self.look.isChecked()}


def _tool(name: str, text: str, tip: str, slot=None) -> QToolButton:
    b = QToolButton()
    b.setObjectName(name)
    b.setText(text)
    b.setToolTip(tip)
    b.setAccessibleName(text if len(text) > 1 else tip)
    if slot is not None:
        b.clicked.connect(lambda _=False: slot())
    return b


class LibraryPanel(QWidget):
    """The Library drawer of ``window``."""

    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.setObjectName("libraryPanel")
        self.setAcceptDrops(True)
        self._temps: list[str] = []  # pictures of the view a queued command still has to read
        self._gone = ""  # the asset the Undo button brings back
        self._removed = ""  # its name, while that is said
        self.reading = 0  # listings on their way from the disk
        self.tile = 108
        self.liked: set[str] = set()
        self.where = ""  # one of VIEWS' keys
        self.kind = ""
        self.number = 0  # the listing shown: answers for older ones are dropped
        self.pictures: OrderedDict[str, QPixmap | None] = OrderedDict()
        self.asked: set[str] = set()
        self.busy = ""  # the free material being downloaded
        self.stop = threading.Event()
        self.results = UiResults(self, "library-results")
        self.pool = ThreadPoolExecutor(4, thread_name_prefix="library")
        self._build()
        self.later = QTimer(self)
        self.later.setSingleShot(True)
        self.later.setInterval(120)
        self.later.timeout.connect(self.search)
        self.words.textEdited.connect(self._typed)

    # -- the widgets -------------------------------------------------------------------------------------------------
    def _build(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        top = QHBoxLayout()
        self.words = QLineEdit()
        self.words.setObjectName("libraryWords")
        self.words.setPlaceholderText("Search: rusty metal, sunset, fire…")
        self.words.setClearButtonEnabled(True)
        self.words.setAccessibleName("Search the library")
        top.addWidget(self.words, 1)
        self.library_save_btn = _tool("librarySaveBtn", "Save…", "Save something from this scene, or a file, to the library")
        self.library_save_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.library_save_btn.setMenu(self._save_menu())
        top.addWidget(self.library_save_btn)
        self.library_more_btn = _tool("libraryMore", "···", "Bring in or share a bundle, library folders, trash")
        self.library_more_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.library_more_btn.setMenu(self._more_menu())
        top.addWidget(self.library_more_btn)
        lay.addLayout(top)
        mid = QHBoxLayout()
        mid.setSpacing(8)
        self.rail = QListWidget()
        self.rail.setObjectName("libraryRail")
        self.rail.setAccessibleName("Kinds")
        self.rail.setFixedWidth(118)
        self.rail.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for label, key in VIEWS:
            self._rail_row(label, ("view", key))
        for key, (label, _s) in SRC.KINDS.items():
            self._rail_row("Effects" if key == "effect" else label, ("kind", key))
        self.rail.setCurrentRow(0)
        self.rail.currentRowChanged.connect(self._railed)
        mid.addWidget(self.rail)
        self.rows = Rows(self)
        self.grid = QListView()
        self.grid.setObjectName("libraryGrid")
        self.grid.setAccessibleName("Library items")
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setMouseTracking(True)
        self.grid.setFrameShape(QFrame.Shape.NoFrame)
        self.grid.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.grid.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)  # its room never comes and goes
        self.grid.setDragEnabled(True)
        self.grid.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.grid.setItemDelegate(Tile(self))
        self.grid.setModel(self.rows)
        self.grid.setStyleSheet("QListView#libraryGrid { background: transparent; border: none; }")
        self.grid.doubleClicked.connect(lambda _i: self.add())
        self.grid.selectionModel().currentChanged.connect(lambda *_a: self._picked())
        self.grid.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._menu_at)
        mid.addWidget(self.grid, 1)
        lay.addLayout(mid, 1)
        self.card = QFrame()
        self.card.setObjectName("propPanel")
        c = QVBoxLayout(self.card)
        c.setContentsMargins(8, 8, 8, 8)
        c.setSpacing(4)
        self.card_name = QLabel("")
        self.card_name.setObjectName("libraryName")
        self.card_name.setStyleSheet(f"font-size: {TOKENS['size.lg']}px; color: {TOKENS['text.hi']};")
        self.card_text = QLabel("")
        self.card_text.setObjectName("libraryAbout")
        for w in (self.card_name, self.card_text):
            w.setWordWrap(True)
            w.setTextFormat(Qt.TextFormat.PlainText)  # words from someone else's file are never markup
            c.addWidget(w)
        row = QHBoxLayout()
        self.library_add_btn = _tool("libraryAdd", "Add", "Put it in the scene  (or drag it into the shot)", self.add)
        self.version = QComboBox()
        self.version.setObjectName("libraryVersion")
        self.version.setAccessibleName("Version")
        self.version.setToolTip("Which version to add. Copies already in scenes keep theirs")
        self.res = QComboBox()
        self.res.setObjectName("libraryRes")
        self.res.addItems(["1k", "2k", "4k", "8k"])
        self.res.setCurrentText("2k")
        self.res.setAccessibleName("Texture size")
        self.library_like_btn = _tool("libraryLike", "Favourite", "Keep it under Favourites", self.like)
        self.library_like_btn.setCheckable(True)
        row.addWidget(self.library_add_btn)
        row.addWidget(self.version)
        row.addWidget(self.res)
        row.addStretch(1)
        row.addWidget(self.library_like_btn)
        c.addLayout(row)
        self.card.hide()
        lay.addWidget(self.card)
        self.library_missing_btn = _tool("libraryMissing", "", "Download the models that this scene uses and this computer lacks", self.get_missing)
        self.library_missing_btn.hide()
        lay.addWidget(self.library_missing_btn)
        self.look_missing = QTimer(self)  # (a scene may open while the drawer is)
        self.look_missing.setInterval(1500)
        self.look_missing.timeout.connect(self._show_missing)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        self.bar.hide()
        lay.addWidget(self.bar)
        foot = QHBoxLayout()
        foot.setContentsMargins(8, 0, 8, 0)
        self.says = QLabel("")
        self.says.setObjectName("faint")
        self.says.setWordWrap(True)
        self.says.setTextFormat(Qt.TextFormat.PlainText)
        foot.addWidget(self.says, 1)
        self.library_back_btn = _tool("libraryBack", "Undo", "Bring the removed asset back", self._bring_back)
        self.library_back_btn.hide()
        foot.addWidget(self.library_back_btn)
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setObjectName("librarySize")
        self.size_slider.setRange(*SIZES)
        self.size_slider.setValue(self.tile)
        self.size_slider.setFixedWidth(80)
        self.size_slider.setToolTip("Picture size")
        self.size_slider.setAccessibleName("Picture size")
        self.size_slider.valueChanged.connect(self._sized)
        foot.addWidget(self.size_slider)
        lay.addLayout(foot)

    def _rail_row(self, label: str, key) -> None:
        it = QListWidgetItem(label)
        it.setData(WHERE, key)
        self.rail.addItem(it)

    def _save_menu(self) -> QMenu:
        m = QMenu(self)
        m.addAction("Selected Objects…", self.save_selected)
        m.addAction("This Shot's Lighting…", lambda: self.save("lighting", "Save lighting"))
        m.addAction("Whole Scene…", lambda: self.save("scene", "Save scene"))
        m.addSeparator()
        m.addAction("Model File…", lambda: self._save_file("model"))
        m.addAction("Sky File…", lambda: self._save_file("sky"))
        return m

    def _more_menu(self) -> QMenu:
        m = QMenu(self)
        m.addAction("Bring in a Bundle…", self._import)
        m.addSeparator()
        m.addAction("Add a Library Folder…", self._add_folder)
        self.folders_menu = m.addMenu("Stop Showing a Folder")
        self.trash_menu = m.addMenu("Restore from Trash")
        m.aboutToShow.connect(self._fill_more)
        return m

    def _fill_more(self) -> None:
        self.folders_menu.clear()
        for f in S.folders():
            if not f["own"]:
                self.folders_menu.addAction(f["path"], lambda p=f["path"]: self.win.send("library_folders", remove=p))
        self.folders_menu.setEnabled(not self.folders_menu.isEmpty())
        self.trash_menu.clear()
        for a in S.trash()[:30]:
            self.trash_menu.addAction(a["name"], lambda i=a["id"]: self.win.send("library_restore", ref=f"saved:{i}"))
        self.trash_menu.setEnabled(not self.trash_menu.isEmpty())

    def _typed(self, _text: str) -> None:
        self._removed = ""
        self.later.start()

    # -- listing -----------------------------------------------------------------------------------------------------
    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        self.reload()
        self._show_missing()
        self.look_missing.start()

    def hideEvent(self, e) -> None:  # noqa: N802
        super().hideEvent(e)
        self.look_missing.stop()

    def reload(self) -> None:
        """Read what changed in the library's folders (another program or an agent may have saved), then list again."""
        self.reading += 1

        def read():
            try:
                S.index().refresh()
                SRC.saved()  # its rows are made here, not on the window's thread
            except Exception:  # noqa: BLE001 - an unreadable folder: list what is known
                pass
            self.results.post(self._read_done)

        self.pool.submit(read)

    def _read_done(self) -> None:
        self.reading -= 1
        if not self.reading:
            self.search()

    def show_kind(self, kind: str, words: str = "") -> None:
        """Open on one kind (the paint box's Free Materials opens Materials)."""
        for i in range(self.rail.count()):
            if self.rail.item(i).data(WHERE) == ("kind", kind):
                self.rail.setCurrentRow(i)
        self.words.setText(words)
        self.search()

    def _railed(self, row: int) -> None:
        if row < 0:
            return
        what, key = self.rail.item(row).data(WHERE)
        self._removed = ""
        self.where, self.kind = (key, "") if what == "view" else ("", key)
        self.search()

    def search(self) -> None:
        keep = self.current()
        self.number += 1
        self.liked = set(S.favourites())
        words = self.words.text()
        try:
            rows = SRC.find(words, self.kind, favourites=self.where == "favourites", recent=self.where == "recent",
                            mine=self.where == "mine")
        except Exception as e:  # noqa: BLE001 - said in the panel
            self.says.setText(f"The library could not be read: {e}")
            return
        self._list(rows, keep)
        web = self.kind == "material" or (not self.kind and not self.where and len(words.strip()) > 2)
        self._count(looking=web)
        if web:
            n = self.number

            def look():
                try:
                    self.results.post(self._found, n, *SRC.web(words, WEB), "")
                except Exception as e:  # noqa: BLE001 - said in the panel
                    self.results.post(self._found, n, [], {}, str(e))

            self.pool.submit(look)

    def _list(self, rows: list[dict], keep: dict | None) -> None:
        self.rows.show(rows)
        self.asked.clear()
        at = next((i for i, r in enumerate(rows) if keep and r["ref"] == keep["ref"]), -1)
        if at >= 0:
            self.grid.setCurrentIndex(self.rows.index(at))
        self._picked()

    def _count(self, more: str = "", looking: bool = False) -> None:
        n = len(self.rows.rows)
        text = f"{n:,} item{'' if n == 1 else 's'}"
        if not n and not looking:
            text = {"favourites": "Nothing here yet. Mark an item as Favourite to keep it here.",
                    "recent": "Nothing here yet. What you add shows up here.",
                    "mine": "Nothing saved yet. Select something in the scene and choose Save."}.get(self.where, "Nothing found.")
            if self.words.text().strip():
                text = "Nothing found. Try fewer or other words."
        self.library_back_btn.setVisible(bool(self._removed))
        if self._removed:
            text = f"Removed {self._removed}"
        self.says.setText(text + (" · looking for free materials…" if looking else more))

    def _found(self, n: int, rows: list[dict], away: dict, error: str) -> None:
        if n != self.number:
            return
        self._list([*self.rows.rows, *rows], self.current())
        gone = "".join(f" · {SRC.SITES[s]} could not be reached" for s in away)
        self._count(f" · {error}" if error else gone)

    # -- pictures ----------------------------------------------------------------------------------------------------
    def picture(self, r: dict) -> QPixmap | None:
        """The item's picture if it is here; else it is fetched and the tile is drawn again when it comes."""
        key = r["picture"] or (r["ref"] if r["ref"].startswith("web:") else "")
        if not key:
            return None
        if key in self.pictures:
            self.pictures.move_to_end(key)
            return self.pictures[key]
        if key not in self.asked and not self.stop.is_set():
            self.asked.add(key)
            self.pool.submit(self._read, key, r["ref"], self.number)
        return None

    def _read(self, key: str, ref: str, n: int) -> None:
        if self.stop.is_set() or n != self.number:
            return  # scrolled or searched past it
        try:
            file = key
            if key.startswith("web:"):
                from ..paint import library as L

                file = L.picture(*key[4:].split("/", 1)) or ""
            rd = QImageReader(str(file))
            rd.setDecideFormatFromContent(True)
            rd.setAutoTransform(True)
            s = rd.size()
            if s.isValid() and max(s.width(), s.height()) > 2 * SIZES[1]:
                rd.setScaledSize(s.scaled(2 * SIZES[1], 2 * SIZES[1], Qt.AspectRatioMode.KeepAspectRatio))
            img = rd.read()
        except Exception:  # noqa: BLE001 - an item without its picture is still listed
            img = QImage()
        self.results.post(self._pictured, key, ref, img)

    def _pictured(self, key: str, ref: str, img: QImage) -> None:
        self.pictures[key] = None if img.isNull() else QPixmap.fromImage(img)
        while len(self.pictures) > KEPT:
            self.pictures.popitem(last=False)
        self.rows.pictured(ref)

    def cell(self) -> int:
        """A tile's width: the size asked for, stretched so that a row fills the grid."""
        room = self.grid.viewport().width() - 4  # Qt keeps a little at the edge
        return max(SIZES[0], room // max(1, room // self.tile))

    def _sized(self, px: int) -> None:
        self.tile = px
        self.grid.scheduleDelayedItemsLayout()

    # -- the picked item ---------------------------------------------------------------------------------------------
    def current(self) -> dict | None:
        i = self.grid.currentIndex()
        return self.rows.rows[i.row()] if i.isValid() and i.row() < len(self.rows.rows) else None

    def _picked(self) -> None:
        r = self.current()
        self.card.setVisible(r is not None)
        if r is None:
            return
        lines = [r["about"], " · ".join(x for x in (SRC.KINDS[r["kind"]][0], r["source"], r["licence"] or "no license noted") if x)]
        if r["tags"]:
            lines.append("Tags: " + ", ".join(r["tags"][:10]))
        self.version.clear()
        web = r["ref"].startswith(("web:", "prop:"))  # fetched when it is used
        if web:
            lines.append((f"{r['size_m']:g} m across" if "size_m" in r else size_text(bytes_of(r["ref"][5:], self.res.currentText()))) + (" · downloaded" if r["here"] else ""))
        if r["saved"]:
            try:
                a = S.get(r["ref"][6:])
            except S.LibraryError:
                a = None  # removed meanwhile: the next listing drops it
            for v in reversed(a["versions"] if a else []):
                self.version.addItem(f"Version {v['v']}", v["v"])
                self.version.setItemData(self.version.count() - 1, f"{v['saved'][:10]}  {v['note']}", Qt.ItemDataRole.ToolTipRole)
            if a:
                last = a["versions"][-1]
                lines.append(f"{size_text(last['bytes'])} · saved {last['saved'][:10]}")
                if last["missing"]:
                    lines.append(f"{len(last['missing'])} file(s) it reads were not on this computer when it was saved")
                sc = self.win.engine.scene
                uses = [u for u in uses_in(sc.graph, sc.lighting, sc.compose) if u["id"] == a["id"]]
                if uses:
                    old = sum(1 for u in uses if (u["version"] or 0) < last["v"])
                    lines.append(f"Used {len(uses)} time{'s' * (len(uses) != 1)} in this scene"
                                 + (f", {old} with an older version" if old else ""))
        if r["look_only"]:
            lines.append("Look reference only: it can't be added to a scene or shared")
        self.version.setVisible(self.version.count() > 1)
        self.res.setVisible(web)
        self.library_add_btn.setText({"scene": "Open", "lighting": "Light", "sky": "Light",
                                      "material": "Paint"}.get(r["kind"], "Add"))
        self.library_add_btn.setEnabled(not r["look_only"] and not (web and self.busy))
        self.library_like_btn.setChecked(r["ref"] in self.liked)
        self.card_name.setText(r["name"])
        self.card_text.setText("\n".join(x for x in lines if x))

    def like(self) -> None:
        r = self.current()
        if r is not None:
            on = r["ref"] not in self.liked
            (self.liked.add if on else self.liked.discard)(r["ref"])
            self.library_like_btn.setChecked(on)
            self.win.send("library_edit", ref=r["ref"], favourite=on)
            self.grid.viewport().update()

    def _menu_at(self, pos) -> None:
        i = self.grid.indexAt(pos)
        if not i.isValid():
            return
        self.grid.setCurrentIndex(i)
        self.item_menu().popup(self.grid.viewport().mapToGlobal(pos))

    def item_menu(self) -> QMenu:
        """What can be done with the picked item."""
        r = self.current()
        m = QMenu(self)
        m.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        if r is None:
            return m
        a = m.addAction(self.library_add_btn.text(), self.add)
        a.setEnabled(self.library_add_btn.isEnabled())
        if r["kind"] == "scene" and r["saved"]:
            m.addAction("Add to This Scene", lambda: self.place(r["ref"], [0.0, 0.0, 0.0]))
        m.addAction("Remove From Favourites" if r["ref"] in self.liked else "Favourite", self.like)
        if r["saved"]:
            mine = r["writable"]
            m.addSeparator()
            for text, slot, ok in (("Rename…", self._rename, mine), ("Details…", self._details, mine),
                                   ("Retake Picture", self.retake, mine),
                                   ("Export a Bundle…", self._export, not r["look_only"]),
                                   ("Find Uses in a Folder…", self._find_uses, True),
                                   ("Show in Folder", self._show_folder, True), ("Remove", self.remove, mine)):
                m.addAction(text, slot).setEnabled(ok)
        return m

    # -- into the scene ----------------------------------------------------------------------------------------------
    def chosen(self, r: dict) -> str:
        """An item's ref with the version picked on the card."""
        now = self.current()
        v = self.version.currentData() if self.version.count() > 1 and now is not None and now["ref"] == r["ref"] else None
        return f"{r['ref']}@{v}" if v else r["ref"]

    def add(self) -> None:
        """Add the picked item at the middle of the view (a scene opens)."""
        r = self.current()
        if r is None or not self.library_add_btn.isEnabled():
            return
        self.place(self.chosen(r), None if r["kind"] == "scene" else self.win.viewport.middle_point())

    def place(self, ref: str, position: list[float] | None = None) -> None:
        """Send the command that adds ``ref``; a free material is downloaded first."""
        w, (prefix, _, key) = self.win, ref.partition(":")
        if prefix in ("smart", "shelf", "web"):
            node = w.paint_mode.node if w.paint_mode.active else (w.engine.scene.graph or {}).get("display")
            if not node or w.engine.field(node) is None:
                w.notice("Show the object to paint first: a material needs an object made of a field", 6000)
                return
            if prefix == "web":
                self._download(ref, key, node)
            else:
                w.send_args("paint_smart_material", {"node": node, "name": key, "folder": True})
                S.used(ref)
            return
        if prefix == "light":
            w.light_preset(key)
            S.used(ref)
        elif prefix == "start":
            w.load_preset(key)
            S.used(ref)
        elif prefix == "prop":
            self._download(ref, key, "", position)
        else:
            args = {"ref": ref} if position is None else {"ref": ref, "position": [float(x) for x in position]}
            w.cancel_cook()
            w.stop()
            w.send_args("library_place", args)

    def _download(self, ref: str, key: str, node: str, position: list[float] | None = None) -> None:
        if self.busy:
            self.says.setText("One download at a time: the last one is still coming")
            return
        site, _, name = key.rpartition("/")
        res = self.res.currentText()
        self.busy = ref
        self.bar.setValue(0)
        self.bar.show()
        self.says.setText(f"Getting {name.replace('_', ' ')} ({res})…")
        self.library_add_btn.setEnabled(False)

        def get():
            from ..paint import library as L
            from ..library import props as P

            def moved(d, t):
                self.results.post(self.bar.setValue, int(1000 * d / t) if t else 0)

            try:
                if site:
                    L.fetch(site, name, res, moved, self.stop)
                else:
                    P.fetch(name, res, moved, self.stop)
                self.results.post(self._fetched, ref, node, res, "", position)
            except Exception as e:  # noqa: BLE001 - said in the panel
                self.results.post(self._fetched, ref, node, res, str(e), position)

        self.pool.submit(get)

    def _missing(self) -> list[tuple[str, str]]:
        from ..library import props as P

        return P.missing(self.win.engine.scene.graph)

    def _show_missing(self) -> None:
        n = len(self._missing())
        self.library_missing_btn.setText(f"Get {n} missing model{'' if n == 1 else 's'}")
        self.library_missing_btn.setVisible(n > 0 and not self.busy)

    def get_missing(self) -> None:
        """Download what the open scene uses and this computer lacks, one after the other; the shot then shows it."""
        from ..library import props as P

        want = self._missing()
        if not want or self.busy:
            return
        self.busy = "missing"
        self.bar.setValue(0)
        self.bar.show()
        self._show_missing()

        def get():
            error = ""
            for i, (key, res) in enumerate(want):
                self.results.post(self.says.setText, f"Getting {P.prop(key)['name']} ({i + 1} of {len(want)})…")
                try:
                    P.fetch(key, res, lambda d, t, i=i: self.results.post(self.bar.setValue, int(1000 * (i + d / t) / len(want)) if t else 0), self.stop)
                except Exception as e:  # noqa: BLE001 - said in the panel
                    error = str(e)
                if self.stop.is_set():
                    return
            self.results.post(self._got_missing, error)

        self.pool.submit(get)

    def _got_missing(self, error: str) -> None:
        self.busy = ""
        self.bar.hide()
        self._picked()
        self._show_missing()
        self.says.setText(error or "This scene has all its models")
        self.win._refresh_scene()  # its nodes cook again: which files are here is in their key

    def _fetched(self, ref: str, node: str, res: str, error: str, position: list[float] | None = None) -> None:
        self.busy = ""
        self.bar.hide()
        self._picked()
        if error:
            self.says.setText(error)
            return
        if ref.startswith("prop:"):
            self.says.setText("")
            self.win.cancel_cook()
            self.win.stop()
            self.win.send_args("library_place", {"ref": ref, "resolution": res, **({"position": [float(x) for x in position]} if position is not None else {})})
            return
        site, name = ref[4:].split("/", 1)
        self.win.send_args("paint_library_add", {"node": node, "source": site, "material": name, "resolution": res})
        S.used(ref)
        self.says.setText(f"Painted {node} with {name.replace('_', ' ')}")

    # -- saving ------------------------------------------------------------------------------------------------------
    def selection(self) -> list[str]:
        """What Save Selected Objects saves: the nodes picked in the network, else the selected thing, else what is shown."""
        w = self.win
        nodes = w.node_view.selected_nodes()
        if len(nodes) > 1:
            return list(nodes)
        one = w.selected or w.selected_node or (w.engine.scene.graph or {}).get("display")
        return [one] if isinstance(one, str) and one else []

    def save_selected(self) -> None:
        names = self.selection()
        if not names:
            self.win.notice("Select the objects or nodes to save first", 5000)
            return
        what = names[0] if len(names) == 1 else f"{len(names)} things"
        self.save("object", f"Save {what} to the library", names[0].replace("_", " "), objects=names)

    def save(self, kind: str, title: str, name: str = "", **args) -> None:
        d = SaveDialog(self, title, name)
        d.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def go():
            pic = "" if kind in ("model", "sky") else self.view_picture(args.get("objects", ()))
            self.win.send_args("library_save", {**d.values(), "kind": kind, "picture": pic, **args})

        d.accepted.connect(go)
        d.open()

    def _save_file(self, kind: str) -> None:
        exts = " ".join(f"*{e}" for e in (MODELS if kind == "model" else SKIES))
        f, _ = QFileDialog.getOpenFileName(self, "Choose a model" if kind == "model" else "Choose a sky", "",
                                           f"{'Models' if kind == 'model' else 'Skies'} ({exts})")
        if f:
            self.save_file(f)

    def save_file(self, file: str) -> None:
        kind = "model" if file.lower().endswith(MODELS) else "sky"
        self.save(kind, f"Save {Path(file).name} to the library", Path(file).stem.replace("_", " "), file=file)

    def view_picture(self, names=()) -> str:
        """The shot as it is now, as a small picture file ("" when the view can't be read). With ``names``, the camera
        moves in on them for the picture (not in Rendered, which needs a while to clear)."""
        from .view_image import view_image

        vp = self.win.viewport
        boxes = [(c.min(0), c.max(0)) for n in names if (c := vp.object_corners(n)) is not None]
        live = vp.overlay_field
        if live is not None and live.node in names:
            boxes.append((live.lo, live.hi))
        kept = vp.camera
        try:
            if boxes and vp.shading != "rendered":
                vp.camera = copy.copy(kept)
                vp.camera.frame(np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0))
                vp.camera.distance *= 0.8
            img = view_image(vp, 960, 640, plain=True)
        finally:
            vp.camera = kept
        if img.isNull():
            return ""
        img.setDevicePixelRatio(1.0)
        w = min(img.width(), int(img.height() * 1.5))
        h = min(img.height(), int(w / 1.5))
        img = img.copy((img.width() - w) // 2, (img.height() - h) // 2, w, h)
        img = img.scaled(480, 320, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        fd, name = tempfile.mkstemp(prefix="orrun-library-", suffix=".jpg")
        os.close(fd)
        if not img.convertToFormat(QImage.Format.Format_RGB888).save(name, quality=88):  # a .jpg by its name
            os.unlink(name)
            return ""
        self._temps.append(name)  # deleted once the command has read it
        return name

    def retake(self) -> None:
        r, pic = self.current(), self.view_picture()
        if r is not None and pic:
            self.win.send("library_edit", ref=r["ref"], picture=pic)

    # -- the person's own assets -------------------------------------------------------------------------------------
    def _rename(self) -> None:
        r = self.current()
        if r is None:
            return
        name = DLG.ask_name(self, "Rename", "Name", r["name"], "Rename")
        if name:
            self.win.send_args("library_edit", {"ref": r["ref"], "name": name})

    def _details(self) -> None:
        r = self.current()
        if r is None:
            return
        d = SaveDialog(self, f"Details of {r['name']}", now=r)
        d.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        d.accepted.connect(lambda: self.win.send_args("library_edit", {"ref": r["ref"], **d.values()}))
        d.open()

    def _export(self) -> None:
        r = self.current()
        if r is None:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Export a bundle", f"{r['name']}{S.SUFFIX}", f"Library bundle (*{S.SUFFIX})")
        if f:
            self.win.send("library_export", refs=[r["ref"]], path=f)

    def _import(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Bring in a bundle", "", f"Library bundle (*{S.SUFFIX})")
        if f:
            self.win.send("library_import", path=f)

    def _add_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "A library folder, such as one on a shared drive")
        if d:
            self.win.send("library_folders", add=d)

    def _find_uses(self) -> None:
        r = self.current()
        d = QFileDialog.getExistingDirectory(self, "A folder of scenes to look in") if r is not None else ""
        if r is not None and d:
            self.win.send("library_uses", ref=r["ref"], folder=d)

    def _show_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        r = self.current()
        if r is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(S.get(r["ref"][6:])["home"]))

    def remove(self) -> None:
        r = self.current()
        if r is not None and r["saved"] and r["writable"]:
            self.win.send("library_remove", ref=r["ref"])

    def _bring_back(self) -> None:
        self._removed = ""
        self.library_back_btn.hide()
        self.win.send("library_restore", ref=self._gone)

    # -- answers from the engine -------------------------------------------------------------------------------------
    def on_done(self, name: str, result) -> None:
        """A library command finished (this panel's or an agent's)."""
        if not self.win.pending:  # no save that still has to read its picture
            self._drop_temps()
        if name == "library_edit" and isinstance(result, dict):
            self.pictures.pop(result.get("picture", ""), None)  # retaken under the same file name
        if name == "library_remove" and isinstance(result, dict):
            self._gone, self._removed = result["ref"], result["removed"]
        elif name in ("library_save", "library_import", "library_restore"):
            self._removed = ""
        if self.isVisible() and name not in ("library_search", "library_info", "library_uses"):
            self.reload()

    def _drop_temps(self) -> None:
        for f in self._temps:
            try:
                os.unlink(f)
            except OSError:
                pass
        self._temps = []

    # -- files dropped on the panel ----------------------------------------------------------------------------------
    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if self._dropped(e):
            e.acceptProposedAction()

    def _dropped(self, e) -> list[str]:
        ok = (*MODELS, *SKIES, S.SUFFIX)
        return [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile() and u.toLocalFile().lower().endswith(ok)]

    def dropEvent(self, e) -> None:  # noqa: N802
        files = self._dropped(e)
        e.acceptProposedAction()
        for f in files:
            if f.lower().endswith(S.SUFFIX):
                self.win.send("library_import", path=f)
        files = [f for f in files if not f.lower().endswith(S.SUFFIX)]
        if len(files) == 1:
            self.save_file(files[0])
        else:  # several: saved under their own names, without a question each
            for f in files:
                self.win.send_args("library_save", {"kind": "model" if f.lower().endswith(MODELS) else "sky", "file": f,
                                                    "name": Path(f).stem.replace("_", " ")})

    def shut(self) -> None:
        """The window closes: workers stop and nothing more arrives."""
        self.stop.set()
        self.results.close()
        self.later.stop()
        self._drop_temps()
        self.pool.shutdown(wait=False, cancel_futures=True)
