# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint > Free Materials: find a CC0 material on Poly Haven or ambientCG and paint with it (``paint.library``).

The sites' lists, the small pictures and the picked material's maps are fetched off the window's thread. A pick sends
``paint_library_add``, the command an agent uses, once its maps are here, so the scene never waits for a download.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem, QProgressBar, QPushButton, QVBoxLayout

SHOWN = 60  # materials listed for one search
ICON = 112
SITES = {"Both sites": "", "Poly Haven": "polyhaven", "ambientCG": "ambientcg"}


class LibraryDialog(QDialog):
    found = Signal(int, object, str)  # search number, result, error
    pictured = Signal(int, int, str)  # search number, row, file
    moved = Signal(float)
    fetched = Signal(object, str)  # what fetch gave, error

    def __init__(self, mode, parent=None):
        super().__init__(parent)
        self.mode = mode
        self.setObjectName("paintLibrary")
        self.setWindowTitle("Free materials")
        self.resize(760, 560)
        lay = QVBoxLayout(self)
        about = QLabel("Free (CC0) materials from Poly Haven and ambientCG. One is downloaded only when you add it, "
                       "and kept for next time.")  # fmt: skip
        about.setWordWrap(True)
        lay.addWidget(about)
        row = QHBoxLayout()
        self.words = QLineEdit()
        self.words.setObjectName("paintLibraryWords")
        self.words.setPlaceholderText("Search: rusty metal, oak, concrete…")
        self.site = QComboBox()
        self.site.addItems(list(SITES))
        self.site.setAccessibleName("Where to look")
        row.addWidget(self.words, 1)
        row.addWidget(self.site)
        lay.addLayout(row)
        self.list = QListWidget()
        self.list.setObjectName("paintLibraryList")
        self.list.setViewMode(QListView.ViewMode.IconMode)
        self.list.setIconSize(QSize(ICON, ICON))
        self.list.setGridSize(QSize(ICON + 28, ICON + 48))
        self.list.setResizeMode(QListView.ResizeMode.Adjust)
        self.list.setMovement(QListView.Movement.Static)
        self.list.setWordWrap(True)
        self.list.itemDoubleClicked.connect(lambda _i: self.add())
        self.list.currentRowChanged.connect(lambda _r: self._ready())
        lay.addWidget(self.list, 1)
        self.says = QLabel("")
        self.says.setObjectName("paintLibrarySays")
        self.says.setWordWrap(True)
        lay.addWidget(self.says)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.hide()
        lay.addWidget(self.bar)
        row = QHBoxLayout()
        row.addWidget(QLabel("Size"))
        self.res = QComboBox()
        self.res.addItems(["1k", "2k", "4k", "8k"])
        self.res.setCurrentText("2k")
        self.res.setAccessibleName("Texture size")
        row.addWidget(self.res)
        row.addStretch(1)
        self.add_btn = QPushButton("Add to Paint")
        self.add_btn.setObjectName("paintLibraryAdd")
        self.add_btn.setDefault(True)
        self.add_btn.clicked.connect(self.add)
        shut = QPushButton("Close")
        shut.clicked.connect(self.reject)
        row.addWidget(self.add_btn)
        row.addWidget(shut)
        lay.addLayout(row)
        self.number = 0  # the search shown: answers to older ones are dropped
        self.items: list[dict] = []
        self.busy = False
        self.stop = threading.Event()
        self.pool = ThreadPoolExecutor(4, thread_name_prefix="paint-library")
        self.later = QTimer(self)
        self.later.setSingleShot(True)
        self.later.setInterval(300)
        self.later.timeout.connect(self.search)
        self.words.textEdited.connect(lambda _t: self.later.start())
        self.site.currentIndexChanged.connect(lambda _i: self.search())
        self.found.connect(self._found)
        self.pictured.connect(self._pictured)
        self.moved.connect(lambda x: self.bar.setValue(int(1000 * x)))
        self.fetched.connect(self._fetched)
        self.finished.connect(self._shut)
        self._ready()
        self.search()

    def _emit(self, signal, *args) -> None:
        if self.stop.is_set():
            return
        try:
            signal.emit(*args)
        except RuntimeError:  # the window went away meanwhile
            pass

    # -- looking ---------------------------------------------------------------------------------------------------
    def search(self) -> None:
        from ..paint import library as L

        self.number += 1
        n, words, site = self.number, self.words.text(), SITES[self.site.currentText()]
        self.says.setText("Looking…")

        def look():
            try:
                self._emit(self.found, n, L.search(words, site, SHOWN), "")
            except Exception as e:  # noqa: BLE001 - said in the window
                self._emit(self.found, n, None, str(e))

        self.pool.submit(look)

    def _found(self, n: int, got, error: str) -> None:
        if n != self.number:
            return
        from ..paint import library as L

        self.list.clear()
        self.items = got["materials"] if got else []
        blank = QPixmap(ICON, ICON)
        blank.fill(Qt.GlobalColor.transparent)
        for i, m in enumerate(self.items):
            here = " · downloaded" if m["here"] else ""
            it = QListWidgetItem(QIcon(blank), m["name"])
            it.setToolTip(f"{m['name']} · {L.SOURCES[m['source']]} · {m['size_m']:g} m across{here}\n{', '.join(m['tags'][:8])}")
            self.list.addItem(it)
            self.pool.submit(self._picture, n, i, m)
        if error:
            self.says.setText(error)
        else:
            more = f", the first {len(self.items)} shown" if got["found"] > len(self.items) else ""
            away = "".join(f" {L.SOURCES[s]} could not be reached." for s in got["offline"])
            self.says.setText(f"{got['found']} material{'' if got['found'] == 1 else 's'}{more}.{away}")
        self._ready()

    def _picture(self, n: int, i: int, m: dict) -> None:
        from ..paint import library as L

        if n != self.number or self.stop.is_set():
            return
        try:
            f = L.picture(m["source"], m["id"])
        except Exception:  # noqa: BLE001 - a material without its picture is still listed
            return
        if f is not None:
            self._emit(self.pictured, n, i, str(f))

    def _pictured(self, n: int, i: int, file: str) -> None:
        it = self.list.item(i) if n == self.number else None
        px = QPixmap(file)
        if it is not None and not px.isNull():
            it.setIcon(QIcon(px))

    # -- adding ----------------------------------------------------------------------------------------------------
    def _ready(self) -> None:
        self.add_btn.setEnabled(not self.busy and 0 <= self.list.currentRow() < len(self.items))

    def add(self) -> None:
        from ..paint import library as L

        r = self.list.currentRow()
        if self.busy or not 0 <= r < len(self.items):
            return
        m, res = self.items[r], self.res.currentText()
        self.busy = True
        self.bar.setValue(0)
        self.bar.show()
        self.says.setText(f"Getting {m['name']} ({res})…")
        self._ready()

        def get():
            try:
                L.fetch(m["source"], m["id"], res, lambda d, t: self._emit(self.moved, d / t if t else 0.0), self.stop)
                self._emit(self.fetched, {**m, "res": res}, "")
            except Exception as e:  # noqa: BLE001 - said in the window
                self._emit(self.fetched, None, str(e))

        self.pool.submit(get)

    def _fetched(self, m, error: str) -> None:
        self.busy = False
        self.bar.hide()
        self._ready()
        if m is None:
            self.says.setText(error)
            return
        self.mode.send("paint_library_add", source=m["source"], material=m["id"], resolution=m["res"])
        self.says.setText(f"Added {m['name']} as a layer on top.")

    def _shut(self, _r: int = 0) -> None:
        self.stop.set()
        self.later.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.deleteLater()
