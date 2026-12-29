# SPDX-License-Identifier: GPL-3.0-or-later
"""The view's menus in Edit Mode, as in Blender: Select, Mesh, Vertex, Edge, Face. Each row says its key, and one
that doesn't fit what is selected is gray and says what to select."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu

from ..fields.features import owners_of

WORDS = ("Mesh", "Vertex", "Edge", "Face")  # shown in Edit Mode only
NEED = {"corner": "Select vertices first (press 1)", "edge": "Select edges first (press 2)", "face": "Select faces first (press 3)",
        "part": "Select a part first (4)"}  # fmt: skip


class EditMenus:
    def __init__(self, win):
        self.win = win
        self.rows: list[tuple[QAction, tuple[str, ...], int, str, str]] = []
        e = win.edit_mode
        start = lambda k: lambda: e.start(k, menu=True)  # noqa: E731
        one = lambda k: lambda: e.one_key(k)  # noqa: E731
        any_ = ("corner", "edge", "face", "part")
        self.menus: dict[str, QMenu] = {}

        m = self._menu("Select")
        for word, how, key in (("All", "all", "A"), ("Linked", "linked", "Ctrl+L"), ("More", "grow", "Ctrl++"), ("Less", "shrink", "Ctrl+-")):
            self._row(m, word, lambda how=how: e.run_select(how), key, () if how == "all" else any_)
        self._row(m, "None", lambda: e.select([]), "Alt+A", before=m.actions()[1])
        self._row(m, "Similar…", e.similar_menu, "Shift+G", any_)
        m.addSeparator()
        for word, mode, key in (("Vertex Select", "vertex", "1"), ("Edge Select", "edge", "2"), ("Face Select", "face", "3"), ("Part Select", "part", "4")):
            self._row(m, word, lambda mode=mode: e.set_select_mode(mode), key)

        m = self._menu("Mesh")
        t = m.addMenu("Transform")
        for word, k, key in (("Move", "move", "G"), ("Rotate", "rotate", "R"), ("Scale", "scale", "S")):
            self._row(t, word, start(k), key, any_, tool=k)
        self._row(m, "Snap…", e.snap_pie, "Shift+S")
        m.addSeparator()
        self._row(m, "Extrude", start("extrude"), "E", ("face",))
        self._row(m, "Merge…", e.merge_pie, "M", any_, tool="merge")
        self._row(m, "Spin", start("spin"), "", ("face",), most=1, tool="spin", tip="Sweeps the face round an edge of it, like a hinge")
        self._row(m, "Knife", start("knife"), "K")
        self._row(m, "Convert to Cage", e.to_cage, "", any_, tip="Turns the shape into vertices, edges and faces to pull")
        m.addSeparator()
        self._row(m, "Lock Selected", e.hide_selected, "H", any_, tip="It stays in view but can't be picked, until Alt+H")
        self._row(m, "Lock Unselected", lambda: e.hide_selected(unselected=True), "Shift+H", any_)
        self._row(m, "Unlock All", e.unhide, "Alt+H")
        m.addSeparator()
        self._row(m, "Dissolve", one("dissolve"), "Ctrl+X", ("corner", "edge", "face"), tool="dissolve")
        self._row(m, "Delete Part", one("delete"), "X", ("part",))

        m = self._menu("Vertex")
        self._row(m, "Move", start("move"), "G", ("corner",), tool="move")
        self._row(m, "Merge Vertices…", e.merge_pie, "M", ("corner",), tool="merge")
        self._row(m, "Dissolve Vertices", one("dissolve"), "Ctrl+X", ("corner",), tool="dissolve")

        m = self._menu("Edge")
        self._row(m, "Bevel Edges", start("bevel"), "Ctrl+B", ("edge",))
        self._row(m, "Edge Slide", start("cslide"), "", ("edge",), tool="cslide")
        self._row(m, "Edge Crease", start("crease"), "Shift+E", ("edge",), tool="crease")
        self._row(m, "Loop Cut and Slide", start("loopcut"), "Ctrl+R")
        self._row(m, "Rip", one("rip"), "V", ("edge",), tool="rip")
        m.addSeparator()
        self._row(m, "Dissolve Edges", one("dissolve"), "Ctrl+X", ("edge",), tool="dissolve")

        m = self._menu("Face")
        self._row(m, "Extrude Faces", start("extrude"), "E", ("face",))
        self._row(m, "Inset Faces", start("inset"), "I", ("face",))
        self._row(m, "Bridge Faces", one("bridge"), "", ("face",), least=2, most=2, tool="bridge")
        self._row(m, "Fill Hole", one("fill"), "F", ("face", "part"))
        m.addSeparator()
        self._row(m, "Dissolve Faces", one("dissolve"), "Ctrl+X", ("face",), tool="dissolve")

    def _menu(self, word: str) -> QMenu:
        m = self.menus[word] = QMenu(word, self.win)
        m.setToolTipsVisible(True)
        m.aboutToShow.connect(self.fit)
        return m

    def _row(self, m: QMenu, word: str, do: Callable, key: str = "", kinds: tuple[str, ...] = (), least: int = 1,
             most: int = 0, tip: str = "", before: QAction | None = None, tool: str = "") -> None:  # fmt: skip
        a = QAction(word + (f"\t{key}" if key else ""), m)
        a.triggered.connect(lambda _=False: do())
        m.insertAction(before, a) if before is not None else m.addAction(a)
        self.rows.append((a, kinds, least * 1000 + most, tip or word, tool))

    def fit(self) -> None:
        """Grays what the selection can't take, with what to select instead."""
        e = self.win.edit_mode
        n = len(e.selection)
        kind = e._sel_kind() if n else ""
        for a, kinds, count, tip, tool in self.rows:
            least, most = divmod(count, 1000)
            why = ""
            if kinds and kind not in kinds:
                why = NEED[kinds[0]] if len(kinds) < 4 else "Select something first"
            elif kinds and (n < least or (most and n > most)):
                why = "Select one face" if most == 1 else f"Select {least} faces"
            elif tool == "rip":
                why = "" if all(len(set(owners_of(x))) > 1 for x in e.selection) else "Select an edge where two shapes meet"
            elif tool:
                why = e.needs_cage(tool)
            a.setEnabled(not why)
            a.setToolTip(why or tip)


__all__ = ["EditMenus", "WORDS"]
