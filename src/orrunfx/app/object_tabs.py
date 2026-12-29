# SPDX-License-Identifier: GPL-3.0-or-later
"""The Properties tabs of an object, as in Blender: Object, Modifiers, Physics, Constraints and Material. One panel builds all their
boxes (transform_panel.fill and what comes under it); a tab shows the boxes that carry its name. The sidebar draws the tabs
(stage/sidebar.py ``set_trays``, the same column a simulated object's trays use)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QWidget

TAB = "objectTab"  # the property of a box that says which tab it is on; without one it is on Object
# key -> (icon, word), top to bottom
WORDS = {"MODIFIERS": ("modifiers", "Modifiers"), "PHYSICS": ("physics", "Physics"), "CONSTRAINTS": ("linked", "Constraints"),
         "MATERIAL": ("shading_rendered", "Material")}  # fmt: skip


class Tab:
    """What the sidebar asks of a tab."""

    def __init__(self, key: str):
        self.key = key

    def toolTip(self) -> str:
        return WORDS.get(self.key, ("", "Object"))[1]

    def isEnabled(self) -> bool:
        return True


def put(box: QWidget, tab: str) -> QWidget:
    """Put a box on a tab."""
    box.setProperty(TAB, tab)
    return box


class ObjectTabs:
    """Which boxes of the picked object's settings show. ``state`` is kept from one object to the next: the tab stays, as in Blender."""

    def __init__(self, layout, state: dict):
        self.state = state
        self.boxes = [it.widget() for i in range(layout.count()) if (it := layout.itemAt(i)) is not None and it.widget() is not None]
        there = {b.property(TAB) for b in self.boxes}
        self.tabs = {k: Tab(k) for k in ("DATA", *(k for k in WORDS if k in there))}
        self.told: Callable[[], None] | None = None
        self.show_tray(state.get("tray", "DATA"), keep=False)

    def dock(self, told: Callable[[], None]) -> None:
        self.told = told

    def show_tray(self, key: str, keep: bool = True) -> None:
        """Show a tab; ``keep``: the next object opens on it too (one without that tab shows Object, and leaves the choice alone)."""
        if keep:
            self.state["tray"] = key
        self.shown = now = key if key in self.tabs else "DATA"
        for b in self.boxes:
            b.setVisible((b.property(TAB) or "DATA") == now)
        if self.told is not None:
            self.told()

    def reveal(self, box: QWidget) -> None:
        """Open the tab a box (or something in it) is on."""
        at = next((b for b in self.boxes if b is box or b.isAncestorOf(box)), None)
        if at is not None:
            self.show_tray(at.property(TAB) or "DATA")


__all__ = ["TAB", "WORDS", "ObjectTabs", "put"]
