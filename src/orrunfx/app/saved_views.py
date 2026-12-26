# SPDX-License-Identifier: GPL-3.0-or-later
"""Saved views in the window (docs/plans/everyday-interface.md, C2): View > Saved Views keeps the place you look from under
a name, with the scene; Alt+1 to Alt+9 go back to the first nine. The commands are in core/view_commands.py."""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMenu
from .stage import dialogs as DLG

KEYS = 9


class SavedViews:
    """The window's side of ``scene.views``; MainWindow owns one (``win.saved_views``)."""

    def __init__(self, win):
        self.win = win

    def views(self) -> list[dict]:
        return self.win.engine.scene.views

    def now(self) -> dict:
        """The view on screen, as save_view takes it (looking through a camera: the place the camera looks from)."""
        vp = self.win.viewport
        c = vp.camera.orbit() if vp.looking_through() else vp.camera
        return {"target": [float(v) for v in np.asarray(c.target, float)], "distance": float(c.distance), "yaw": float(c.yaw),
                "pitch": float(c.pitch), "fov": float(c.angle), "ortho": bool(c.ortho)}

    def _free_name(self) -> str:
        names = {v["name"] for v in self.views()}
        return next(n for i in range(1, 1000) if (n := f"View {i}") not in names)

    def save(self, name: str | None = None) -> None:
        """Keep the view on screen; with no name given, ask for one."""
        now = self.now()  # (as it is now, however long the name takes)
        if name is None:
            name = DLG.ask_name(self.win, "Save View", "Name", self._free_name(), "Save", "A name that is taken is replaced.")
            if name is None:
                return
        if name.strip():
            self.win.send_args("save_view", {"name": name.strip(), **now})
            self.win.notice(f"View saved: {name.strip()}")

    def go(self, i: int) -> bool:
        """Look from saved view number ``i`` (from 0)."""
        views, vp = self.views(), self.win.viewport
        if not 0 <= i < len(views):
            self.win.notice(f"No saved view {i + 1} yet: View > Saved Views > Save View…")
            return False
        v = views[i]
        if vp.looking_through():
            vp.leave_camera()
        c = vp.camera
        c.target, c.distance = np.asarray(v["target"], float), float(v["distance"])
        c.yaw, c.pitch, c.fov = float(v["yaw"]), float(v["pitch"]), float(v["fov"])
        c.ortho, c.on_axis = bool(v.get("ortho")), False
        vp.update()
        self.win.notice(v["name"], 1500)
        return True

    def rename(self, i: int, to: str | None = None) -> None:
        old = self.views()[i]["name"]
        if to is None:
            to = DLG.ask_name(self.win, "Rename View", "Name", old, "Rename")
            if to is None:
                return
        if to.strip() and to.strip() != old:
            self.win.send_args("rename_view", {"name": old, "to": to.strip()})

    def remove(self, i: int) -> None:
        self.win.send_args("remove_view", {"name": self.views()[i]["name"]})

    def fill(self, m: QMenu) -> None:
        """The Saved Views menu."""
        m.setToolTipsVisible(True)
        m.addAction("Save View…", self.save).setToolTip("Keep the place you look from now, with the scene")
        views = self.views()
        if not views:
            return
        m.addSeparator()
        for i, v in enumerate(views):
            a = m.addAction(v["name"].replace("&", "&&"), lambda i=i: self.go(i))
            if i < KEYS:
                a.setShortcut(QKeySequence(f"Alt+{i + 1}"))
        m.addSeparator()
        for word, do in (("Rename", self.rename), ("Delete", self.remove)):
            sub = m.addMenu(word)
            for i, v in enumerate(views):
                sub.addAction(v["name"].replace("&", "&&"), lambda i=i, do=do: do(i))
