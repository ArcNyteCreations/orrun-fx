# SPDX-License-Identifier: GPL-3.0-or-later
"""Lamps and cameras as things in the scene: drawn in the view, clicked there or in the object list, renamed and deleted like
anything else. They are not objects of the scene (core/scene_objects.py): a lamp belongs to the shot's lighting, a camera is a chain
of nodes. A lamp is written ``light:name`` (core/attach.py), a camera by its node.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QTreeWidgetItem

from ..camera import solve as S
from ..core import attach as AT
from ..core import groups as GR
from ..look.lighting import keeps_studio
from . import light_handles as LH
from .icons import icon
from .theme import TOKENS

LOOSE_ROW = Qt.ItemDataRole.UserRole + 10  # a list row's lamp or camera
NEAR = 9.0  # px: how close to its lines a click picks one


def is_lamp(key: str) -> bool:
    return key.startswith(AT.LIGHT)


class LooseObjects:
    """The window's lamps and cameras."""

    def __init__(self, win):
        self.win = win
        self._lamp: str | None = None  # the lamp picked, while nothing else is
        self._page: str | None = None  # the sidebar page to go back to when it is no longer picked

    # -- what there is --------------------------------------------------------------------------------
    @property
    def scene(self):
        return self.win.engine.scene

    def lamps(self) -> list[dict]:
        """The shot's own lights. The default studio's light, as long as nobody changed it, is the view's and no object."""
        d = self.scene.lighting
        return [] if keeps_studio(d) else [li for li in (d or {}).get("lights") or () if li.get("name")]

    def lamp(self, key: str) -> dict | None:
        return next((li for li in self.lamps() if AT.LIGHT + li["name"] == key), None)

    def cameras(self) -> dict[str, dict]:
        return S.cameras(self.scene)

    def name(self, key: str) -> str:
        if is_lamp(key):
            return key[len(AT.LIGHT):]
        return (self.cameras().get(key) or {}).get("name") or key

    def there(self, key: str | None) -> bool:
        return key is not None and (self.lamp(key) is not None if is_lamp(key) else key in self.cameras())

    def picked(self) -> str | None:
        """The lamp or camera that is picked; None when an object is, or nothing."""
        w = self.win
        if w.selected is None and w.selected_node is None and self._lamp and self.there(self._lamp):
            return self._lamp
        node = w.selected_node
        return None if w.selected or node is None else self.camera_of(node)

    def camera_of(self, node: str) -> str | None:
        """The camera a node belongs to: its own, or the one its lens, body or rig goes into."""
        g = self.scene.graph or {}
        if node not in g.get("nodes", {}) or not AT.is_camera(g, node):
            return None
        known, todo, seen = self.cameras(), [node], set()
        while todo:
            k = todo.pop()
            if k in known:
                return k
            seen.add(k)
            todo += [e["to"] for e in g.get("links", ()) if e["from"] == k and e["to"] not in seen]
        return None

    # -- picking --------------------------------------------------------------------------------------
    def pick(self, key: str) -> None:
        w = self.win
        if not self.there(key):
            return
        w.ops.alone()
        if is_lamp(key):
            w.deselect()
            self._lamp = key
            if w.stage is not None and w.stage.side_page() is not None and w.stage.sidebar.page != "Lighting":
                self._page = w.stage.sidebar.page
                w._set_drawer("Lighting", True)
            self.show_lamp(key)
            w._refresh_handles()
        else:
            self.let_go()
            w.node_view.select_node(key)
            w._on_graph_node(key)
        self.mark_rows()
        w._refresh_empties()
        w._stage_sync()
        w.notice(f"{self.name(key)} selected", 2500)

    def show_lamp(self, key: str) -> None:
        p = self.win.lighting_panel
        p.tabs.setCurrentIndex(next(i for i in range(p.tabs.count()) if p.tabs.tabText(i) == "Lights"))
        names = [p.lamp_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(p.lamp_list.count())]
        if self.name(key) in names:
            p.lamp_list.setCurrentRow(names.index(self.name(key)))

    def let_go(self) -> None:
        """Something else is picked, or nothing: the sidebar shows what it showed before the lamp."""
        if self._lamp is None:
            return
        self._lamp, page, w = None, self._page, self.win
        self._page = None
        if page and w.stage is not None and w.stage.side_page() is not None and w.stage.sidebar.page == "Lighting":
            w._side_page(page)

    def renamed(self, was: str, to: str) -> None:
        if self._lamp == was:
            self._lamp = to

    # -- in the view ----------------------------------------------------------------------------------
    def marks(self) -> list[tuple[str, np.ndarray, bool]]:
        """(key, line pairs, on) of every lamp where it is at the frame on show."""
        if not self.lamps():
            return []
        from ..look import look_from_dict
        from ..look.lighting import frame

        w, now = self.win, float(self.win.slider.value())
        look = AT.carry_look(look_from_dict(self.scene.lighting), self.scene, now, w.engine.motion, view=True)
        centre = (0.0, 0.0, 1.0)
        if any(li.kind == "sun" for li in look.lights):  # a sun has no place: it is drawn up-light of the subject
            try:
                centre = frame(*w.engine._subject("")).at(0.0, 0.0, 0.6)
            except Exception:  # noqa: BLE001 - a scene mid-change: the stage's middle
                pass
        at = self.picked()
        out = []
        for li in look.lights:
            key = AT.LIGHT + li.name
            if key == at:  # its handle draws it
                continue
            d = {k: getattr(li, k) for k in ("kind", "position", "direction", "size", "size_y", "shape", "spot_angle")}
            out.append((key, LH.outline(d, LH.place(d, centre)), bool(li.enabled)))
        return out

    def place(self, key: str) -> np.ndarray | None:
        """Where it stands at the frame on show."""
        if is_lamp(key):
            li = self.lamp(key)
            return None if li is None else LH.place(li)
        return next((np.asarray(c.eye(), float) for c in self.win.viewport.shot_cameras if c.node == key), None)

    def at(self, pos) -> str | None:
        """The lamp or camera whose lines are within a few pixels of a screen point."""
        v = self.win.viewport
        g = v.view_options or {}
        lines = [(k, pts) for k, pts, _on in v.lamp_marks] if g.get("lamps", True) else []
        if g.get("bodies"):
            from . import shot_view as SV

            here = getattr(v.camera, "node", None)
            lines += [(c.node, SV.body_lines(c, g["body_size"])) for c in v.shot_cameras if c.node != here]
        off = GR.off(self.scene.graph, "pick")
        key, at = near([(k, pts) for k, pts in lines if k not in off], v.pane_at(pos), pos)
        if key is None:
            return None
        o, d = v._ray(pos)
        ahead = min((t for t, name, _person in v._things(pos) if name is not None), default=np.inf)
        return None if ahead < 0.99 * float((at - np.asarray(o, float)) @ (np.asarray(d, float) / np.linalg.norm(d))) else key  # behind something

    # -- in the list ----------------------------------------------------------------------------------
    def rows(self) -> None:
        """The Lamps and Cameras of the object list."""
        w = self.win
        cams = {k: p.get("name") or k for k, p in self.cameras().items()}
        for title, art, tint, names in (("Lights", "light_sun", "state.warning", {AT.LIGHT + li["name"]: li["name"] for li in self.lamps()}),
                                        ("Cameras", "outliner_ob_camera", "text", cams)):
            if not names:
                continue
            g = QTreeWidgetItem([title, ""])
            g.setForeground(0, w.outliner.palette().placeholderText().color())
            g.setFlags(Qt.ItemFlag.ItemIsEnabled)
            w.outliner.addTopLevelItem(g)
            for key, name in names.items():
                it = QTreeWidgetItem([name, "", ""])
                it.setData(0, LOOSE_ROW, key)
                it.setIcon(0, icon(art, tint if tint in TOKENS else "text"))
                it.setToolTip(0, "Click selects it, a double click renames it")
                li = self.lamp(key) if is_lamp(key) else None
                if li is not None:
                    on = bool(li.get("enabled", True))
                    w._set_eye(it, on)
                    it.setToolTip(1, "Switch this lamp off" if on else "Switch this lamp on")
                g.addChild(it)
            g.setExpanded(True)
        self.mark_rows()

    def row(self, key: str) -> QTreeWidgetItem | None:
        return next((it for it in self.win._list_rows() if it.data(0, LOOSE_ROW) == key), None)

    def mark_rows(self) -> None:
        at, tree = self.picked(), self.win.outliner
        was = tree.blockSignals(True)
        for it in self.win._list_rows():
            if at is not None or it.data(0, LOOSE_ROW):
                it.setSelected(at is not None and it.data(0, LOOSE_ROW) == at)
        tree.blockSignals(was)

    # -- edits ----------------------------------------------------------------------------------------
    def rename(self, key: str, to: str) -> None:
        to = " ".join(to.split())
        if not to or to == self.name(key):
            return
        if is_lamp(key):
            if any(x["name"] == to for x in self.lamps()):
                self.win.notice(f"There is already a light named {to}", 5000)
                return
            self.win.send("set_light", name=self.name(key), rename=to)
            self.renamed(key, AT.LIGHT + to)
        else:
            self.win._graph_edit("set_node_param", name=key, param="name", value=to)

    def chain(self, camera: str) -> list[str]:
        """The nodes a camera is made of: itself and what only it uses."""
        g = self.scene.graph
        links, out = g.get("links", ()), [camera]
        grew = True
        while grew:
            grew = False
            for e in links:
                k = e["from"]
                if e["to"] in out and k not in out and AT.is_camera(g, k) and all(x["to"] in out for x in links if x["from"] == k):
                    out.append(k)
                    grew = True
        return out

    def delete(self, key: str) -> None:
        w, name = self.win, self.name(key)
        if is_lamp(key):
            self.let_go()
            w.send("remove_light", name=name)
        else:
            if getattr(w.viewport.camera, "node", None) == key:
                w.camera_view.look(None)
            w.deselect()
            w._graph_edit("delete_nodes", nodes=self.chain(key))
        w.notice(f"Deleted {name}", 3000)

    def duplicate_lamp(self, key: str) -> None:
        li: dict[str, Any] = dict(self.lamp(key) or {})
        names = {x["name"] for x in self.lamps()}
        stem = li.pop("name")
        name = next(n for i in range(2, 10_000) if (n := f"{stem} {i}") not in names)
        aim = np.asarray(li.pop("direction"), float)
        at = np.asarray(li.pop("position"), float) + (0.5, 0.0, 0.0)
        keep = {k: v for k, v in li.items() if k not in ("kind", "power")}
        self.win.send("add_light", kind=li["kind"], name=name, position=at.tolist(), target=(at + aim).tolist(), power=float(li["power"]), **keep)

    def shake(self) -> None:
        """After an edit: a lamp that is gone is no longer picked."""
        if self._lamp is not None and not self.there(self._lamp):
            self.let_go()


def near(lines: list[tuple[str, np.ndarray]], pane: tuple, pos, reach: float = NEAR) -> tuple[str | None, np.ndarray]:
    """(key, the point) of the line pairs drawn nearest to a screen point, within ``reach`` pixels."""
    x0, y0, w, h, cam = pane
    if not QRectF(x0, y0, w, h).contains(pos):
        return None, np.zeros(3)
    at, best, name, where = np.array([pos.x() - x0, pos.y() - y0]), reach, None, np.zeros(3)
    for key, pts in lines:
        if not len(pts):
            continue
        xy, z = cam.project(np.asarray(pts, float), max(1, w), max(1, h))
        a, b = np.asarray(xy[0::2], float), np.asarray(xy[1::2], float)
        ok = (np.asarray(z[0::2]) > 0.01) & (np.asarray(z[1::2]) > 0.01)
        if not ok.any():
            continue
        a, b = a[ok], b[ok]
        t = np.clip(np.sum((at - a) * (b - a), 1) / np.maximum(np.sum((b - a) ** 2, 1), 1e-9), 0, 1)
        d = np.linalg.norm(a + t[:, None] * (b - a) - at, axis=1)
        i = int(np.argmin(d))
        if d[i] < best:
            best, name = float(d[i]), key
            p, q = np.asarray(pts, float)[0::2][ok][i], np.asarray(pts, float)[1::2][ok][i]
            where = p + t[i] * (q - p)
    return name, where
