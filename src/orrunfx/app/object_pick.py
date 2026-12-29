# SPDX-License-Identifier: GPL-3.0-or-later
"""Several objects picked at once, and the menus that attach and group them (docs/ATTACH.md).

One of the picked objects is the active one: the sidebar shows it, and it is what the others are attached to. Shift+click adds
an object or makes it the active one, B or a drag in the Select tool draws a box, A picks everything.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF, QRectF, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication, QMenu

from ..camera.solve import cameras
from ..core import attach as AT
from ..core import constraints as CN
from ..core import groups as GR
from ..core import scene_objects as SO
from ..core import nodegraph as G
from ..core.commands import CommandError
from ..core.placing_nodes import PICTURE

CONSTRAINT_TIPS = {
    "copy_location": "Sits where the other one is, on the axes you pick",
    "copy_rotation": "Turns as the other one does, on the axes you pick",
    "copy_scale": "Grows and shrinks as the other one does",
    "copy_transforms": "Sits, turns and grows as the other one does",
    "limit_distance": "Stays within a distance of the other one, or outside it",
    "limit_location": "Goes no further than its limits",
    "limit_rotation": "Turns no further than its limits",
    "limit_scale": "Grows and shrinks no further than its limits",
    "track_to": "Always points at it, and stays upright",
    "damped_track": "Always points at it, by the shortest turn",
    "locked_track": "Turns about one axis only toward it, as a turret does",
    "floor": "Never goes through the other one's level, as on a floor",
    "follow_path": "Goes along the curve, starting at this frame",
    "lag": "Follows its own keys, parent and path late and softly",
    "spring": "Swings past where it goes and settles, as a hanging lantern does",
}
JOINT_TIPS = {
    "hinge": ("Hinge", "Turns where the two meet: a door, a lid, a wheel"),
    "slider": ("Slider", "Slides along a line: a drawer, a sliding door"),
    "piston": ("Piston", "Slides along a line and turns about it"),
    "ball": ("Ball", "Leans and turns any way: a tow bar, a lamp's neck"),
}
PIVOT_WORDS = {"middle": "Bounding Box Center", "own": "Individual Origins", "active": "Active Element"}
GROUPED = (("children", "Immediate Children"), ("all_children", "Children"), ("parent", "Parent"),
           ("siblings", "Siblings"), ("group", "Collection"), ("kind", "Type"))
COMMON = ("hand", "head", "forearm", "chest", "spine", "hips", "pelvis", "foot")  # the joints things are most often put on
SIDES = {"L": "Left", "R": "Right"}
FAR = 6  # px the mouse goes before a press in the Select tool is a box


def joint_word(name: str) -> str:
    """"hand.L" as people say it: "Left Hand"."""
    stem, _, side = name.rpartition(".")
    if side in SIDES and stem:
        return f"{SIDES[side]} {stem.replace('_', ' ').title()}"
    return name.replace("_", " ").replace(".", " ").title()


def common_joints(joints: list[str]) -> list[str]:
    out = [j for c in COMMON for j in joints if j.lower().split(".")[0].rstrip("0123456789_") == c]
    return list(dict.fromkeys(out))


def _app() -> QCoreApplication:
    app = QApplication.instance()
    assert app is not None
    return app


class Picks:
    """The several-objects half of ObjectOps."""

    if TYPE_CHECKING:
        win: Any
        current: Any
        picked: Any
        label: Any
        pictures: Any

        @property
        def graph(self) -> dict: ...
        end: Any
        select: Any

    pivot_at = "middle"
    done_word = ""  # said once the attach or detach that was asked for is made
    _others: tuple[str, ...] = ()
    _active: str | None = None

    # -- which objects --------------------------------------------------------------------------------
    def there(self, key: str) -> bool:
        return key in self.win.engine.scene.object_names() or self.end(key) is not None and not AT.is_camera(self.graph, key)

    def several(self) -> list[str]:
        """Every picked object, the active one last; [] when nothing is picked."""
        got = self.current()
        if got is None:
            return []
        others = [k for k in self._others if k != got[0] and self.there(k)] if self._active == got[0] else []
        return [*others, got[0]]

    def alone(self) -> None:
        """The next pick is of one object."""
        self._others, self._active = (), None

    def set_picked(self, keys: list[str], active: str | None = None) -> None:
        w = self.win
        keys = [k for k in dict.fromkeys(keys) if self.there(k)]
        self.alone()
        if not keys:
            w.deselect()
            return
        active = active if active in keys else keys[-1]
        now = self.current()
        if now is None or now[0] != active:
            w.select(active) if active in w.engine.scene.object_names() else self.select(active)
        self._active, self._others = active, tuple(k for k in keys if k != active)
        w._mark_rows()
        w._refresh_handles()
        w._fill_props()
        w._stage_sync()
        w._stage_edit_sync()
        w._refresh_empties()

    def toggle(self, key: str) -> None:
        """Shift+click: an object joins the others as the active one, and the active one leaves them."""
        keys = self.several()
        if keys and keys[-1] == key:
            self.set_picked(keys[:-1])
        else:
            self.set_picked([*(k for k in keys if k != key), key])

    def key_of(self, node: str) -> str | None:
        """The object a clicked surface belongs to."""
        g = self.graph
        if node in self.win.engine.scene.object_names():
            return node
        key = SO.of_node(g, node)
        if key is None and node in g["nodes"]:
            lone = g.get("display") or ""
            key = lone if lone in g["nodes"] and (node == lone or node in SO.upstream(g, lone)) else None
        return key

    def seen(self) -> list[str]:
        """The objects a box or "all" picks from: those shown in the view that may be picked."""
        from . import object_marks as MK

        scene = self.win.engine.scene
        off = self.win.viewport.unseen | MK.locked(scene)
        out = []
        for o in self.win.engine.list_objects()["objects"]:
            if o["id"] not in off and o.get("view", True) and not o.get("inside"):
                out.append(o["id"])
        return out

    def pick_all(self) -> None:
        got = self.seen()
        self.set_picked(got, (self.several() or [None])[-1])
        if not got:
            self.win.notice("There is nothing in the view to select", 3000)

    def invert(self) -> None:
        have = set(self.several())
        self.set_picked([k for k in self.seen() if k not in have])

    def grouped(self, what: str) -> None:
        got = self.picked("select what goes with it")
        if got is None:
            return
        try:
            keys = self.win.engine.find_objects(what, of=got[0])["objects"]
        except CommandError as e:
            self.win.notice(str(e), 5000)
            return
        keys = [k for k in keys if self.there(k)]
        if keys:
            self.set_picked(keys, got[0])
        else:
            has = {"children": "has no children", "parent": "has no parent", "siblings": "has no siblings", "all_children": "has no children", "group": "is in no collection"}
            self.win.notice(f"{self.label(got[0])} {has.get(what, 'has nothing like it in the scene')}", 4000)

    def pick_group(self, name: str) -> None:
        self.set_picked(GR.members(self.graph, name, deep=True))
        if not self.several():
            self.win.notice(f"{name} holds only cameras and lamps, which are picked one at a time", 5000)

    # -- the menus ------------------------------------------------------------------------------------
    def loose(self) -> list[str]:
        """What Attach works on when no object is picked: the camera whose settings show, or the lamp picked for lighting."""
        node = self.win.selected_node
        if node and node in cameras(self.win.engine.scene):
            return [node]
        lamp = getattr(getattr(self.win, "lighting_panel", None), "light_name", None)
        return [AT.LIGHT + lamp] if lamp and AT._light(self.win.engine.scene, AT.LIGHT + lamp) is not None else []

    def _word(self, key: str) -> str:
        return key[len(AT.LIGHT):] if key.startswith(AT.LIGHT) else self.label(key)

    def targets(self, kids: list[str]) -> list[str]:
        """What these can be attached to: any object that does not hang on one of them."""
        g = self.graph
        below = {c for k in kids for c in AT.children(g, k, deep=True)} | set(kids)
        rows = self.win.engine.list_objects()["objects"]
        scene = self.win.engine.scene
        lamps = [AT.LIGHT + li["name"] for li in (scene.lighting or {}).get("lights") or () if li.get("name")]
        return [k for k in (*(o["id"] for o in rows if not o.get("inside")), *cameras(scene), *lamps) if k not in below]

    def lamp(self) -> str | None:
        """The lamp picked in the Lighting card while that is what is being worked on."""
        w = self.win
        if (key := w.loose.picked()) is not None and key.startswith(AT.LIGHT):
            return key
        name = getattr(getattr(w, "lighting_panel", None), "light_name", None)
        on = name and getattr(w, "_bench_verb", None) == "Light" and AT._light(w.engine.scene, AT.LIGHT + name) is not None
        return AT.LIGHT + name if on else None

    def joints(self, key: str) -> list[str]:
        if not any(c.name == key for c in self.win.engine.scene.characters):
            return []
        try:
            return self.win.engine.character_joints(key)["joints"]
        except CommandError:
            return []

    def attach(self, kids: list[str], to: str, part: str = "", keep: bool = True, from_here: bool = False) -> None:
        w = self.win
        where = f"{joint_word(part)} of {self._word(to)}" if part and self.joints(to) else self._word(to)
        self.done_word = f"Attached {self._names(kids)} to {where}" + (f" from frame {w.slider.value()} on" if from_here else "")
        w._graph_edit("attach_object", objects=kids, to=to, part=part, keep=keep, frame=float(w.slider.value()), from_here=from_here)

    def meant(self) -> list[str]:
        """What Detach is about: the lamp being worked on, else what is picked."""
        lamp = self.lamp()
        return [lamp] if lamp else self.several() or self.loose()

    def detach(self, keep: bool = True, from_here: bool = False, kids: list[str] | None = None) -> None:
        w = self.win
        kids = kids or [k for k in self.meant() if AT.stages((self.graph.get("props") or {}).get(k))]
        if not kids:
            w.notice("Nothing selected has a parent", 4000)
            return
        self.done_word = f"Detached {self._names(kids)}" + (f" from frame {w.slider.value()} on" if from_here else "")
        w._graph_edit("detach_object", objects=kids, keep=keep, frame=float(w.slider.value()), from_here=from_here)

    def _names(self, keys: list[str]) -> str:
        return self._word(keys[0]) if len(keys) == 1 else f"{len(keys)} objects"

    @staticmethod
    def _needs_another(m: QMenu, word: str) -> None:
        a = m.addAction(word)
        a.setEnabled(False)
        a.setToolTip("There is no other object yet: add one first")

    def fill_attach(self, m: QMenu) -> None:
        """Attach To: the active object when several are picked, else any other object, on a joint if it has them."""
        m.clear()
        many = self.several()
        lamp = self.lamp()
        kids = [lamp] if lamp else many[:-1] if len(many) > 1 else many or self.loose()
        if not kids:
            m.addAction("Select What to Attach First").setEnabled(False)
            return
        to = many[-1:] if len(many) > 1 or lamp and many else self.targets(kids)
        if not to:
            self._needs_another(m, "Object")
            return
        frame = self.win.slider.value()
        ways = (("", {}, "They stay where they are now, and move with it"),
                (f"From Frame {frame} On", {"from_here": True}, "Picked up at this frame: before it they keep to what they did"),
                ("And Move There", {"keep": False}, "Their own place is counted from it"))
        for word, how, tip in ways:
            into = m if not word else m.addMenu(word)
            into.setToolTipsVisible(True)
            for k in to[:60]:
                self._add_target(into, kids, k, tip, how)

    def _add_target(self, m: QMenu, kids: list[str], to: str, tip: str, how: dict) -> None:
        joints = self.joints(to)
        if not joints:
            m.addAction(f"To {self._word(to)}", lambda: self.attach(kids, to, **how)).setToolTip(tip)
            return
        sub = m.addMenu(f"To {self._word(to)}")
        near = common_joints(joints)
        for j in near:
            sub.addAction(joint_word(j), lambda j=j: self.attach(kids, to, j, **how)).setToolTip(tip)
        rest = [j for j in joints if j not in near]
        if rest:
            more = sub.addMenu("Other Joints")
            for j in rest:
                more.addAction(joint_word(j), lambda j=j: self.attach(kids, to, j, **how)).setToolTip(tip)
        sub.addAction("Whole Character", lambda: self.attach(kids, to, **how)).setToolTip(tip)

    def curves(self, kids: list[str]) -> list[str]:
        """The objects made from a curve, for Follow Path."""
        at = AT.Places(self.graph, self.win.engine.scene, float(self.win.slider.value()), self.win.engine.motion)
        return [k for k in self.targets(kids) if CN.curve(at, k) is not None]

    def constrain(self, kids: list[str], type_: str, to: str = "", part: str = "") -> None:
        w = self.win
        self.done_word = f"{CN.LABELS[type_]}: {self._names(kids)}" + (f" to {self._word(to)}" if to and type_ in CN.TRACKS else f" on {self._word(to)}" if to else "")
        w._graph_edit("add_constraint", objects=kids, type=type_, target=to, part=part, frame=float(w.slider.value()))

    def joint(self, kids: list[str], to: str, moves: str) -> None:
        w = self.win
        self.done_word = f"{JOINT_TIPS[moves][0]}: {self._names(kids)} on {self._word(to)}"
        for k in kids:
            w._graph_edit("joint_objects", object=k, to=to, moves=moves, frame=float(w.slider.value()))

    def fill_constraints(self, m: QMenu, kids: list[str] | None = None) -> None:
        """Add Constraint: each kind with what it can aim at. With several picked, the active one is the target."""
        m.clear()
        many, to = self.several(), []
        if kids is None:
            lamp = self.lamp()
            kids = [lamp] if lamp else many[:-1] if len(many) > 1 else many or self.loose()
            to = many[-1:] if len(many) > 1 or lamp and many else []
        if not kids:
            m.addAction("Select an Object First").setEnabled(False)
            return
        any_, lines = to or self.targets(kids), self.curves(kids)
        lines = [k for k in to if k in lines] or lines
        m.setToolTipsVisible(True)
        heads = {"copy_location": "Transform", "track_to": "Tracking", "floor": "Relationship"}
        for t, tip in CONSTRAINT_TIPS.items():
            if t in heads:
                m.addSection(heads[t])
            if "target" not in CN.FIELDS[t]:
                m.addAction(CN.LABELS[t], lambda t=t: self.constrain(kids, t)).setToolTip(tip)
                continue
            names = lines if t == "follow_path" else any_
            if not names:  # nothing to aim at: one gray row, not a menu with nothing in it
                gray = m.addAction(CN.LABELS[t])
                gray.setEnabled(False)
                gray.setToolTip("Needs a curve: Add > Curve" if t == "follow_path" else "Needs another object")
                continue
            sub = m.addMenu(CN.LABELS[t])
            sub.setToolTipsVisible(True)
            for k in names[:60]:
                sub.addAction(self._word(k), lambda k=k, t=t: self.constrain(kids, t, k)).setToolTip(tip)
        m.addSeparator()
        joint = m.addMenu("Joint")
        joint.setToolTipsVisible(True)
        for k in any_[:60]:
            sub = joint.addMenu(f"To {self._word(k)}")
            sub.setToolTipsVisible(True)
            for moves, (word, tip) in JOINT_TIPS.items():
                sub.addAction(word, lambda k=k, moves=moves: self.joint(kids, k, moves)).setToolTip(tip)
        if not any_:
            self._needs_another(joint, "To Another Object")
        held = [k for k in kids if CN.rows(self.graph, k)]
        m.addSeparator()
        m.addAction("Clear Constraints", lambda: [self.win._graph_edit("remove_constraint", object=k) for k in held]).setEnabled(bool(held))

    def fill_detach(self, m: QMenu) -> None:
        m.clear()
        on = [k for k in self.meant() if AT.stages((self.graph.get("props") or {}).get(k))]
        for word, how in (("Clear Parent", {"keep": False}), ("Clear and Keep Transformation", {})):
            m.addAction(word, lambda how=how: self.detach(keep=how.get("keep", True), from_here=how.get("from_here", False)))
            m.actions()[-1].setEnabled(bool(on))
            m.actions()[-1].setToolTip("" if on else "It has no parent")

    def fill_parent(self, m: QMenu) -> None:
        """Object > Parent: what the picked objects can hang on, then the ways to let go."""
        self.fill_attach(m)
        many = self.several()
        m.addAction("To New Empty", self.win.parent_to_empty).setToolTip("Adds an empty in their middle that they move with" if many else "Select an object first")
        m.actions()[-1].setEnabled(bool(many))
        off = QMenu(m)
        self.fill_detach(off)
        m.addSeparator()
        m.addActions(off.actions())
        m.addAction(self.win.act_let_go)

    def fill_group(self, m: QMenu) -> None:
        m.clear()
        keys, g = self.several(), self.graph
        m.addAction("New Collection" + (f" of {self._names(keys)}" if keys else ""), self.new_group)
        mine = {n for k in keys for n in GR.of(g, k)}
        names = GR.names(g)
        if keys and names:
            for word, move in (("Add To", False), ("Move To", True)):
                sub = m.addMenu(word)
                for n in names:
                    sub.addAction(n, lambda n=n, move=move: self.win.send("group_objects", objects=keys, name=n, move=move))
        if mine:
            sub = m.addMenu("Remove from")
            for n in (n for n in names if n in mine):
                sub.addAction(n, lambda n=n: self.win.send("ungroup_objects", objects=keys, name=n))
            sub.addSeparator()
            sub.addAction("Every Collection", lambda: self.win.send("ungroup_objects", objects=keys))

    def free_group(self) -> str:
        """A name no group has."""
        have, i, name = set(GR.names(self.graph)), 1, "Collection"
        while name in have:
            i += 1
            name = f"Collection {i}"
        return name

    def new_group(self) -> None:
        name = self.free_group()
        self.win.send("group_objects", objects=self.several(), name=name)
        self.win.notice(f"Made {name}. Double-click it in the list to rename it", 5000)

    def fill_grouped(self, m: QMenu) -> None:
        m.clear()
        for what, word in GROUPED:
            m.addAction(word, lambda what=what: self.grouped(what)).setEnabled(self.current() is not None)

    def fill_pivot(self, m: QMenu) -> None:
        m.clear()
        for k, word in PIVOT_WORDS.items():
            a = m.addAction(word, lambda k=k: setattr(self, "pivot_at", k))
            a.setCheckable(True)
            a.setChecked(self.pivot_at == k)

    def _shapes_for(self, what: str) -> list[str] | None:
        """The picked shapes, or None with the reason said."""
        if self.picked(what) is None:
            return None
        sims = self.win.engine.scene.object_names()
        keys = [k for k in self.several() if k not in sims]
        if not keys:
            self.win.notice(f"{self.label(self.several()[-1])} is moved by the simulation: it starts at its own settings, so there is nothing to {what}", 6000)
            return None
        return keys

    def names_of(self, keys: list[str]) -> str:
        return self._names(keys)

    def _origin_rows(self, m: QMenu, rows, what: str, command: str, arg: str, done: str) -> None:
        m.clear()
        m.setToolTipsVisible(True)

        def run(word, value) -> None:
            keys = self._shapes_for(what)
            if keys is not None:
                self.done_word = f"{done.format(word)}: {self._names(keys)}"
                self.win._graph_edit(command, objects=keys, frame=float(self.win.slider.value()), **{arg: value})

        for row in rows:
            if row is None:
                m.addSeparator()
                continue
            word, tip, value = row
            m.addAction(word.replace("&", "&&"), lambda word=word, value=value: run(word, value)).setToolTip(tip)

    def fill_modifiers(self, m: QMenu, key: str | None = None) -> None:
        """Add Modifier, in Blender's two groups."""
        from ..core.modifier_commands import DEFORM, GENERATE, MODIFIERS

        m.clear()
        m.setToolTipsVisible(True)
        got = (key, True) if key else self.current()
        shapes = {o["id"] for o in self.win.engine.list_objects()["objects"] if o["kind"] == "field"}
        if got is None or got[0] not in shapes:
            m.addAction("Select a Shape First").setEnabled(False)
            return
        for word, types in (("Generate", GENERATE), ("Deform", DEFORM)):
            m.addSection(word)
            for t in types:
                if t == "mirror":  # Blender's order: Array, Bevel, Boolean, Mirror
                    self._boolean_with(m, got[0], shapes)
                m.addAction(MODIFIERS[t][0], lambda t=t: self.win._graph_edit("add_modifier", object=got[0], type=t)).setToolTip(MODIFIERS[t][2])

    def _boolean_with(self, m: QMenu, key: str, shapes: set) -> None:
        """Boolean, with each shape it can work with."""
        sub = m.addMenu("Boolean")
        sub.setToolTipsVisible(True)
        others = [o["id"] for o in self.win.engine.list_objects()["objects"] if o["id"] in shapes and o["id"] != key and not o["inside"]]
        for k in others[:60]:
            sub.addAction(f"With {self._word(k)}", lambda k=k: self.win._graph_edit("combine_objects", object=key, other=k, how="cut")).setToolTip(
                f"Cuts {self._word(k)} out; Operation in its settings joins or intersects instead")
        if not others:
            sub.setEnabled(False)
            sub.menuAction().setToolTip("It takes two shapes: add another one")

    def fill_apply(self, m: QMenu) -> None:
        """Ctrl+A, in Blender's order."""
        self._origin_rows(m, (("Location", "Its origin goes to the world's origin", "location"),
                              ("Rotation", "Its rotation reads 0", "rotation"), ("Scale", "Its scale reads 1", "scale"), None,
                              ("All Transforms", "Location, rotation and scale", "all"),
                              ("Rotation & Scale", "Its location stays", ["rotation", "scale"])), "apply", "apply_transforms", "what", "Applied {}")

    def fill_origin(self, m: QMenu) -> None:
        self._origin_rows(m, (("Geometry to Origin", "The shape's middle comes to its origin", "shape_to_origin"),
                              ("Origin to Geometry", "The middle of its box", "geometry"),
                              ("Origin to Center of Mass (Volume)", "The middle of its volume", "mass"),
                              ("Origin to World Origin", "0, 0, 0", "world")), "set the origin of", "set_origins", "to", "{}")

    def fill_snap(self, m: QMenu) -> None:
        """Shift+S: where the selection goes."""
        from . import handles_view as HV

        m.clear()
        m.setToolTipsVisible(True)

        def run(to: str) -> None:
            if self.picked("snap") is None:
                return
            keys = self.several()
            if to == "active" and len(keys) < 2:
                self.win.notice("Select what should move first, then Shift+click the object it goes to", 6000)
                return
            if to == "grid":
                at = [np.asarray(self.win.engine._origin_of(k, float(self.win.slider.value()))) / float(HV.SNAP_STEP) for k in keys]
                if all(np.allclose(p, np.round(p), atol=1e-6) for p in at):
                    self.win.notice(f"Already on the {HV.SNAP_STEP:g} m grid", 4000)
                    return
            self.done_word = f"Moved {self._names(keys[:-1] if to == 'active' else keys)} to " + {
                "grid": "the grid", "world": "the world origin"}.get(to, self._word(keys[-1]))
            self.win._graph_edit("snap_objects", objects=keys, to=to, step=float(HV.SNAP_STEP), frame=float(self.win.slider.value()))

        for word, tip, to in (("Selection to Grid", f"Each origin on the nearest {HV.SNAP_STEP:g} m (Preferences > Editing > Snap Distance)", "grid"),
                              ("Selection to World Origin", "Each origin at 0, 0, 0", "world"),
                              ("Selection to Active", "Each origin where the last one picked has its own", "active")):
            a = m.addAction(word, lambda to=to: run(to))
            a.setToolTip(tip)
            if to == "active" and len(self.several()) == 1:
                a.setEnabled(False)
                a.setToolTip("Select what should move first, then Shift+click the object it goes to")

    def popup(self, fill) -> None:
        """One of the menus above, at the mouse."""
        old = getattr(self, "_menu", None)
        if old is not None:
            old.close()
            old.deleteLater()
        self._menu = m = QMenu(self.win)
        fill(m)
        v = self.win.viewport
        at = QCursor.pos()
        m.popup(at if v.rect().contains(v.mapFromGlobal(at)) else v.mapToGlobal(v.rect().center()))

    # -- empties --------------------------------------------------------------------------------------
    def empties(self, data: dict | None = None, frame: float | None = None) -> list[tuple]:
        """[(object, 4x4 place, size, how it is drawn)] of every empty and reference picture shown at the frame in the view."""
        e = self.win.engine
        g = data if data is not None else self.graph
        at = float(self.win.slider.value()) if frame is None else frame
        rec = SO.records(g)
        rows = [(k, n) for k in {**dict.fromkeys(rec), **({g["display"]: None} if g.get("display") in g["nodes"] and SO.of_node(g, g["display"]) is None else {})}
                if (n := SO.end_of(g, k) or (k if k in g["nodes"] else None))]
        start = AT.starts(g, {n for _k, n in rows})
        rows = [(k, n) for k, n in rows if start[n] in ("empty", PICTURE)]
        if not rows:
            return []
        off = self.win.viewport.unseen
        where = AT.Places(g, e.scene, at, e.motion)
        out = []
        for k, n in rows:
            if k in off or not rec.get(k, {}).get("view", True):
                continue
            base = AT.base_of(g, n)
            M = where.place(k)
            if M is None:
                continue
            if g["nodes"][base]["type"] == PICTURE:
                p = G.Graph(g).params_at(base, at)
                out.append((k, M, float(p["size"]), self.pictures.shown(k, p, at, e.scene.settings.fps)))
                continue
            p = {"size": 0.25, "show": "axes", **g["nodes"][base]["params"]}
            out.append((k, M, float(p["size"]), str(p["show"])))
        self.pictures.keep_only([k for k, _n in rows])
        return out

    def is_picture(self, key: str) -> bool:
        node, g = self.end(key), self.graph
        return node is not None and g["nodes"][AT.base_of(g, node)]["type"] == PICTURE

    def is_empty(self, key: str) -> bool:
        node, g = self.end(key), self.graph
        return node is not None and g["nodes"][AT.base_of(g, node)]["type"] == "empty"

    def carried(self) -> np.ndarray | None:
        """How far the active object's handles go along with it: what it hangs on has moved it, and a part picked inside it is
        moved by the steps after that part. None when they turn or scale it too (the handles work in the object's own place;
        G, R and S work anywhere)."""
        got = self.current()
        e = self.win.engine
        if got is None or not got[1]:
            return np.zeros(3)
        at, end, node = float(self.win.slider.value()), self.end(got[0]), self.win.selected_node
        F = AT.moved_after(self.graph, node, end, at, e.scene.settings.fps) if end and node in self.graph["nodes"] else np.eye(4)
        if got[0] not in e.own_space and got[0] in AT.carried_names(self.graph):
            where = AT.Places(self.graph, e.scene, at, e.motion)
            F = where.hung(got[0]) @ F
            own = where.own(got[0])
            if own is not None and np.allclose(F[:3, :3], np.eye(3), atol=1e-6):  # its constraints turn it about its origin, or take that along
                F[:3, 3] += (where.carried(got[0]) @ own - where.hung(got[0]) @ own)[:3, 3]
        return F[:3, 3].copy() if np.allclose(F[:3, :3], np.eye(3), atol=1e-6) else None

    def ties(self) -> np.ndarray:
        """Line pairs from each picked object to what it hangs on, and from what hangs on it."""
        e, g = self.win.engine, self.graph
        keys = set(self.several())
        at = float(self.win.slider.value())
        where = AT.Places(g, e.scene, at, e.motion)
        out = []
        for k in AT.attached(g) if keys else ():
            now = AT.parent_at(g, k, at)
            if now is None or not ({k, now.parent} & keys):
                continue
            a, b = where.place(k), where.place(now.parent, now.type, now.part)
            if a is not None and b is not None:
                out.append(np.array([a[:3, 3], b[:3, 3]], np.float32))
        return np.concatenate(out) if out else np.zeros((0, 3), np.float32)


class BoxPick(QObject):
    """A box over the view that picks what it touches: B, then a drag; or a drag in the Select tool. Shift adds, Ctrl takes away."""

    def __init__(self, ops):
        super().__init__(ops)
        self.ops = ops
        self.on = False
        self.start: QPointF | None = None

    def begin(self, at: QPointF | None = None) -> None:
        """``at``: the button is down there already."""
        if self.on:
            return
        self.on, self.start = True, at
        _app().installEventFilter(self)
        v = self.ops.win.viewport
        if at is None:
            v.setFocus()
            v.setCursor(Qt.CursorShape.CrossCursor)
            self.ops.win.notice("Drag a box round what to select. Shift adds, Ctrl takes away, Esc cancels", 600000)

    def end(self) -> None:
        if not self.on:
            return
        was = self.start
        self.on, self.start = False, None
        _app().removeEventFilter(self)
        v = self.ops.win.viewport
        v.unsetCursor()
        self._show(None)
        if was is None:
            self.ops.win.notice("", 1)

    def _show(self, r: QRectF | None) -> None:
        layer = getattr(self.ops.win, "sel_layer", None)
        if layer is not None:
            layer.marks.set_box(r)

    def take(self, r: QRectF, mods) -> None:
        """Pick what the box touches."""
        ops = self.ops
        v = ops.win.viewport
        got = [k for k in ops.seen() if (q := v.object_rect(k)) is not None and r.intersects(q.adjusted(-0.5, -0.5, 0.5, 0.5))]
        have = ops.several()
        if mods & Qt.KeyboardModifier.ControlModifier:
            ops.set_picked([k for k in have if k not in got])
        elif mods & Qt.KeyboardModifier.ShiftModifier:
            ops.set_picked([*(k for k in got if k not in have), *have] if have else got)
        else:
            ops.set_picked(got)
        n = len(ops.several())
        ops.win.notice(f"{n} selected" if n else "Nothing selected", 2500)

    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        t = e.type()
        if not self.on:
            return False
        if t in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            if e.key() == Qt.Key.Key_Escape:
                if t == QEvent.Type.KeyPress:
                    self.end()
                e.accept()
                return True
            return False
        if t not in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease) or not (obj.isWidgetType() or obj.isWindowType()):
            return False
        at = QPointF(self.ops.win.viewport.mapFromGlobal(e.globalPosition()))
        if t == QEvent.Type.MouseButtonPress:
            if e.button() != Qt.MouseButton.LeftButton:
                self.end()
            else:
                self.start = at
        elif self.start is not None:
            box = QRectF(self.start, at).normalized()
            if t == QEvent.Type.MouseMove:
                self._show(box)
            elif e.button() == Qt.MouseButton.LeftButton:
                self.end()
                self.take(box, e.modifiers())
                return False  # the view hears the button go up too
        return True




__all__ = ["BoxPick", "FAR", "GROUPED", "PIVOT_WORDS", "Picks", "common_joints", "joint_word"]
