# SPDX-License-Identifier: GPL-3.0-or-later
"""The right-click menus (docs/UI_DESIGN.md "Right-click menus"): each names what was clicked and shows only what fits it, one short
screen of rows. What an object can do but the menu leaves out is under its last row, "All Object Actions".
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QWidget, QWidgetAction

from ..core import scene_objects as SO
from . import bone_panel as BP
from . import object_marks as MK
from .icons import icon
from .loose_objects import is_lamp
from .names import RIG
from .quick_menus import QuickMenu
from .stage import dialogs as DLG

MOST = 14  # rows a menu shows at once, its title left out
SIZE_WORDS = {"area": ("Size…", "m", 0.001, 100.0), "spot": ("Radius…", "m", 0.0, 100.0), "point": ("Radius…", "m", 0.0, 100.0),
              "sun": ("Angle…", "°", 0.0, 180.0)}


class ContextMenus:
    def __init__(self, win):
        self.win = win
        self.menu: QMenu | None = None  # the one opened last

    # -- building -------------------------------------------------------------------------------------
    def new(self, name: str, art: str) -> QMenu:
        """An empty menu under the name of what it is about."""
        if self.menu is not None:
            self.menu.close()
            self.menu.deleteLater()
        self.menu = m = QMenu(name, self.win)
        m.setToolTipsVisible(True)
        head = QWidget()
        row = QHBoxLayout(head)
        row.setContentsMargins(10, 4, 14, 5)
        row.setSpacing(8)
        pic, word = QLabel(), QLabel()
        pic.setPixmap(icon(art).pixmap(16, 16))
        word.setObjectName("menuTitle")
        word.setTextFormat(Qt.TextFormat.PlainText)
        word.setText(word.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 240))
        row.addWidget(pic)
        row.addWidget(word, 1)
        a = QWidgetAction(m)
        a.setDefaultWidget(head)
        a.setEnabled(False)
        m.addAction(a)
        m.addSeparator()
        return m

    @staticmethod
    def row(m: QMenu, word: str, do: Callable, art: str | None = None, tip: str = "", on: bool | None = None, enabled: bool = True) -> QAction:
        a = m.addAction(word)
        if art and on is None:  # a tick and a picture share one place
            a.setIcon(icon(art))
        if tip:
            a.setToolTip(tip)
        if on is not None:
            a.setCheckable(True)
            a.setChecked(on)
        a.setEnabled(enabled)
        a.triggered.connect(lambda _=False: do())
        return a

    @staticmethod
    def put(m: QMenu, *items) -> None:
        """The app's own rows and menus; None is a line."""
        for it in items:
            if it is None:
                m.addSeparator()
            elif isinstance(it, QMenu):
                m.addMenu(it)
            else:
                m.addAction(it)

    def sub(self, m: QMenu, word: str, art: str | None, fill: Callable[[QMenu], object]) -> QMenu:
        s = QMenu(word, m)
        s.setToolTipsVisible(True)
        if art:
            s.setIcon(icon(art))
        fill(s)
        m.addMenu(s)
        return s

    def show(self, m: QMenu, at: QPoint) -> None:
        QuickMenu(m, self.win._menu_search)
        m.popup(at)

    def everything(self, m: QMenu) -> None:
        self.put(m, None)
        self.sub(m, "All Object Actions", None, lambda s: self.put(s, *(a.menu() or a for a in self.win.object_menu.actions())))

    # -- in the view ----------------------------------------------------------------------------------
    def view(self, pos: QPointF) -> None:
        """A right click in the view, at a place in it."""
        w, v = self.win, self.win.viewport
        at = v.mapToGlobal(pos.toPoint())
        if w.edit_mode.mode == "edit":
            self.edit(pos, at)
            return
        if w.edit_mode.mode != "object" or w._brushing() or v.tool not in ("select", "move", "rotate", "scale"):
            return
        if w.rig.on and w.rig.name:
            self.pose(pos, at)
            return
        hit = v.pickable_at(pos)
        if hit is None:
            self.nothing(at)
            return
        if w.loose.there(hit):
            if w.loose.picked() != hit:
                w.loose.pick(hit)
            self.loose(hit, at)
            return
        key, inside = w.ops.key_of(hit) or hit, SO.parents(w.engine.scene.graph)
        while key in inside:
            key = inside[key]
        if key in MK.locked(w.engine.scene):  # it can't be picked in the view: as if nothing were there
            self.nothing(at)
            return
        if key not in w.ops.several():
            v.pick_at(pos)
        self.picked(at)

    def picked(self, at: QPoint) -> None:
        """The menu of what is picked now."""
        keys = self.win.ops.several()
        if (loose := self.win.loose.picked()) is not None:
            self.loose(loose, at)
        elif keys:
            m = self.several(keys) if len(keys) > 1 else self.object(keys[0])
            self.show(m, at)
        else:
            self.nothing(at)

    def nothing(self, at: QPoint) -> None:
        """An empty spot: what adds to the scene and what changes the view."""
        w = self.win
        m = self.new("View", "view3d")
        self.put(m, w.add_menu)
        keys, loose = w.ops.several(), w.loose.picked()
        if keys or loose:
            name = w.loose.name(loose) if loose else w.ops._names(keys)
            s = self.sub(m, f"Selected: {name}", None, lambda _s: None)
            if loose:
                self.fill_loose(s, loose)
            elif len(keys) > 1:
                self.fill_several(s)
            else:
                self.fill_object(s, keys[0])
        self.put(m, w.act_select_all, None)
        self.sub(m, "Viewport Shading", "shading_solid", self.fill_shading)
        self.put(m, w.view_menu, None, w.act_frame, w.act_show_all)
        self.show(m, at)

    def fill_shading(self, m: QMenu) -> None:
        from .main_window import shadings

        w = self.win
        for key, art, word, tip in shadings():
            self.row(m, word, lambda key=key: w.set_shading(key), art, tip, w.viewport.shading == key)

    # -- objects --------------------------------------------------------------------------------------
    def kind(self, key: str) -> str:
        """What an object is to its menu: person, shape, or sim (it has settings of its own and moves by simulation)."""
        s = self.win.engine.scene
        if any(c.name == key for c in getattr(s, "characters", None) or ()):
            return "person"
        return "sim" if key in s.object_names() else "shape"

    def object(self, key: str) -> QMenu:
        art = {"person": "person", "sim": "mod_physics", "shape": "outliner_ob_mesh"}[self.kind(key)]
        m = self.new(self.win.ops.label(key), art)
        self.fill_object(m, key)
        return m

    def fill_object(self, m: QMenu, key: str) -> None:
        w, kind = self.win, self.kind(key)
        if kind == "person":
            self.row(m, "Pose Mode", lambda: w.rig.set_on(True), "outliner_ob_armature", "Controls on the body to drag and key")
            self.sub(m, "Edit Person", "person", self.fill_person)
            if w.rig.name == key and (names := w.rig.poses()):
                self.sub(m, "Apply Pose", "armature_data", lambda s: [self.row(s, n, lambda n=n: w.rig.apply_pose(n)) for n in names])
        elif kind == "sim":
            self.put(m, w.act_props, w.act_cook, w.act_bake)
        else:
            shape = key in w.engine.scene.graph["nodes"] and w.edit_mode.field() is not None
            for mode, word, art in (("edit", "Edit Mode", "vertexsel"), ("sculpt", "Sculpt Mode", "sculptmode_hlt"), ("paint", "Paint Mode", "tpaint_hlt")):
                if shape:
                    self.row(m, word, lambda mode=mode: w.edit_mode.set_mode(mode), art)
            if key in SO.records(w.engine.scene.graph or {}):
                self.row(m, "Make It Posable…", lambda: w.show_creature(source=f"node:{SO.end_of(w.engine.scene.graph, key)}"), "armature_data", "Lay a skeleton in this shape")
            self.put(m, w.act_props)
        self.put(m, None, w.act_duplicate, w.act_rename, w.act_key, w.attach_menu, w.group_menu)
        if kind == "shape" and w.ops.others():
            self.sub(m, "Boolean", "mod_mask", lambda s: self.put(s, w.cut_menu, w.join_menu, w.overlap_menu))
        self.put(m, None, w.act_frame_selected, w.act_hide, w.act_delete)
        self.everything(m)

    def fill_person(self, m: QMenu) -> None:
        for i, word in enumerate(("Body", "Clothes", "Hair", "Moves", "Face", "Armor")):
            self.row(m, word, lambda i=i: self.win.show_person_tab(i))

    def several(self, keys: list[str]) -> QMenu:
        m = self.new(f"{len(keys)} Objects", "select_set")
        self.fill_several(m)
        return m

    def fill_several(self, m: QMenu) -> None:
        w = self.win
        if all(self.kind(k) == "shape" for k in w.ops.several()):
            self.put(m, w.act_join_shapes)
        self.put(m, w.group_menu, w.attach_menu, w.act_duplicate, w.act_key, w.clear_menu, w.pivot_menu, None,
                 w.act_frame_selected, w.act_local_view, w.act_hide, w.act_hide_others, w.act_delete)
        self.everything(m)

    # -- lamps and cameras ----------------------------------------------------------------------------
    def loose(self, key: str, at: QPoint) -> None:
        m = self.new(self.win.loose.name(key), "light_sun" if is_lamp(key) else "outliner_ob_camera")
        self.fill_loose(m, key)
        self.show(m, at)

    def fill_loose(self, m: QMenu, key: str) -> None:
        (self.fill_lamp if is_lamp(key) else self.fill_camera)(m, key)

    def _ends(self, m: QMenu, key: str) -> None:
        w = self.win
        self.put(m, None, w.act_rename, w.attach_menu, w.constraint_menu, None, w.act_frame_selected)
        self.row(m, "Delete", lambda: w.loose.delete(key), "trash", "Delete the selection  (X)")

    def fill_lamp(self, m: QMenu, key: str) -> None:
        w = self.win
        li, name = w.loose.lamp(key) or {}, w.loose.name(key)

        def put(**values) -> None:
            w.send("set_light", name=name, **values)

        def ask(word: str, what: str, lo: float, hi: float, suffix: str) -> None:
            got = DLG.ask_number(w, f"{word.rstrip('…')} of {name}", word.rstrip("…"), float(li.get(what, 0.0)), lo, hi, 3, f" {suffix}")
            if got is not None:
                put(**{what: got})

        kind = li.get("kind", "point")
        self.row(m, "Light Is On", lambda: put(enabled=not li.get("enabled", True)), None, "Whether it shines", bool(li.get("enabled", True)))
        unit = "W/m²" if kind == "sun" else "W"
        self.row(m, "Power…", lambda: ask("Power…", "power", 0.0, 1e9, unit), "light_sun", "How strong it is")
        word, suffix, lo, hi = SIZE_WORDS[kind]
        self.row(m, word, lambda: ask(word, "size", lo, hi, suffix), None, "Larger is softer")
        if kind == "spot":
            self.row(m, "Spot Size…", lambda: ask("Spot Size…", "spot_angle", 1.0, 180.0, "°"), None, "How wide its cone is")
        self.row(m, "Colour…", lambda: self.lamp_colour(name, li), "color")
        self.sub(m, "Aim At", "restrict_select_off", lambda s: self.fill_objects(s, lambda k: self.aim(name, k)))
        self.row(m, "Light Settings", lambda: (w._set_drawer("Lighting", True), w.loose.show_lamp(key)), "properties", "Everything it can do, in the sidebar")
        self.put(m, None)
        self.row(m, "Duplicate", lambda: w.loose.duplicate_lamp(key), "tool_duplicate")
        self._ends(m, key)

    def lamp_colour(self, name: str, li: dict) -> None:
        from .widgets import pick_colour

        def screen(x: float) -> float:
            x = min(max(x, 0.0), 1.0)
            return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055

        def light(x: float) -> float:
            return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

        got = pick_colour(QColor.fromRgbF(*(screen(float(c)) for c in li.get("color", (1, 1, 1)))), self.win, f"Colour of {name}")
        if got.isValid():
            self.win.send("set_light", name=name, color=[round(light(c), 5) for c in (got.redF(), got.greenF(), got.blueF())], use_temperature=False)

    def fill_objects(self, m: QMenu, do: Callable[[str], None]) -> None:
        rows = [k for k in self.win.ops.seen()]
        for k in rows:
            self.row(m, self.win.ops.label(k), lambda k=k: do(k))
        if not rows:
            self.row(m, "No Objects", lambda: None, enabled=False)

    def middle(self, key: str) -> list[float] | None:
        got = self.win.viewport.object_corners(key)
        return None if got is None or not len(got) else [round(float(x), 4) for x in got.mean(0)]

    def aim(self, lamp: str, key: str) -> None:
        if (at := self.middle(key)) is not None:
            self.win.send("set_light", name=lamp, target=at)

    def fill_camera(self, m: QMenu, key: str) -> None:
        w, cv, name = self.win, self.win.camera_view, self.win.loose.name(key)
        looking = cv.through is not None and getattr(w.viewport.camera, "node", None) == key

        def focal() -> None:
            from ..core.camera_commands import of_type

            g = w.engine.scene.graph
            lens = of_type(g, key, "camera_lens")
            now = float((g["nodes"][lens]["params"] if lens else {}).get("focal", 50.0))
            got = DLG.ask_number(w, f"Focal Length of {name}", "Focal length", now, 1.0, 5000.0, 1, " mm")
            if got is not None:
                w.send("direct_camera", camera=key, shot=[{"do": "lens", "focal": got}])

        def focus(k: str) -> None:
            on = k if k in w.engine.scene.object_names() else self.middle(k)
            if on is not None:
                w.send("focus_camera", camera=key, on=on, frame=cv.frame())

        self.row(m, "Look Through", lambda: cv.look(None if looking else key), "view_camera", "See the shot as this camera does", looking)
        self.row(m, "Set Active Camera", lambda: w.send("use_camera", camera=key), "outliner_ob_camera", "Renders use this one",
                 w.engine.scene.render.active_camera == key)
        self.row(m, "Camera to View", lambda: cv.place(key), "view3d", "Put it where the view looks from now")
        self.row(m, "Focal Length…", focal, None, "Longer brings the subject closer")
        self.sub(m, "Focus On", "restrict_select_off", lambda s: self.fill_objects(s, focus))
        self.row(m, "Camera Settings", lambda: (w._set_drawer("Lens", True), w._on_graph_node(key)), "properties", "Everything it can do, in the sidebar")
        self._ends(m, key)

    # -- Edit mode ------------------------------------------------------------------------------------
    def edit(self, pos: QPointF, at: QPoint) -> None:
        """A corner, edge, face or part in Edit Mode; the one under the mouse is picked first when it was not."""
        e = self.win.edit_mode
        if e.modal is not None:
            return
        hit = e.feature_at(pos)
        if hit is not None and hit not in e.selection:
            e.select([hit])
        kind, n = e._sel_kind(), len(e.selection)
        if hit is None or not n:
            self.edit_nothing(at)
            return
        plural = {"corner": "Corners", "edge": "Edges", "face": "Faces", "part": "Parts"}[kind]
        m = self.new(f"{n} {plural}" if n > 1 else kind.title(), {"corner": "vertexsel", "edge": "snap_edge", "face": "mesh_plane"}.get(kind, "mesh_cube"))

        def tool(word: str, name: str, art: str | None, key: str) -> None:
            self.row(m, word, lambda: e.start(name), art, f"{word}  ({key})")

        def one(word: str, name: str, key: str = "", art: str | None = None, on: bool = True) -> None:
            self.row(m, word, lambda: e.one_key(name), art, f"{word}  ({key})" if key else "", enabled=on)

        if kind == "corner":
            tool("Move", "move", "tool_move", "G")
            self.row(m, "Merge…", e.merge_pie, None, "Merge  (M)")
        elif kind == "edge":
            tool("Bevel", "bevel", "op_bevel", "Ctrl+B")
            tool("Crease", "crease", None, "Shift+E")
            tool("Edge Slide", "cslide", None, "G G")
            tool("Loop Cut", "loopcut", None, "Ctrl+R")
            one("Rip", "rip", "V")
        elif kind == "face":
            tool("Extrude", "extrude", "op_extrude", "E")
            tool("Inset", "inset", "op_inset", "I")
            tool("Spin", "spin", None, "Alt+E")
            one("Bridge Faces", "bridge", on=n == 2)
            one("Fill", "fill", "F")
        else:
            tool("Move", "move", "tool_move", "G")
            tool("Rotate", "rotate", "tool_rotate", "R")
            tool("Scale", "scale", "tool_scale", "S")
            one("Fill", "fill", "F")
            self.row(m, "Convert to Cage", e.to_cage, None, "Turns it into corners, edges and faces to pull")
        tool("Knife", "knife", "op_knife", "K")
        self.put(m, None)
        self.sub(m, "Select", "select_set", self.fill_edit_select)
        self.row(m, "Hide", e.hide_selected, "hide_off", "Hide  (H)")
        if kind == "part":
            one("Delete", "delete", "X", "trash")
        else:
            one("Dissolve", "dissolve", "Ctrl+X", "trash")
        self.show(m, at)

    def fill_edit_select(self, m: QMenu) -> None:
        e = self.win.edit_mode
        for word, how, key in (("All", "all", "A"), ("Linked", "linked", "L"), ("More", "grow", "Ctrl+Num+"), ("Less", "shrink", "Ctrl+Num-")):
            self.row(m, word, lambda how=how: e.run_select(how), None, f"{word}  ({key})")
        self.row(m, "Similar…", e.similar_menu, None, "Similar  (Shift+G)")

    def edit_nothing(self, at: QPoint) -> None:
        e = self.win.edit_mode
        m = self.new("Edit Mode", "vertexsel")
        for word, mode in (("Corners", "vertex"), ("Edges", "edge"), ("Faces", "face"), ("Parts", "part")):
            self.row(m, word, lambda mode=mode: e.set_select_mode(mode), None, f"Pick {word.lower()}", e.select_mode == mode)
        self.put(m, None)
        self.row(m, "Loop Cut", lambda: e.start("loopcut"), None, "Loop Cut  (Ctrl+R)")
        self.row(m, "Knife", lambda: e.start("knife"), "op_knife", "Knife  (K)")
        self.row(m, "Select All", lambda: e.run_select("all"), "select_set", "Select All  (A)")
        self.row(m, "Show Hidden", e.unhide, "hide_off", "Show Hidden  (Alt+H)", enabled=bool(e.hidden))
        self.put(m, None)
        self.row(m, "X-Ray", e.toggle_xray, "xray", "See and pick what is behind", e.xray)
        self.row(m, "Snap…", e.snap_pie, "snap_grid", "What a move sticks to")
        self.row(m, "Pivot…", e.pivot_pie, "orientation", "What a turn or a scale goes round")
        self.row(m, "Proportional Editing", e.toggle_proportional, None, "What is near moves along  (O)", e.prop_on)
        self.put(m, None)
        self.row(m, "Leave Edit Mode", lambda: e.set_mode("object"), None, "Back to Object Mode  (Tab)")
        self.show(m, at)

    # -- Pose mode ------------------------------------------------------------------------------------
    def pose(self, pos: QPointF, at: QPoint) -> None:
        """A control on a body, or the body when the click is beside them all."""
        from .rig_controls import RigGizmo

        w, r = self.win, self.win.rig
        got = w.viewport._handle_at(pos)
        self.pose_joint(r.joint_of(got[1]) if got is not None and isinstance(got[0], RigGizmo) else None, at)

    def fill_rig(self, m) -> None:
        """What the body's rig itself is made of."""
        w, r = self.win, self.win.rig
        self.row(m, "Paint Skin Weights", lambda: w.weights.toggle(True), "brush_data", "Which bones carry which skin, blue to red, with a brush")
        self.row(m, "Shapes and Drivers…", lambda: w.show_drivers(r.name), "pose_hlt", "Shapes added to the skin, and what moves by itself when something else does")
        self.row(m, "Joints and Motions…", lambda: w.show_creature(r.name), "armature_data", "A creature's joints, to move, and the motions a rigged file brought")

    def pose_joint(self, part: str | None, at: QPoint) -> None:
        """One joint of the body being posed, picked on the body or in the joint list; None: the body."""
        from .rig_controls import nice

        w, r = self.win, self.win.rig
        if part is not None:
            r.part, r.joint = part, r.turns.get(part, part)  # picked, and its pin left alone
            w._fill_props()
            w.viewport.update()
        m = self.new(nice(part) if part else f"{w.ops.label(r.name)}: Pose", "outliner_ob_armature")
        self.row(m, "Insert Keyframe", r.key, "keyframe_hlt", "Key the pose at this frame")
        if part is not None:
            if (limb := r.limb_of(part)) is not None:
                self.leads(m, limb)
            if (joint := r.joint_of(part)) in r.lim.sk.joints:
                self.sub(m, "Add Constraint", None, lambda s, joint=joint: BP.fill_add(w, s, joint))
            now = r.hold_state()
            self.sub(m, "On This Step", "pinned", lambda s: [self.row(s, word, lambda k=k: r.set_hold(k), on=k == now) for k, word in RIG["hold_states"].items()])
            if r.whole:
                self.row(m, "Pinned", lambda: r.click(part), None, "It stays where it is while the rest of the body moves", part in r.held())
        self.put(m, None)
        self.row(m, "Mirror Pose", r.mirror, "mod_mirror", "One side's pose on the other side too")
        self.row(m, "Flip Pose", r.flip, None, "Left and right change places")
        self.row(m, "Reset Pose", r.reset, "loop_back", "Back to the rest pose")
        if r.pins:
            self.row(m, "Clear Pins", r.clear_pins, "unpinned")
        self.put(m, None)
        self.row(m, "Save Pose…", self.save_pose, "preset", "Keep this pose in the body's library")
        names = r.poses()
        if names:
            self.sub(m, "Apply Pose", "armature_data", lambda s: [self.row(s, n, lambda n=n: r.apply_pose(n)) for n in names])
        self.put(m, None)
        self.sub(m, "Edit Person", "person", self.fill_person)
        self.sub(m, "Rig", "armature_data", self.fill_rig)
        self.row(m, "Leave Pose Mode", lambda: r.set_on(False))
        self.show(m, at)

    def leads(self, m, limb: str) -> None:
        """What leads an arm or leg: its hand or foot, or its joints."""
        r = self.win.rig
        end, led = "Hand" if limb.endswith("arm") else "Foot", r.led[limb]
        self.row(m, f"Led by Its {end} (IK)", lambda: r.lead(limb, 1.0), None, f"The {end.lower()} stays where it is while the body moves", led >= 0.5)
        self.row(m, "Led by Its Joints (FK)", lambda: r.lead(limb, 0.0), None, f"The {end.lower()} moves with the body", led < 0.5)
        if led > 0.0:
            page = self.win.pose_page
            self.sub(m, "Goes Along With", None, lambda s: [self.row(s, word, lambda k=k: r.lead(limb, follows=k), on=k == r.follows[limb])
                                                            for k, word in page.followed(limb).items()])  # fmt: skip

    def save_pose(self) -> None:
        name = DLG.ask_name(self.win, "Save Pose", "Name", go="Save")
        if name:
            self.win.rig.save_pose(name)

    # -- the object list ------------------------------------------------------------------------------
    def list_group(self, name: str, at: QPoint) -> None:
        m = self.new(name, "object_group")
        self.win._fill_group_row(m, name)
        self.show(m, at)

    def list_nothing(self, at: QPoint) -> None:
        w = self.win
        m = self.new("Objects", "outliner")
        self.put(m, w.add_menu)
        s = self.sub(m, "Group", "object_group", lambda _s: None)
        s.aboutToShow.connect(lambda: w.ops.fill_group(s))
        self.put(m, None, w.act_select_all, w.act_select_none, w.act_show_all)
        self.show(m, at)

    # -- the node editor ------------------------------------------------------------------------------
    def nodes(self, view, pos: QPoint) -> None:
        """A right click in the node editor, at a place in it."""
        from . import node_decor as D
        from .node_editor import EdgeItem, NodeItem

        at, sp = view.mapToGlobal(pos), view.mapToScene(pos)
        under = [i for i in view.scene().items(sp) if i.isVisible()]
        node = next(iter(view._nodes_at(sp, 1.0)), None)
        locked = view.asset_look is not None
        if isinstance(node, NodeItem) and node.sceneBoundingRect().contains(sp):
            if not node.isSelected():
                view.scene().clearSelection()
                node.setSelected(True)
            self.show(self.node(view, node, locked), at)
            return
        item = next((i for i in under if isinstance(i, (D.DotItem, D.NoteItem, D.BoxItem, EdgeItem))), None)
        if item is not None and not locked:
            self.show(self.node_part(view, item, sp), at)
            return
        m = self.new("Nodes", "nodetree")
        if not locked:
            self.row(m, "Add Node…", lambda: view.add_menu(sp).popup(at), "add", "Add Node  (Shift+A)")
            self.row(m, "Paste", lambda: view.paste(sp), None, "Paste  (Ctrl+V)", enabled=view.clipboard_nodes() is not None)
            self.row(m, "Sticky Note", lambda: view.add_note(sp), "text", "Sticky Note  (Shift+P)")
            self.put(m, None)
            self.row(m, "Arrange Nodes", view.tidy, None, "Arrange Nodes  (L)")
        self.row(m, "Find Node…", view.findRequested.emit, "viewzoom", "Find Node  (Ctrl+F)")
        self.row(m, "Frame All", lambda: view.frame_all(whole=True), "zoom_all", "Frame All  (Home)")
        if view.current_net is not None or locked:
            self.row(m, "Go Up", view.go_up, None, "Go Up  (U)")
        self.show(m, at)

    def node_part(self, view, item, sp: QPointF) -> QMenu:
        """A dot on a wire, a sticky note, a network box or a wire."""
        from . import node_decor as D

        def drop() -> None:
            view.scene().clearSelection()
            item.setSelected(True)
            view.delete_selected_decor()

        if isinstance(item, D.DotItem):
            m = self.new("Reroute", "nodetree")
            self.row(m, "Delete", drop, "trash", "The wire stays")
        elif isinstance(item, D.NoteItem):
            m = self.new("Sticky Note", "text")
            self.row(m, "Edit Text", item.edit, "greasepencil")
            self.row(m, "Delete", drop, "trash")
        elif isinstance(item, D.BoxItem):
            m = self.new(item.box.get("title") or "Network Box", "nodetree")
            self.row(m, "Rename", lambda: view.rename_box(item), "greasepencil")
            self.row(m, "Folded", lambda: view.request("set_network_box", {"box": item.id, "folded": not item.folded}), on=item.folded)
            self.row(m, "Delete the Box, Keep Its Nodes", drop, "trash")
        else:
            m, real = self.new("Wire", "nodetree"), item.edge.get("real", item.edge)
            self.row(m, "Add Reroute", lambda: item.add_dot(sp), "add", "A dot to bend the wire round")
            self.row(m, "Disconnect", lambda: self.win._graph_edit("disconnect", source=real["from"], output=real["out"], target=real["to"], input=real["in"]), "trash")
        return m

    def node(self, view, item, locked: bool) -> QMenu:
        """One node, or the several that are picked."""
        sel = view.selected_nodes()
        n, one = len(sel), item.node["id"]
        if n > 1:
            m = self.new(f"{n} Nodes", "nodetree")
        else:
            m = self.new(item.node.get("title") or one, "nodetree")
            if "flags" in item.node:
                for flag, word, key, tip in (("display", "Show in View", "R", "This node's result is what the view shows"),
                                             ("bypass", "Mute", "Q", "Its input goes through unchanged"),
                                             ("template", "Show as Wire", "W", "A wire drawing of it stays in the view")):
                    self.row(m, word, lambda flag=flag: view.flagToggled.emit(one, flag), None, f"{tip}  ({key})", bool(item.flags.get(flag)))
            if item.node.get("subnet") or str(item.node.get("type", "")).startswith("asset."):
                self.row(m, "Go Inside", lambda: view.dive(one), None, "Go Inside  (Enter)")
        self.row(m, "Frame Selected", view.frame_selected, "zoom_all", "Frame Selected  (F)")
        if n == 1:
            self.row(m, "Help", lambda: view.show_help(one), "info", "Help  (F1)")
        if locked:
            return m
        self.put(m, None)
        self.row(m, "Copy", view.copy_selected, None, "Copy  (Ctrl+C)")
        self.row(m, "Duplicate", view.duplicate, "tool_duplicate", "Duplicate  (Shift+D)")
        if n > 1:
            self.sub(m, "Arrange", None, lambda s: (self.row(s, "Along the Wires", view.tidy, None, "Along the Wires  (L)"),
                                                    self.row(s, "In a Row", lambda: view.align("row")),
                                                    self.row(s, "In a Column", lambda: view.align("column"))))
        else:
            self.row(m, "Swap For…", lambda: self._swap(view, one), None, "Another node in its place, its wires kept  (Shift+S)")
        self.sub(m, "Package", "object_group", lambda s: self.fill_package(s, view, sel))
        self.put(m, None)
        self.row(m, "Delete", lambda: self.win._graph_edit("delete_nodes", nodes=sel), "trash", "Delete  (X)")
        return m

    @staticmethod
    def _swap(view, node: str) -> None:
        if (m := view.swap_menu(node)) is not None:
            m.popup(view.cursor().pos())

    def fill_package(self, m: QMenu, view, sel: list[str]) -> None:
        self.row(m, "Network Box", view.box_selection, None, "A frame with a name round them  (Shift+O)")
        self.row(m, "Collapse into Subnet", view.collapse_selected, None, "One node that holds them  (Shift+C)")
        self.row(m, "Save as an Asset…", lambda: view.assetRequested.emit(list(sel)), None, "One node with its own settings, kept in the asset library")
        node = view.items_by_id[sel[0]].node if len(sel) == 1 else {}
        if str(node.get("type", "")).startswith("asset."):
            self.put(m, None)
            self.row(m, "Edit Asset in Place", lambda: view.editAssetRequested.emit(sel[0]))
            self.row(m, "Unpack Asset", lambda: view.unpackRequested.emit(sel[0]))
        elif node.get("subnet"):
            self.put(m, None)
            self.row(m, "Unpack Subnet", lambda: view.unpackSubnetRequested.emit(sel[0]))


__all__ = ["MOST", "ContextMenus"]
