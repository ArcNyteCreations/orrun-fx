# SPDX-License-Identifier: GPL-3.0-or-later
"""The Cameras panel (docs/CAMERAS.md): the scene's cameras, ready shots, what each camera is made of, and how the view through
one looks. Every change is one camera command, so it is one undo step and agents see the same thing in the Activity list."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..camera.shots import SHOTS
from ..core.camera_commands import chain_of, of_type
from ..core.nodegraph import NODE_TYPES
from ..core.render_camera import camera_of, cut_frames
from .widgets import PropPanel, page_of

# what can be added to a camera besides its body and lens, in the order it works: (kind, the button's word)
PARTS = (("focus", "Depth of Field"), ("rig", "Rig"), ("operator", "Camera Operator"), ("move", "Camera Move"), ("shake", "Camera Shake"),
         ("impact", "Impact Shake"), ("stereo", "Stereoscopy"))  # fmt: skip


class CamerasPanel(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.win, self.view = window, window.camera_view
        self.setObjectName("camerasPanel")
        self._loading = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._page())
        self.view._tell = self.reload
        self.reload()

    def _button(self, text: str, name: str, tip: str, run) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName(name)
        b.setToolTip(tip)
        b.clicked.connect(lambda _=False: run())
        return b

    def _page(self) -> QWidget:
        cameras, add, parts_box = (PropPanel(t) for t in ("Cameras", "Add Camera", "Camera Effects"))
        v = add.body_layout
        row = QHBoxLayout()
        self.shot = QComboBox()
        self.shot.setObjectName("cameraShot")
        for k, s in SHOTS.items():
            self.shot.addItem(s.label, k)
            self.shot.setItemData(self.shot.count() - 1, s.help, Qt.ItemDataRole.ToolTipRole)
        self.shot.currentIndexChanged.connect(lambda _i: self.shot_help.setText(SHOTS[self.shot.currentData()].help))
        row.addWidget(self.shot, 1)
        row.addWidget(self._button("New Camera", "cameraNew", "Adds this shot round the selected object, or the whole scene, as nodes you can change", self.new_camera))
        v.addLayout(row)
        self.shot_help = QLabel(SHOTS[self.shot.currentData()].help)
        self.shot_help.setObjectName("faint")
        self.shot_help.setWordWrap(True)
        v.addWidget(self.shot_help)
        v.addWidget(self._button("Camera Match…", "cameraPhoto", "Find the camera that took a photo, and paint what is traced in it on the land", lambda: self.win.show_match_photo()))
        v = cameras.body_layout
        self.list = QListWidget()
        self.list.setObjectName("cameraList")
        self.list.setFixedHeight(110)
        self.list.currentItemChanged.connect(lambda *_: self._parts_changed())
        self.list.itemDoubleClicked.connect(lambda it: self.view.look(it.data(Qt.ItemDataRole.UserRole)))
        v.addWidget(self.list)
        self.note = QLabel()
        self.note.setObjectName("faint")
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        g = QGridLayout()
        self.look = self._button("Look Through", "cameraLook", "See the shot as this camera does  (Num 0 for the active one; double-click a camera)", self.look_through)
        self.look.setCheckable(True)
        self.use = self._button("Set Active Camera", "cameraUse", "Renders and exports look through this camera", lambda: self._send("use_camera"))
        self.place = self._button("Align Active Camera to View", "cameraToView", "Put the camera where the view is  (Ctrl+Alt+Num 0)", self.to_view)
        self.settings_btn = self._button("Camera Settings", "cameraSettings", "Its lens, depth of field, sensor and the rest, on the Object page", self.show_settings)
        for b in (self.settings_btn, self.look, self.use, self.place):
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for b, at in ((self.settings_btn, (0, 0, 1, 2)), (self.look, (1, 0)), (self.use, (1, 1)), (self.place, (2, 0, 1, 2))):
            g.addWidget(b, *at)
        v.addLayout(g)
        self.lock = QCheckBox("Lock Camera to View")
        self.lock.setObjectName("cameraLock")
        self.lock.setToolTip("While looking through a camera, orbit, pan and zoom move it (Blender's Lock Camera to View)")
        self.lock.toggled.connect(self._locked)
        v.addWidget(self.lock)
        self.parts_box = parts_box
        parts_box.toggle.setToolTip("Each part is a node: a click shows its settings in Properties, or adds the part when the camera has none")
        parts = QGridLayout()
        self.parts: dict[str, QPushButton] = {}
        for i, (kind, word) in enumerate(PARTS):
            t = NODE_TYPES[f"camera_{kind}"]
            b = self._button(word, f"cameraPart_{kind}", t.help or word, lambda kind=kind: self.part(kind))
            b.setCheckable(True)
            self.parts[kind] = b
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)  # (the sidebar may be narrower than the words)
            parts.addWidget(b, i // 2, i % 2, 1, 2 if i == len(PARTS) - 1 and i % 2 == 0 else 1)
        parts_box.body_layout.addLayout(parts)
        return page_of(cameras, add, parts_box)

    # -- what is picked --------------------------------------------------------------------------------------------------
    def camera(self) -> str:
        it = self.list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it is not None else ""

    def _send(self, command: str, **args) -> None:
        if self.camera():
            self.win.send(command, camera=self.camera(), **args)

    def new_camera(self) -> None:
        self.win.send("create_camera", name=self.shot.currentText(), shot=self.shot.currentData(), subject=self.win.selected or "")
        self.view.show_new = True

    def show_camera(self, key: str) -> None:
        """This one is picked in the list."""
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == key:
                self.list.setCurrentRow(i)

    def show_settings(self) -> None:
        """Pick the camera and open the page with its settings."""
        if self.camera():
            self.win.loose.pick(self.camera())
            if self.win.stage is not None:
                self.win._side_page("Lens")

    def look_through(self) -> None:
        on = self.view.through is not None and getattr(self.view.vp.camera, "node", "") == self.camera()
        self.view.look(None if on else self.camera() or "")

    def to_view(self) -> None:
        if self.camera():
            self.view.place(self.camera())
        else:
            self.view.view_to_camera()

    def _locked(self, on: bool) -> None:
        self.view.vp.lock_camera = on

    def part(self, kind: str) -> None:
        """Show a part's settings, or add the part when the camera has none."""
        cam = self.camera()
        if not cam:
            self._parts_changed()
            return
        node = of_type(self.win.engine.scene.graph, cam, f"camera_{kind}")
        if node is not None:
            self.win.show_node(node)
        else:
            self.win.send("direct_camera", camera=cam, shot=[{"do": kind}])
        self._parts_changed()

    # -- following the scene -----------------------------------------------------------------------------------------------
    def reload(self) -> None:
        scene = self.win.engine.scene
        known = self.view.cameras()
        use = camera_of(scene, self.view.frame())
        had, self._loading = self.camera(), True
        self.list.clear()
        for k, p in known.items():
            it = QListWidgetItem(f"{p.get('name') or k}{'   · active' if k == use else ''}")
            it.setData(Qt.ItemDataRole.UserRole, k)
            it.setToolTip("Renders look through this one now" if k == use else "Double-click to look through it")
            self.list.addItem(it)
            if k == (had if had in known else use):
                self.list.setCurrentItem(it)
        if self.list.currentItem() is None and self.list.count():
            self.list.setCurrentRow(0)
        cuts = cut_frames(scene)
        if self.view.problem:
            self.note.setText(self.view.problem)
        elif not known:
            self.note.setText("No cameras. Renders use the current view.")
        else:
            self.note.setText(f"Cuts at frame {', '.join(map(str, cuts[:12]))}{' ...' if len(cuts) > 12 else ''}. Delete a marker to remove its cut." if cuts else "")
        if strain := self.view.strain(self.camera()):
            self.note.setText("\n".join(x for x in (self.note.text(), *strain) if x))
        self.note.setVisible(bool(self.note.text()))
        for w in (self.list, self.settings_btn, self.look, self.use, self.parts_box):  # nothing to do with a camera when there is none
            w.setVisible(bool(known))
        if self.lock.isChecked() != self.view.vp.lock_camera:
            self.lock.setChecked(self.view.vp.lock_camera)
        self._loading = False
        self._parts_changed()

    def _parts_changed(self) -> None:
        cam = self.camera()
        graph = self.win.engine.scene.graph
        cam = cam if cam in graph["nodes"] else ""
        has = {graph["nodes"][n]["type"] for n in chain_of(graph, cam)} if cam else set()
        for kind, b in self.parts.items():
            b.setEnabled(bool(cam))
            b.setChecked(f"camera_{kind}" in has)
        for b in (self.settings_btn, self.use):
            b.setEnabled(bool(cam))
        self.look.setChecked(self.view.through is not None and getattr(self.view.vp.camera, "node", None) == cam)


__all__ = ["CamerasPanel"]
