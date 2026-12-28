# SPDX-License-Identifier: GPL-3.0-or-later
"""The Cameras panel (docs/CAMERAS.md): the scene's cameras, ready shots, what each camera is made of, and how the view through
one looks. Every change is one camera command, so it is one undo step and agents see the same thing in the Activity list."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..camera.shots import SHOTS
from ..core import view_options as VO
from ..core.camera_commands import chain_of, of_type
from ..core.nodegraph import NODE_TYPES
from ..core.render_camera import camera_of, cut_frames
from .option_form import OptionForm
from .widgets import PropPanel, page_of

# what a camera is made of, in the order it works: (kind, the button's word)
PARTS = (("body", "Body"), ("lens", "Lens"), ("focus", "Focus"), ("rig", "Rig"), ("operator", "Operator"), ("move", "Move"), ("shake", "Shake"),
         ("impact", "Impact"), ("stereo", "Stereoscopy"))  # fmt: skip


class CamerasPanel(QWidget):
    def __init__(self, window):
        super().__init__(window)
        self.win, self.view = window, window.camera_view
        self.setObjectName("camerasPanel")
        self._loading = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("cameraTabs")
        lay.addWidget(self.tabs)
        self.tabs.addTab(self._cameras_tab(), "Cameras")
        self.form = OptionForm(VO.OPTIONS, VO.of(window.engine.scene), self._set_view, name="cameraViewOptions")
        self.tabs.addTab(self.form, "View")
        self.view._tell = self.reload
        self.reload()

    def _button(self, text: str, name: str, tip: str, run) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName(name)
        b.setToolTip(tip)
        b.clicked.connect(lambda _=False: run())
        return b

    def _cameras_tab(self) -> QWidget:
        add, cameras, parts_box, output = (PropPanel(t) for t in ("Add Camera", "Cameras", "Components", "Output"))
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
        self.use = self._button("Set Active", "cameraUse", "Renders and exports look through this camera", lambda: self._send("use_camera"))
        self.cut = self._button("Bind Camera to Marker", "cameraCut", "Cut to this camera at the playhead: a marker with its name", lambda: self._send("cut_to_camera", frame=int(self.view.frame())))
        self.place = self._button("Align Active Camera to View", "cameraToView", "Put the camera where the view is  (Ctrl+Alt+Num 0)", self.to_view)
        for b, at in ((self.look, (0, 0)), (self.use, (0, 1)), (self.cut, (1, 0, 1, 2)), (self.place, (2, 0, 1, 2))):
            g.addWidget(b, *at)
        v.addLayout(g)
        self.lock = QCheckBox("Lock Camera to View")
        self.lock.setObjectName("cameraLock")
        self.lock.setToolTip("While looking through a camera, orbit, pan and zoom move it (Blender's Lock Camera to View)")
        self.lock.toggled.connect(self._locked)
        v.addWidget(self.lock)
        parts_box.toggle.setToolTip("Each part is a node: a click shows its settings in Properties, or adds the part when the camera has none")
        parts = QGridLayout()
        self.parts: dict[str, QPushButton] = {}
        for i, (kind, word) in enumerate(PARTS):
            t = NODE_TYPES[f"camera_{kind}"]
            b = self._button(word, f"cameraPart_{kind}", t.help or word, lambda kind=kind: self.part(kind))
            b.setCheckable(True)
            self.parts[kind] = b
            parts.addWidget(b, i // 3, i % 3)
        parts_box.body_layout.addLayout(parts)
        v = output.body_layout
        self.takes = self._button("Render Takes", "cameraTakes", "Render the play range once through each camera that has Render As Its Own Take on, from the same simulation",
                                  lambda: self.win.render_takes())
        v.addWidget(self.takes)
        v.addWidget(self._button("Match Photo…", "cameraPhoto", "Find the camera that took a photo, and paint what is traced in it on the land", lambda: self.win.show_match_photo()))
        return page_of(add, cameras, parts_box, output)

    # -- what is picked --------------------------------------------------------------------------------------------------
    def camera(self) -> str:
        it = self.list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it is not None else ""

    def _send(self, command: str, **args) -> None:
        if self.camera():
            self.win.send(command, camera=self.camera(), **args)

    def new_camera(self) -> None:
        self.win.send("create_camera", name=self.shot.currentText(), shot=self.shot.currentData(), subject=self.win.selected or "")
        self._pick_new = self.view.show_new = True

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

    def _set_view(self, key: str, value) -> None:
        if not self._loading:
            self.view._set(**{key: value})

    # -- following the scene -----------------------------------------------------------------------------------------------
    def reload(self) -> None:
        scene = self.win.engine.scene
        known = self.view.cameras()
        use = camera_of(scene, self.view.frame())
        had, self._loading = self.camera(), True
        fresh = [k for k in known if k not in {self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())}]
        if getattr(self, "_pick_new", False) and fresh:
            had, self._pick_new = fresh[-1], False
            QTimer.singleShot(0, self, lambda key=had: self.win.loose.pick(key))  # its settings show, as a new light's do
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
        self.form.load(VO.of(scene))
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
        for b in (self.use, self.cut, self.takes):
            b.setEnabled(bool(cam))
        self.look.setChecked(self.view.through is not None and getattr(self.view.vp.camera, "node", None) == cam)


__all__ = ["CamerasPanel"]
