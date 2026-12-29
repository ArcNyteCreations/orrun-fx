# SPDX-License-Identifier: GPL-3.0-or-later
"""The window that makes anything posable (docs/POSING.md, "Creatures of your own"): pick a mesh, pick a ready skeleton, press one button;
then drag the joints that sit wrong and work the skin out again. A file that is rigged already keeps its own bones and motions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from ..character.creature_commands import KINDS, LIBRARY, NODE
from ..core import character_view as CV
from . import handles_view as HV
from .pose_page import _button, _combo, _faint
from .stage import dialogs as DLG
from .widgets import box_up, section_head
from .widgets import RealSpinBox, WholeSpinBox

OWN = "own"
FILE = "file"
TURNS = {0: "Front", 180: "Back", 90: "Left", 270: "Right"}
MESHES = "Meshes (*.obj *.glb *.gltf *.fbx *.usd *.usda *.usdc *.usdz *.abc)"
DOT = 9.0


class JointGizmo:
    """The joints of a creature at rest, each a dot to drag."""

    creature = True
    clicks = True
    node_type = "creature"
    name = "joints"

    def __init__(self, page: CreatureWindow):
        self.page, self.node, self.hot = page, page.name, None

    @property
    def desc(self) -> dict:
        p = self.page.places
        o = p.get(self.hot) if self.hot in p else np.mean(list(p.values()), 0)
        return {"kind": "creature", "name": self.name, "origin": np.asarray(o, float).tolist(), "parts": list(p)}

    @desc.setter
    def desc(self, _value) -> None:
        pass

    def unit(self, camera, h: int) -> float:
        return HV.SIZE * HV.world_per_px(camera, self.desc["origin"], h)

    def shapes(self, camera, h: int) -> list[HV.Shape]:
        p, page = self.page.places, self.page
        segs = [x for j, up in page.parents.items() if up in p and j in p for x in (p[up], p[j])]
        out = [HV.Shape("", "rig.room", lines=np.array(segs), width=2.0, alpha=0.8)] if segs else []
        for j, o in p.items():
            tok = "handle.hot" if j == self.hot else "rig.pin" if j == page.joint else page.tokens[j]
            out.append(HV.Shape(j, tok, dots=np.array([o]), dot=DOT * (1.4 if j == page.joint else 1.0)))
        return out

    pick = HV.Gizmo.pick


class CreatureWindow(DLG.StageDialog):
    def __init__(self, win):
        super().__init__(win, "armature_data")
        self.win = win
        self.setObjectName("creature_window")
        self.setModal(False)
        self.setWindowTitle("Create Rig")
        self.name: str | None = None
        self.made: Any = None  # its joints, when it was made from a ready skeleton
        self.motions: list[dict] = []
        self.source, self.file, self.skeleton, self.turn, self.tall, self.muscles = FILE, "", "quadruped", 0, 0.0, True
        self.joint, self.mirror, self.moving = "", True, False
        self.places: dict[str, np.ndarray] = {}
        self.parents: dict[str, str] = {}
        self.tokens: dict[str, str] = {}
        self._rest: tuple | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 4, 12, 12)
        self.scroller = QScrollArea()
        self.scroller.setWidgetResizable(True)
        self.scroller.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(self.scroller, 1)
        self.resize(480, 600)

    # -- whose ------------------------------------------------------------------------------------------------------------
    def open(self, name: str | None = None, source: str = "") -> None:
        self.show()
        if source:
            self._take(source)
            name = None
        self.pick(name)
        self.raise_()

    def pick(self, name: str | None) -> None:
        if name != self.name:
            self._stop_moving()
        self.name = name
        self.reload()

    def hideEvent(self, e) -> None:
        self._stop_moving()
        super().hideEvent(e)

    def took(self, command: str, result) -> None:
        """A command came back: the creature it made is the one shown now."""
        if command in ("make_creature", "import_rigged") and isinstance(result, dict):
            self.win.select(result["name"])
            notes = ". ".join(result.get("notes") or [])
            self.win.notice(f"{result['name']} can be posed" + (f". {notes}" if notes else ""), 8000)
            self.name = result["name"]

    def _ask(self) -> None:
        e = self.win.engine
        self.made, self.motions = None, []
        c = next((c for c in e.scene.characters if c.name == self.name), None)
        if c is None:
            self.name = None
            return
        try:
            self.motions = e.own_motions(self.name)["motions"]
            self.made = e.creature_joints(self.name)
        except Exception:  # noqa: BLE001 - a person, or a body with its own bones
            return
        off = np.asarray(c.position, float)
        from .rig_controls import side_token

        self.places = {j["joint"]: np.asarray(j["position"], float) + off for j in self.made["joints"]}
        self.parents = {j["joint"]: j["parent"] for j in self.made["joints"] if j["parent"] in self.places}
        self.tokens = {j: side_token(j) for j in self.places}
        if self.joint not in self.places:
            self.joint = next(iter(self.places))

    def reload(self) -> None:
        self._ask()
        if self.moving and self.made is None:
            self._stop_moving()
        at = self.scroller.verticalScrollBar().value()
        page = QWidget()
        self.v = QVBoxLayout(page)
        self.v.setContentsMargins(0, 0, 8, 0)
        self.v.setSpacing(8)
        if self.motions:
            self._own_motions()
        if self.made:
            self._fit()
        if self.name and not self.made and not self.motions:
            self.v.addWidget(_faint(f"{self.name} has bones already. Pick something else below to make it posable."))
        self._new()
        self.v.addStretch(1)
        box_up(self.v)
        old = self.scroller.takeWidget()  # (setWidget would delete it at once, under the field that called this)
        self.scroller.setWidget(page)
        if old is not None:
            old.hide()
            old.deleteLater()
        self.scroller.verticalScrollBar().setValue(at)
        self.setWindowTitle(f"{self.name}: Rig" if self.made or self.motions else "Create Rig")
        if self.moving:
            self._show_rest()
        self.win._refresh_handles()

    # -- making -----------------------------------------------------------------------------------------------------------
    def _sources(self) -> list[tuple[str, str]]:
        from ..core import scene_objects as SO
        from ..library import props

        data = self.win.engine.scene.graph or {}
        out = [(NODE + str(n), SO.label(data, key)) for key in SO.records(data) if (n := SO.end_of(data, key)) is not None]
        there = props.props()
        got = {k for k in there if "rigged" in there[k].get("tags", ()) and props.here(k)}
        out += [(LIBRARY + k, f"{there[k]['name'].capitalize()} (Library)") for k in sorted(got)]
        return [*out, (FILE, Path(self.file).name if self.file else "A file…")]

    def _take(self, source: str) -> None:
        self.source = source
        if source.startswith(LIBRARY) or source == FILE and Path(self.file).suffix.lower() in (".glb", ".gltf", ".fbx"):
            self.skeleton = OWN
        elif self.skeleton == OWN:
            self.skeleton = "quadruped"

    def _new(self) -> None:
        self.v.addWidget(section_head("Create Rig"))
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        rows = self._sources()
        if self.source not in {k for k, _ in rows}:
            self.source = FILE
        src = _combo("creature_source", "The mesh: a shape in the scene, an animal fetched in the Library, or a file")
        for k, word in rows:
            src.addItem(word, k)
        src.setCurrentIndex(src.findData(self.source))
        src.activated.connect(lambda i: (self._take(src.itemData(i)), self.reload()))
        pick = _button("Choose File…", "A mesh file: OBJ, glTF, FBX, USD or Alembic", self.choose, "creature_file")
        g.addWidget(QLabel("Mesh"), 0, 0)
        g.addWidget(src, 0, 1)
        g.addWidget(pick, 0, 2)
        kind = _combo("creature_kind", "The skeleton that is laid in it")
        if not self.source.startswith(NODE):
            kind.addItem("Imported Bones", OWN)
        for k, (word, _about) in KINDS.items():
            kind.addItem(word, k)
        kind.setCurrentIndex(max(kind.findData(self.skeleton), 0))
        self.skeleton = kind.currentData()
        kind.activated.connect(lambda i: (setattr(self, "skeleton", kind.itemData(i)), self.reload()))
        g.addWidget(QLabel("Skeleton"), 1, 0)
        g.addWidget(kind, 1, 1, 1, 2)
        about = "Keeps the file's bones, skin and motions, exactly as they were made." if self.skeleton == OWN else KINDS[self.skeleton][1] + "."
        g.addWidget(_faint(about), 2, 1, 1, 2)
        turn = _combo("creature_turn", "Which side of the mesh looks at you in the front view; it is turned to face the front")
        for k, word in TURNS.items():
            turn.addItem(word, k)
        turn.setCurrentIndex(turn.findData(self.turn))
        turn.activated.connect(lambda i: setattr(self, "turn", turn.itemData(i)))
        g.addWidget(QLabel("Front View Shows"), 3, 0)
        g.addWidget(turn, 3, 1, 1, 2)
        tall = RealSpinBox()
        tall.setObjectName("creature_height")
        tall.setRange(0.0, 200.0)
        tall.setDecimals(3)
        tall.setSuffix(" m")
        tall.setSpecialValueText("Original")
        tall.setValue(self.tall)
        tall.setAccessibleName("Height")
        tall.valueChanged.connect(lambda v: setattr(self, "tall", 0.0 if v < 0.005 else float(v)))
        g.addWidget(QLabel("Height"), 4, 0)
        g.addWidget(tall, 4, 1, 1, 2)
        g.setColumnStretch(1, 1)
        self.v.addLayout(g)
        if self.skeleton != OWN:
            m = QCheckBox("Generate Muscles")
            m.setObjectName("creature_muscles")
            m.setChecked(self.muscles)
            m.toggled.connect(lambda on: setattr(self, "muscles", bool(on)))
            self.v.addWidget(m)
            self.v.addWidget(_faint("It must stand as the skeleton does: legs on the ground and apart, arms or wings held away from the body."))
        go = _button("Create Rig", "Lay the skeleton in the mesh and work its skin out; up to a minute", self.make, "creature_make")
        go.setEnabled(self.source != FILE or bool(self.file))
        self._row(go)

    def _row(self, *ws) -> None:
        row = QHBoxLayout()
        for x in ws:
            row.addWidget(x)
        row.addStretch(1)
        self.v.addLayout(row)

    def choose(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Create Rig", "", MESHES)
        if path:
            self.file = path
            self._take(FILE)
            self.reload()

    def make(self) -> None:
        src = self.file if self.source == FILE else self.source
        if not src or self.win.busy:
            return
        word = Path(src).stem if self.source == FILE else src.split(":", 1)[1].rsplit("/", 1)[-1]
        name, base, k = word, word, 2
        taken = set(self.win.engine.scene.object_names()) | set((self.win.engine.scene.graph or {}).get("nodes", ()))
        while name in taken:
            name, k = f"{base}{k}", k + 1
        self._stop_moving()
        self.win.notice(f"Making {name} posable: its bones, its skin, then its colors (up to a minute)", 8000)
        how = {"name": name, "source": src, "turn": self.turn, "height_m": self.tall}
        if self.skeleton == OWN:
            self.win._graph_edit("import_rigged", **how)
        else:
            self.win._graph_edit("make_creature", template=self.skeleton, muscles=self.muscles, **how)

    # -- a rigged file's own motions ----------------------------------------------------------------------------------------
    def _own_motions(self) -> None:
        self.v.addWidget(section_head("Actions"))
        times = WholeSpinBox()
        times.setObjectName("creature_repeat")
        times.setRange(1, 200)
        times.setSuffix(" times")
        times.setAccessibleName("Repeat")
        box = _combo("creature_motion", "The motions that came with the file")
        for m in self.motions:
            box.addItem(f"{m['name']}  ({m['seconds']:.1f} s)", m["name"])
        play = _button("Play from Here", "Key this motion from the playhead on", None, "creature_play")
        play.clicked.connect(lambda: self.win._graph_edit("play_own_motion", name=self.name, motion=box.currentData(), start=float(self.win.slider.value()), repeat=times.value()))
        self._row(box, times, play)
        self._row(_button("Pose Mode", "Controls on its bones, to drag and key", self.pose, "creature_pose"))

    def pose(self) -> None:
        self._stop_moving()
        self.win.pose_character(self.name)

    # -- joints that sit wrong ----------------------------------------------------------------------------------------------
    def _fit(self) -> None:
        self.v.addWidget(section_head("Joints"))
        self.v.addWidget(_faint("Look at the bones in the body. Drag a dot that sits wrong, then work the skin out again."))
        move = _button("Edit Joints", "Show the body at rest with a dot on every joint, to drag", self.set_moving, "creature_move", self.moving)
        same = QCheckBox("X-Axis Mirror")
        same.setObjectName("creature_mirror")
        same.setToolTip("The same joint on the other side goes along")
        same.setChecked(self.mirror)
        same.toggled.connect(lambda on: setattr(self, "mirror", bool(on)))
        self._row(move, same)
        box = _combo("creature_joint", "The joint")
        for j in self.made["joints"]:
            box.addItem(j["label"] + ("  (moved)" if j["moved"] else ""), j["joint"])
        box.setCurrentIndex(max(box.findData(self.joint), 0))
        box.activated.connect(lambda i: (setattr(self, "joint", box.itemData(i)), self._numbers(), self.win._refresh_handles()))
        self.joint_box = box
        self.v.addWidget(box)
        row = QHBoxLayout()
        self.xyz = []
        for k, axis in enumerate("XYZ"):
            s = RealSpinBox()
            s.setObjectName(f"creature_{axis.lower()}")
            s.setRange(-1e4, 1e4)
            s.setDecimals(4)
            s.setSingleStep(0.01)
            s.setPrefix(f"{axis} ")
            s.setAccessibleName(f"{axis} of the joint, meters")
            s.setMinimumWidth(90)
            s.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            s.editingFinished.connect(lambda k=k, s=s: self._typed(k, s.value()))
            row.addWidget(s, 1)
            self.xyz.append(s)
        self.v.addLayout(row)
        self._numbers()
        again = _button("Automatic Weights", "Fit the skin, the limits and the muscles to the joints where they are now", lambda: self._go("fit_creature"), "creature_fit")
        again.setEnabled(bool(self.made["moved"]))
        self._row(again, _button("Pose Mode", "Controls on its bones, to drag and key", self.pose, "creature_pose"))
        other = _combo("creature_other", "Another skeleton")
        for k, (word, _about) in KINDS.items():
            other.addItem(word, k)
        other.setCurrentIndex(max(other.findData(self.made["template"]), 0))
        self._row(other, _button("Reset", "Lay this skeleton in the same mesh; joints that were moved go back",
                                 lambda: self._go("fit_creature", template=other.currentData()), "creature_again"))  # fmt: skip

    def _go(self, command: str, **args) -> None:
        if self.name:
            self.win._graph_edit(command, name=self.name, **args)

    def _local(self, joint: str) -> list[float]:
        return next((list(j["position"]) for j in (self.made or {"joints": []})["joints"] if j["joint"] == joint), [0.0, 0.0, 0.0])

    def _numbers(self) -> None:
        for s, v in zip(self.xyz, self._local(self.joint), strict=True):
            with QSignalBlocker(s):
                s.setValue(v)

    def _typed(self, k: int, v: float) -> None:
        p = self._local(self.joint)
        if abs(p[k] - v) > 5e-5:
            p[k] = v
            self._move(self.joint, p)

    def _move(self, joint: str, p: list[float]) -> None:
        """Only noted until the skin is worked out: the body looks the same, so nothing is cooked again."""
        self.win.send("move_creature_joint", name=self.name, joint=joint, position=p, mirror=self.mirror)

    def set_moving(self, on: bool) -> None:
        if on and self.made:
            self.moving = True
            self.win.rig.set_on(False)  # one set of dots at a time
            self._show_rest()
        else:
            self._stop_moving()
        self.win._refresh_handles()

    def _stop_moving(self) -> None:
        if self.moving:
            self.moving = False
            self.win.viewport.live_characters = {}
            self.win._refresh_handles()

    def _show_rest(self) -> None:
        """The body as it was modelled: its joints are where the dots are only there."""
        from ..solvers.character import load_character

        c = next((c for c in self.win.engine.scene.characters if c.name == self.name), None)
        if c is None:
            return
        at = (c.package, tuple(c.position))
        if self._rest is None or self._rest[0] != at:
            b = load_character(c).body
            f = np.asarray(b.face_indices).reshape(-1, 3)
            p = (np.asarray(b.points, float) + np.asarray(c.position, float)).astype(np.float32)
            self._rest = (at, {"points": p, "triangles": f.astype(np.uint32)}, CV.file_look(c.package, f))
        v = self.win.viewport
        v.live_characters = {self.name: {"mesh": self._rest[1], "source": "pose", "hair": None, "outfit": None, "look": self._rest[2]}}
        v.update()

    def gizmos(self) -> list:
        """The dots, while joints are moved."""
        return [JointGizmo(self)] if self.moving and self.made and self.isVisible() else []

    def on_drag(self, part: str, args: dict, final: bool) -> None:
        if part not in self.places or not self.made:
            return
        if part != self.joint:
            self.joint = part
            self.joint_box.setCurrentIndex(self.joint_box.findData(part))
            self._numbers()
        by = np.asarray(args.get("by", (0.0, 0.0, 0.0)), float).reshape(-1)
        if len(by) != 3:
            return
        side, other = part[-2:], part[:-2] + {".L": ".R", ".R": ".L"}.get(part[-2:], "")
        if self.mirror and side not in (".L", ".R"):
            by = by * [0.0, 1.0, 1.0]
        p = np.asarray(self._local(part)) + by
        base = {j["joint"]: np.asarray(j["position"]) for j in self.made["joints"]}
        c = next((c for c in self.win.engine.scene.characters if c.name == self.name), None)
        at = np.asarray(c.position if c is not None else (0, 0, 0), float)
        self.places[part] = p + at
        if self.mirror and other in base:
            self.places[other] = p * [-1.0, 1.0, 1.0] + at
        if final and np.linalg.norm(by) > 1e-9:
            self._move(part, p.tolist())
