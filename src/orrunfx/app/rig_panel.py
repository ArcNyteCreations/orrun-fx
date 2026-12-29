# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode's box: the picked joint (or body), its live value, limits and physical strength, the Kinematic /
Physical switch and every joint with its state as a glyph and a word (never colour alone).

It sits on the sidebar's Tool page, like Edit mode's box. Live values (the joint's value, room left, force) are signal cyan;
nothing else in the box is.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..core.params import ParamSpec
from ..rig import spec as S
from .rig_mode import STATE_GLYPH
from .stage.components import PanelFrame, StageButton, ui_font
from .stage.editbox import BOX_W, ScrubField
from .theme import TOKENS
from .tool_rows import Rows, box, rows_in, side_by_side

MAX_ROWS = 10
ANGLE = ParamSpec("Angle", "°", -100000, 100000, -180, 180, 1.0, 1)
LENGTH = ParamSpec("Length", "mm", -100000, 100000, -500, 500, 1.0, 1)
LIMIT_FORCE = ParamSpec("Motor Limit", "kN", 0, 1e7, 0, 500, 1.0, 1)
BREAK_FORCE = ParamSpec("Break Force", "kN", 0, 1e7, 0, 500, 1.0, 1)
STIFFNESS = ParamSpec("Stiffness", "kN/m", 0, 1e7, 0, 500, 1.0, 2)
DAMPING = ParamSpec("Damping", "N s/m", 0, 1e8, 0, 5000, 10.0, 1)
PRELOAD = ParamSpec("Preload", "N", -1e8, 1e8, -5000, 5000, 10.0, 1)
# a spring's settings: (key, spec, label, from the joint's SI value to the field's units)
SPRING = (("stiffness", STIFFNESS, "Stiffness", 1e-3), ("damping", DAMPING, "Damping", 1.0),
          ("preload", PRELOAD, "Preload", 1.0), ("rest", LENGTH, "Rest Length", 1e3))  # fmt: skip


def _rgb(key: str) -> str:
    return str(TOKENS[key])


class RigPanel(PanelFrame):
    """The Rig mode box. ``sync()`` re-reads the mode and places the box."""

    def __init__(self, viewport: QWidget, mode, stage=None):
        super().__init__(viewport)
        self.setObjectName("stageRigModeBox")
        self.setFixedWidth(BOX_W + 40)
        self.viewport = viewport
        self.mode = mode
        self.stage = stage
        lay = QVBoxLayout(self)
        rim = int(TOKENS["space.2"])
        lay.setContentsMargins(rim + 4, rim, rim + 4, rim)
        lay.setSpacing(int(TOKENS["space.1"]))
        from .rig_bones import TOOL_WORDS, TOOLS

        tips = {"build": "Lay bones and joints: E then click or drag along a limb (1)",
                "pose": "Drag bones to turn them, IK ends to move their targets; F flips IK and FK (2)",
                "weights": "Bind parts to the picked bone (A binds them all), or Shift+click to make them soft and "
                           "paint their weights (3)"}  # fmt: skip
        self.tool_buttons: dict[str, StageButton] = {}
        for t in TOOLS:
            b = StageButton(TOOL_WORDS[t], tips[t], checkable=True)
            b.setObjectName(f"rigTool_{t}")
            b.clicked.connect(lambda _=False, t=t: self.mode.set_tool(t))
            self.tool_buttons[t] = b
        lay.addWidget(side_by_side(*self.tool_buttons.values()))  # Pose and Weights are parts of Rig mode (1, 2, 3)
        self.picked = box("", "rigPicked", self)
        self.title = self.picked.toggle
        lay.addWidget(self.picked)
        self.readouts = QLabel("")
        self.readouts.setObjectName("rigModeReadouts")
        self.readouts.setFont(ui_font("size.sm", mono=True))
        self.readouts.setTextFormat(Qt.TextFormat.RichText)
        self.readouts.setWordWrap(True)
        self.picked.body_layout.addWidget(self.readouts)
        self.sheet = QWidget(self)  # the picked joint's settings
        self.grid = Rows()
        self.sheet.setLayout(self.grid)
        self.picked.body_layout.addWidget(self.sheet)
        self.pose_how = QLabel("")
        self.pose_how.setFont(ui_font("size.xs"))
        self.picked.body_layout.addWidget(self.pose_how)
        self.scrubs: dict[str, ScrubField] = {}
        self.key_btn = StageButton("Insert Keyframe", "Key this joint at the current frame (I)")
        self.key_btn.setObjectName("rigModeKey")
        self.key_btn.clicked.connect(lambda: self.mode.key())
        self.key_all_btn = StageButton("Key All Bones", "Key every bone at this frame (I with none selected)")
        self.key_all_btn.setObjectName("rigModeKeyAll")
        self.key_all_btn.clicked.connect(lambda: self.mode.key(every=True))
        self.picked.body_layout.addWidget(side_by_side(self.key_btn, self.key_all_btn))
        self.kinematic_btn = StageButton(
            "Kinematic", "The rig goes exactly where it is keyed (P flips)", checkable=True
        )
        self.physical_btn = StageButton("Physical", "The same joints as a sim: motors pull to the keys and can stall, "
                                                    "joints can break, rocks fall (P flips)", checkable=True)  # fmt: skip
        self.kinematic_btn.clicked.connect(lambda: self._mode("kinematic"))
        self.physical_btn.clicked.connect(lambda: self._mode("physical"))
        joints = box("Joints", "rigJoints", self)
        lay.addWidget(joints)
        self.list_label = QLabel("")
        self.list_label.setFont(ui_font("size.xs"))
        self.list_label.setWordWrap(True)
        joints.body_layout.addWidget(self.list_label)
        self.rows = QWidget(self)
        self.rows_lay = QVBoxLayout(self.rows)
        self.rows_lay.setContentsMargins(0, 0, 0, 0)
        self.rows_lay.setSpacing(2)
        joints.body_layout.addWidget(self.rows)
        self.join_btn = StageButton("Join Parts", "Make one model of this shape and others, so joints can go between them. It takes "
                                    "this shape's material; one undo takes them apart again")  # fmt: skip
        self.join_btn.setObjectName("rigJoinParts")
        self.join_btn.clicked.connect(self.mode.join_parts)
        self.parts_btn = StageButton("Rig Parts", "Fit ready joints to this model, a wheel set or parts you saved, at its own size; "
                                     "or save this model's joints as a part")  # fmt: skip
        self.parts_btn.setObjectName("rigParts")
        self.parts_btn.clicked.connect(self.mode.rig_parts)
        self.bind_btn = StageButton("Bind", "The picked parts move together as one body (B)")
        self.bind_btn.clicked.connect(self.mode.bind)
        self.parent_btn = StageButton("Parent To…", "The picked parts go where another part or bone goes; a joint they have stays (Ctrl+P)")
        self.parent_btn.setObjectName("rigParent")
        self.parent_btn.clicked.connect(self.mode.parent)
        self.joint_btn = StageButton("Joint", "Then click a pin, a seam or a face: the joint snaps to it (J)", checkable=True)
        self.joint_btn.clicked.connect(self.mode.start_place)
        self.rocks_btn = StageButton("Rocks", "Drop a dozen rocks on the picked body in Physical mode")
        self.rocks_btn.clicked.connect(self._rocks)
        self.bone_btn = StageButton("Bone", "Then click a limb (a bone to its middle) or drag along it (a chain) (E)", checkable=True)
        self.bone_btn.clicked.connect(self.mode.start_bone)
        self.ik_btn = StageButton(
            "IK", "An IK chain ending at the picked bone, up to where its line branches (Shift+I)"
        )
        self.ik_btn.clicked.connect(self.mode.add_ik)
        self.mirror_btn = StageButton("Mirror", "The picked bone (and its chain) on the other side (M)")
        self.mirror_btn.clicked.connect(self.mode.mirror)
        self.xmirror_btn = StageButton("X-Axis Mirror", "New bones get a twin on the other side of the model", checkable=True)
        self.xmirror_btn.setObjectName("rigXMirror")
        self.xmirror_btn.clicked.connect(self.mode.set_x_mirror)
        self.ikfk_btn = StageButton("IK/FK", "Flip the picked bone's chain between IK and FK, keeping the pose (F)")
        self.ikfk_btn.clicked.connect(self.mode.ik_fk)
        self.autobind_btn = StageButton("Automatic Weights", "Bind every free part to the bone holding most of it (A)")
        self.autobind_btn.clicked.connect(self.mode.auto_bind)
        self.build_box = box("Bones and Joints", "rigBuild", self)
        lay.insertWidget(2, self.build_box)
        self.build_box.body_layout.addWidget(side_by_side(self.bone_btn, self.joint_btn, self.xmirror_btn))
        self.build_box.body_layout.addWidget(side_by_side(self.ik_btn, self.mirror_btn, self.bind_btn, self.parent_btn))
        self.build_box.body_layout.addWidget(side_by_side(self.join_btn, self.parts_btn))
        self.picked.body_layout.addWidget(self.ikfk_btn)
        self.lock_btn = StageButton("Lock", "Lock the picked bone's weights: strokes and normalising leave them (K)",
                                    checkable=True)  # fmt: skip
        self.lock_btn.clicked.connect(self.mode.lock_bone)
        self.smooth_btn = StageButton("Smooth", "Even out the whole weight map, never across a gap (S)")
        self.smooth_btn.clicked.connect(self.mode.smooth_weights)
        self.wmirror_btn = StageButton("Mirror Weights", "Copy the picked bone's side of the map to the other (M)")
        self.wmirror_btn.clicked.connect(self.mode.mirror_weights)
        self.dq_btn = StageButton("Dual Quaternion", "Deform soft parts by dual quaternion (keeps twists round) "
                                  "instead of linear blend (D)", checkable=True)  # fmt: skip
        self.dq_btn.clicked.connect(self.mode.switch_deform)
        self.soft_buttons = (self.lock_btn, self.smooth_btn, self.wmirror_btn, self.dq_btn)
        self.weight_box = box("Weights", "rigWeights", self)
        lay.insertWidget(2, self.weight_box)
        self.weight_box.body_layout.addWidget(self.autobind_btn)
        self.weight_box.body_layout.addWidget(side_by_side(*self.soft_buttons[:2]))
        self.weight_box.body_layout.addWidget(side_by_side(*self.soft_buttons[2:]))
        physics = box("Physics", "rigPhysics", self)
        lay.addWidget(physics)
        rows_in(physics).add("Type", side_by_side(self.kinematic_btn, self.physical_btn), "Whether the rig follows its keys exactly or is simulated")
        physics.body_layout.addWidget(self.rocks_btn)
        lay.addStretch(1)
        self._key = None
        self.hide()

    # -- showing ---------------------------------------------------------------------------------------------
    def sync(self) -> None:
        m = self.mode
        if not m.active:
            self.hide()
            return
        info = m.info
        self.title.setText(m.summary())
        phys = info.get("mode") == "physical"
        self.kinematic_btn.setChecked(not phys)
        self.physical_btn.setChecked(phys)
        self.build_box.setVisible(m.tool == "build")
        self.key_all_btn.setVisible(bool(m.bones()))
        self.weight_box.setVisible(m.tool == "weights")
        self._fill_joint()
        self._fill_rows()
        self.bind_btn.setVisible(bool(m.parts) and m.tool == "build")
        self.parent_btn.setVisible(bool(m.parts) and m.tool == "build")
        self.joint_btn.setVisible(m.tool == "build")
        self.rocks_btn.setVisible(phys)
        for t, b in self.tool_buttons.items():
            b.setChecked(t == m.tool)
        self.bone_btn.setVisible(m.tool == "build")
        self.bone_btn.setChecked(m.bone_placing)
        self.xmirror_btn.setVisible(m.tool == "build")
        self.xmirror_btn.setChecked(m.x_mirror)
        self.joint_btn.setChecked(m.placing)
        self.ik_btn.setVisible(m.tool == "build" and bool(m.bone))
        self.mirror_btn.setVisible(m.tool == "build" and bool(m.bone))
        self.ikfk_btn.setVisible(m.tool == "pose" and m.chain_of(m.bone) is not None)
        self.autobind_btn.setVisible(m.tool == "weights")
        sk = info.get("skin") or {}
        on = m.tool == "weights" and bool(sk.get("parts"))
        for b in self.soft_buttons:
            b.setVisible(on)
        self.lock_btn.setEnabled(bool(m.bone))
        self.lock_btn.setChecked(bool(m.bone) and m.bone in (sk.get("locks") or []))
        self.dq_btn.setChecked(sk.get("deform") == "dq")
        self.adjustSize()
        self.show()

    def _fill_joint(self) -> None:
        m = self.mode
        j = m.joint_spec(m.joint) if m.joint else None
        row = m.row(m.joint) if m.joint else {}
        cyan, dim = _rgb("signal"), _rgb("text.dim")
        bits = []
        v = row.get("value")
        if j is not None and v is not None and not isinstance(v, list):
            ang = j["kind"] in S.ANGULAR
            bits.append(
                f"value <span style='color:{cyan}'>{v:+.2f}°</span>"
                if ang
                else f"value <span style='color:{cyan}'>{v * 1000:+.1f} mm</span>"
            )
            if "margin" in row:
                bits.append(f"room <span style='color:{cyan}'>{row['margin'] * 200:.0f}%</span>")
        if "tension" in row:
            bits.append(f"tension <span style='color:{cyan}'>{row['tension']:+.0f} N</span>")
        if "force" in row:
            bits.append(f"force <span style='color:{cyan}'>{row['force'] / 1000:.1f} kN</span>")
        if j is not None and row.get("state", "ok") != "ok":
            bits.append(f"<span style='color:{_rgb('state.warning')}'>{STATE_GLYPH.get(row['state'], '•')} "
                        f"{row['state']}</span>")  # fmt: skip
        if j is not None and row.get("by"):
            bits.append(f"<span style='color:{dim}'>set by {row['by']}</span>")
        self.readouts.setText(" · ".join(bits))
        self.readouts.setVisible(bool(bits))
        key = (m.joint, j["kind"] if j else None, m.tool == "pose", m.info.get("mode"))
        if key != self._key:
            for s in self.scrubs.values():
                s.flush()
            self.scrubs = {}
            old, self.sheet = self.sheet, QWidget(self)
            self.grid = Rows()
            self.sheet.setLayout(self.grid)
            self.picked.body_layout.replaceWidget(old, self.sheet)
            old.hide()
            old.deleteLater()
            self.pose_how.setText("")
            self._key = key
            self.key_btn.hide()
            if j is not None:
                self._build(j, row)
        if j is not None:
            self.key_btn.setVisible(m.joint in m.info.get("free", []) and S.has_channel(j))
            self._refill(j, row)
        self.sheet.setVisible(bool(self.scrubs))
        self.pose_how.setVisible(bool(self.pose_how.text()))

    def _build(self, j: dict, row: dict) -> None:
        m = self.mode
        ang = j["kind"] in S.ANGULAR
        k, unit = (1.0, ANGLE) if ang else (1000.0, LENGTH)
        free = m.joint in m.info.get("free", [])
        if free and not isinstance(row.get("value"), list) and S.has_channel(j):
            self._scrub("value", unit, "Rotation" if ang else "Location", lambda v: m.pose_value(m.joint, v / k))
        elif free and S.has_channel(j) and m.tool != "pose":  # a ball joint: posed by dragging, keyed here
            self.pose_how.setText("Turn it with the Pose tool  (2)")
        if "limits" in row:
            self._scrub("lo", unit, "Limit Min", lambda v: self._limit(0, v / k))
            self._scrub("hi", unit, "Limit Max", lambda v: self._limit(1, v / k))
        if j["kind"] == "spring":
            for name, spec, label, scale in SPRING:
                self._scrub(name, spec, label, lambda v, n=name, sc=scale: self._set({n: v / sc}))
        if j["kind"] in S.TREE and j.get("child") in m.bones() and m.info.get("mode") != "physical":
            return  # a bone of a rig that only follows its keys: no motor pulls it and nothing breaks
        self._scrub("motor", LIMIT_FORCE, "Motor Max Force", lambda v: self._set({"motor": {"limit": v * 1000.0}}), "The most its motor pulls with; 0: no motor")
        self._scrub("break", BREAK_FORCE, "Break Force", lambda v: self._set({"break": {**(j.get("break") or {}), "force": v * 1000.0}}),
                    "It breaks above this; 0: never")

    def _scrub(self, key: str, spec: ParamSpec, label: str, commit, tip: str = "") -> None:
        f = ScrubField(spec, 0.0, label, self.sheet)
        f.committed.connect(commit)
        self.grid.add(label, f, tip)
        self.scrubs[key] = f

    def _refill(self, j: dict, row: dict) -> None:
        k = 1.0 if j["kind"] in S.ANGULAR else 1000.0
        v = row.get("value")
        if "value" in self.scrubs and v is not None and not isinstance(v, list):
            self.scrubs["value"].set_value(float(v) * k)
        lim = row.get("limits")
        if lim and "lo" in self.scrubs:
            self.scrubs["lo"].set_value(float(lim[0]) * k)
            self.scrubs["hi"].set_value(float(lim[1]) * k)
        for name, _, _, scale in SPRING:
            if name in self.scrubs:
                self.scrubs[name].set_value(float(j.get(name, 0.0)) * scale)
        if "motor" in self.scrubs:
            self.scrubs["motor"].set_value(float((j.get("motor") or {}).get("limit", 0.0)) / 1000.0)
            self.scrubs["break"].set_value(float((j.get("break") or {}).get("force", 0.0)) / 1000.0)

    def _fill_rows(self) -> None:
        while self.rows_lay.count():
            it = self.rows_lay.takeAt(0)
            w = it.widget() if it is not None else None
            if w is not None:
                w.hide()
                w.deleteLater()
        m = self.mode
        rows = {r["id"]: r for r in m.info.get("rows") or []}
        joints = m.joints()
        self.list_label.setText(m.info.get("story", "") if joints and not (m.placing or m.bone_placing) else m.why_no_joints())
        self.join_btn.setVisible(m.tool == "build" and bool(m.can_join()))
        self.list_label.setWordWrap(True)
        # bones draw themselves in the view (R2a): the list keeps the other joints, and any bone joint in trouble
        bones = m.bones()
        joints = [j for j in joints if not (j["kind"] in S.TREE and j.get("child") in bones)
                  or rows.get(j["id"], {}).get("state", "ok") not in ("ok", "near limit")]  # fmt: skip
        # the list: every joint while none is picked; once one is, only the joints that need a look
        if m.joint:
            joints = [j for j in joints if rows.get(j["id"], {}).get("state", "ok") not in ("ok", "near limit")]
        self.rows.setVisible(bool(joints))
        for j in joints[-MAX_ROWS:]:
            st = rows.get(j["id"], {}).get("state", "ok")
            b = StageButton(f"{STATE_GLYPH.get(st, '•')} {self.mode.named(j['id'])} · {S.WORDS[j['kind']]} · {st}",
                            f"Pick {self.mode.named(j['id'])}", checkable=True)  # fmt: skip
            b.setObjectName("rigJointRow")
            b.setChecked(j["id"] == m.joint)
            b.clicked.connect(lambda _=False, jid=j["id"]: self._pick(jid))
            self.rows_lay.addWidget(b)

    # -- placing --------------------------------------------------------------------------------------------
    # -- acting ---------------------------------------------------------------------------------------------
    def _pick(self, jid: str) -> None:
        self.mode.joint = jid
        self.mode.parts = []
        self.mode.refresh()

    def _limit(self, end: int, v: float) -> None:
        """Set one end of the picked joint's limits, keeping the other end as it is now (not as it was built)."""
        m = self.mode
        lim = list(m.row(m.joint).get("limits") or [0.0, 0.0]) if m.joint else [0.0, 0.0]
        lim[end] = v
        self._set({"limits": lim})

    def _set(self, changes: dict) -> None:
        m = self.mode
        if m.joint and m.rig_node:
            m.win.send_args("rig_joint_set", {"node": m.rig_node, "id": m.joint, "changes": changes})

    def _mode(self, mode: str) -> None:
        self.mode.send("rig_mode", mode=mode)

    def _rocks(self) -> None:
        m = self.mode
        over = m.body_of_part(m.parts[0]) if m.parts else ""
        if not over and m.joint:
            j = m.joint_spec(m.joint) or {}
            over = j.get("child", "")
        m.send("rig_rocks", count=12, over=over or "", at=float(m.frame()))
