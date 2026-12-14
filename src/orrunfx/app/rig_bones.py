# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode's bone tools (hands-on R2a): Build, Pose and Weights as sub-tools of Rig mode (1, 2, 3).

- **Build** (1): **E**, then click a limb: a bone from the picked bone's tail (or, with none picked, two clicks:
  head then tail) to the middle of the limb behind the click. **E** and drag along a limb: a chain of bones down
  its middle. A side (+x: ``.L``) on a symmetric model makes the other side too. **Shift+I** puts an IK chain on
  the picked bone, **M** mirrors it, **X** removes it (its children hang on its parent).
- **Pose** (2): drag a bone to turn it (FK), or drag an IK chain's end to move its target; **F** flips the
  chain between IK and FK keeping the pose; I, Alt+R, Alt+G as in R1.
- **Weights** (3): hard bind. Click a part to bind it to the picked bone, Alt+click to unbind it, **A** binds
  every free part to the bone holding most of it. Each part's tag reads its weight on the picked bone (1 or 0)
  in words and as a grey swatch, so the map reads in greyscale. Soft weights are R2b.

Bones draw as Blender-style diamonds (head to tail) over a dark halo; the picked bone in the element selection
orange, bones in an IK chain with a dashed line to their target cross.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QPen, QPolygonF

from ..rig import solve as K
from ..rig import spec as S

TOOLS = ("build", "pose", "weights")
TOOL_WORDS = {"build": "Build", "pose": "Pose", "weights": "Weights"}
BONE_PICK_PX = 10.0
STROKE_PX = 14.0  # a press that travels further than this lays a chain


def seg_px(p: QPointF, a: QPointF, b: QPointF) -> float:
    ab = QPointF(b.x() - a.x(), b.y() - a.y())
    L2 = ab.x() ** 2 + ab.y() ** 2
    t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((p.x() - a.x()) * ab.x() + (p.y() - a.y()) * ab.y()) / L2))
    return math.hypot(p.x() - (a.x() + t * ab.x()), p.y() - (a.y() + t * ab.y()))


class BoneTools:
    """Mixed into RigMode: the bone sub-tools' state, clicks, keys and drawing."""

    tool = "build"
    bone: str | None = None  # the picked bone
    bone_placing = False  # E: waiting for a click or a stroke on a limb
    bone_head: list | None = None  # a root bone's first click
    bone_head_pos: QPointF | None = None
    stroke: dict | None = None  # {"press", "rays", "pts"}
    bone_drag: dict | None = None  # {"bone" | "ik", "press", "now", "value"}

    if TYPE_CHECKING:  # RigMode's own, which these tools use
        win: Any
        info: dict
        rig_node: str | None
        pose_node: str | None
        joint: str | None
        parts: list[str]
        placing: bool
        overlay: Any

        @property
        def view(self) -> Any: ...
        @property
        def engine(self) -> Any: ...
        def frame(self) -> float: ...
        def refresh(self) -> None: ...
        def send(self, cmd: str, **args) -> None: ...
        def pose_value(self, jid: str, value) -> None: ...
        def joints(self) -> list[dict]: ...
        def joint_spec(self, jid: str) -> dict | None: ...
        def _T(self, body: str | None) -> K.Xf: ...
        def _xy(self, pts) -> list[QPointF] | None: ...
        def _pick(self, pos: QPointF, mode: str) -> str | None: ...
        def _tag(self, p: QPainter, text: str, at: QPointF, live: bool, swatch: str | None = None,
                 strong: bool = False) -> None: ...  # fmt: skip
        @staticmethod
        def _col(key: str, alpha: float | None = None) -> Any: ...

    # -- reading ------------------------------------------------------------------------------------------------
    def bones(self) -> dict:
        return dict(self.info.get("bones") or {})

    def chains(self) -> dict:
        return dict(self.info.get("chains") or {})

    def chain_of(self, bone: str | None) -> str | None:
        """The IK chain the bone is in (the one it ends first)."""
        if not bone:
            return None
        ch = self.chains()
        return next((k for k, c in ch.items() if c["end"] == bone), None) or next(
            (k for k, c in ch.items() if bone in c["bones"]), None
        )

    def bone_ends(self, b: str) -> tuple[np.ndarray, np.ndarray] | None:
        v = self.bones().get(b)
        if v is None:
            return None
        T = self._T(b)
        return K.apply(T, v["head"]), K.apply(T, v["tail"])

    def bone_at(self, pos: QPointF) -> str | None:
        best = None
        for b in self.bones():
            ends = self.bone_ends(b)
            if ends is None:
                continue
            pts = self._xy(np.stack(ends))
            if not pts:
                continue
            d = seg_px(pos, pts[0], pts[1])
            if d <= BONE_PICK_PX and (best is None or d < best[0]):
                best = (d, b)
        return None if best is None else best[1]

    def ik_target(self, chain: str) -> np.ndarray | None:
        v = (self.info.get("values") or {}).get(chain)
        return None if not isinstance(v, list) else np.asarray(v, float)

    # -- switching -----------------------------------------------------------------------------------------------
    def set_tool(self, tool: str) -> None:
        if tool not in TOOLS:
            return
        self.tool = tool
        self.bone_placing = False
        self.bone_head = None
        self.stroke = None
        self.bone_drag = None
        self.placing = False
        self.win.notice({"build": "Build · E then click a limb for a bone, or drag along it for a chain · "
                                  "Shift+I IK · M mirror",
                         "pose": "Pose · drag a bone to turn it, an IK end to move its target · F IK/FK · I key",
                         "weights": "Weights · click a part to bind it to the picked bone · Alt+click unbinds · "
                                    "A binds every free part"}[tool], 5000)  # fmt: skip
        self.refresh()

    # -- building ------------------------------------------------------------------------------------------------
    def start_bone(self) -> None:
        if not self.rig_node:
            return
        if self.tool != "build":
            self.set_tool("build")
        self.bone_placing = True
        self.bone_head = None
        what = f"from {self.bone}'s tail" if self.bone else "head first, then tail"
        self.win.notice(f"Click a limb for a bone ({what}), or drag along it for a chain · Esc cancels", 5000)

    def rest_ray(self, pos: QPointF, part: str | None = None) -> tuple[list[float], list[float]]:
        """The view ray under ``pos`` in the rest model: bones are built at rest, so a click on a posed part is
        taken back through that part's bone (``part``: the one under the stroke's start)."""
        o, d = (np.asarray(v, float) for v in self.view._ray(pos))
        part = part or self._pick(pos, "part")
        body = next((b for b, ps in (self.info.get("bodies") or {}).items() if part in ps), None) if part else None
        R, t = self._T(body)
        R = np.asarray(R, float)
        return [float(x) for x in R.T @ (o - np.asarray(t, float))], [float(x) for x in R.T @ d]

    def _medial(self, pos: QPointF) -> list | None:
        o, d = self.rest_ray(pos)
        try:
            return self.engine.rig_medial(self.rig_node, o, d)["point"]
        except Exception:  # noqa: BLE001 - a click past the model: nothing there
            return None

    def _bone_name(self, at, pos: QPointF | None = None) -> str:
        """A new bone's name: the part under the click (its side token taken off), with the side the bone is on
        (+x ``.L``, -x ``.R``, none on the middle), numbered if taken."""
        from ..rig import bones as BN

        part = self._pick(pos, "part") if pos is not None else None
        base = "bone"
        if part:
            base = part
            for a, b in BN.SIDES:
                for x in (a, b):
                    if base.endswith(x) and len(base) > len(x):
                        base = base[: -len(x)]
        base = base.rstrip("._") or "bone"
        f = self.engine.field(self.rig_node) if self.rig_node else None
        eps = 0.01
        if f is not None:
            lo, hi = f.bounds()
            eps = 0.015 * float(np.max(np.subtract(hi, lo)))
        side = BN.side_name(base, float(at[0]), eps)
        taken = set(self.bones()) | {j["id"] for j in self.joints()}
        k, name = 1, side
        while name in taken:
            k += 1
            name = f"{base}{k}" + side[len(base) :]
        return name

    def click_bone(self, pos: QPointF) -> None:
        p = self._medial(pos)
        if p is None:
            self.win.notice("Click on the model's surface: the bone goes in the middle of the limb behind it", 4000)
            return
        if self.bone:
            head = self.bones()[self.bone]["tail"]
            self.win.send_args("rig_bone", {"node": self.rig_node, "name": self._bone_name(head, pos), "head": head,
                                            "tail": p, "parent": self.bone})  # fmt: skip
            self.bone_placing = False
            return
        if self.bone_head is None:
            self.bone_head = p
            self.bone_head_pos = pos
            self.win.notice("Now click where the bone ends", 4000)
            return
        head, self.bone_head = self.bone_head, None
        self.bone_placing = False
        self.win.send_args("rig_bone", {"node": self.rig_node, "name": self._bone_name(head, self.bone_head_pos),
                                        "head": head, "tail": p})  # fmt: skip

    def finish_stroke(self) -> None:
        st, self.stroke = self.stroke, None
        self.bone_placing = False
        if st is None or len(st["rays"]) < 2:
            return
        name = self._bone_name([0.0, 0.0, 0.0], st["press"])  # the part under the stroke's start; the side follows
        from ..rig import bones as BN

        s = BN.side_of(name)
        base = name[: -len(s[0])] if s else name
        args = {"node": self.rig_node, "name": base, "rays": st["rays"]}
        if self.bone:
            args["parent"] = self.bone
        self.win.send_args("rig_chain", args)

    def add_ik(self) -> None:
        if not self.bone:
            self.win.notice("Pick the bone at the end of the chain first (a hand, a foot), then Shift+I", 4000)
            return
        self.win.send_args("rig_ik", {"node": self.rig_node, "bone": self.bone})

    def mirror(self) -> None:
        from ..rig import bones as BN

        if not self.bone or BN.mirror_name(self.bone) is None:
            self.win.notice("Pick a bone with a side (.L or .R) to mirror it to the other side", 4000)
            return
        self.win.send_args("rig_bone_mirror", {"node": self.rig_node, "bones": [self.bone]})

    def remove_bone(self) -> None:
        if self.bone and self.rig_node:
            self.win.send_args("rig_bone_remove", {"node": self.rig_node, "name": self.bone})
            self.bone = None

    # -- posing --------------------------------------------------------------------------------------------------
    def ik_fk(self) -> None:
        c = self.chain_of(self.bone)
        if c is None:
            self.win.notice("Pick a bone in an IK chain, then F flips it between IK and FK", 4000)
            return
        mode = "ik" if self.chains()[c]["mode"] == "fk" else "fk"
        self.send("rig_ik_fk", chain=c, mode=mode, frame=self.frame())

    def _plane_point(self, pos: QPointF, through: np.ndarray) -> np.ndarray:
        """Where the mouse ray meets the plane through ``through`` facing the camera."""
        o, d = self.view._ray(pos)
        o, d = np.asarray(o, float), np.asarray(d, float)
        n = np.asarray(self.view.camera.basis()[0], float)  # the camera's forward: the plane faces it
        den = float(n @ d)
        if abs(den) < 1e-9:
            return through
        t = float(n @ (through - o)) / den
        return o + t * d

    def start_pose_drag(self, pos: QPointF, bone: str) -> bool:
        free = set(self.info.get("free") or [])
        c = self.chain_of(bone)
        if c is not None and self.chains()[c]["mode"] == "ik" and c in free:
            tgt = self.ik_target(c)
            if tgt is None:
                return False
            self.bone_drag = {"ik": c, "press": pos, "now": pos, "start": tgt, "value": tgt}
            return True
        if bone not in free:
            self.win.notice(f"{bone} is set by {self.chain_of(bone) or 'another joint'}: F switches its chain to FK",
                            4000)  # fmt: skip
            return False
        self.bone_drag = {"bone": bone, "press": pos, "now": pos, "value": None}
        return True

    def drag_pose(self, pos: QPointF) -> None:
        d = self.bone_drag
        if d is None:
            return
        d["now"] = pos
        if "ik" in d:
            d["value"] = self._plane_point(pos, d["start"])
            return
        b = d["bone"]
        j = self.joint_spec(b)
        v = self.bones().get(b)
        if j is None or v is None:
            return
        Rp, tp = self._T(j.get("parent"))
        head = K.apply((Rp, tp), v["head"])
        want = self._plane_point(pos, head) - head
        if float(np.linalg.norm(want)) < 1e-9:
            return
        local = np.asarray(Rp).T @ want
        d0 = np.subtract(v["tail"], v["head"])
        if j["kind"] == "ball":
            d["value"] = [round(float(x), 3) for x in K.to_euler(K.min_rot(d0, local))]
        elif j["kind"] == "hinge":
            u = np.asarray(j["axis"], float)
            a0 = d0 - (d0 @ u) * u
            a1 = local - (local @ u) * u
            ang = math.degrees(math.atan2(float(np.cross(a0, a1) @ u), float(a0 @ a1)))
            d["value"] = round(ang, 3)

    def end_pose_drag(self) -> None:
        d, self.bone_drag = self.bone_drag, None
        if d is None or d.get("value") is None:
            return
        if "ik" in d:
            self.pose_value(d["ik"], [float(x) for x in d["value"]])
        else:
            self.pose_value(d["bone"], d["value"])

    # -- weights (hard bind) ---------------------------------------------------------------------------------------
    def bind_part(self, part: str, unbind: bool) -> None:
        if unbind:
            self.win.send_args("rig_bind", {"node": self.rig_node, "bone": S.WORLD, "parts": [part]})
            return
        if not self.bone:
            self.win.notice("Pick a bone first (click it), then click the parts that ride it", 4000)
            return
        self.win.send_args("rig_bind", {"node": self.rig_node, "bone": self.bone, "parts": [part]})

    def auto_bind(self) -> None:
        if not self.bones():
            self.win.notice("Lay bones first (Build, E), then A binds each part to the bone holding it", 4000)
            return
        self.win.send_args("rig_bind_auto", {"node": self.rig_node})

    # -- events -------------------------------------------------------------------------------------------------------
    def bone_press(self, e, pos: QPointF) -> bool | None:
        """A left press in a bone tool; None lets R1's handling run."""
        if self.tool == "build" and self.bone_placing:
            part = self._pick(pos, "part")
            self.stroke = {"press": pos, "part": part, "rays": [list(self.rest_ray(pos, part))], "far": False}
            return True
        b = self.bone_at(pos)
        if self.tool == "pose" and b is not None:
            self.bone, self.joint, self.parts = b, b, []  # the box shows the bone's joint: value, limits, Key
            self.start_pose_drag(pos, b)
            self.refresh()
            return True
        if self.tool == "weights":
            part = self._pick(pos, "part")
            if b is not None and part is None:
                self.bone = b
                self.refresh()
                return True
            if part is not None:
                self.bind_part(part, bool(e.modifiers() & Qt.KeyboardModifier.AltModifier))
                return True
            return False
        if b is not None and self.tool == "build":
            self.bone, self.joint, self.parts = b, None, []
            self.refresh()
            return True
        return None

    def bone_move(self, e, pos: QPointF) -> bool:
        if self.stroke is not None:
            st = self.stroke
            if math.hypot(pos.x() - st["press"].x(), pos.y() - st["press"].y()) > STROKE_PX:
                st["far"] = True
            st["rays"].append(list(self.rest_ray(pos, st["part"])))
            if self.overlay is not None:
                self.overlay.update()
            return True
        if self.bone_drag is not None:
            self.drag_pose(pos)
            if self.overlay is not None:
                self.overlay.update()
            return True
        return False

    def bone_release(self, e, pos: QPointF) -> bool:
        if self.stroke is not None:
            if self.stroke["far"]:
                self.finish_stroke()
            else:
                self.stroke = None
                self.click_bone(pos)
            return True
        if self.bone_drag is not None:
            self.end_pose_drag()
            return True
        return False

    # -- drawing --------------------------------------------------------------------------------------------------------
    def paint_bones(self, p: QPainter) -> None:
        bones = self.bones()
        if not bones:
            return
        chains = self.chains()
        in_chain = {b: c for c, v in chains.items() for b in v["bones"]}
        for b in bones:
            ends = self.bone_ends(b)
            if ends is None:
                continue
            if (
                self.bone_drag is not None
                and self.bone_drag.get("bone") == b
                and self.bone_drag.get("value") is not None
            ):
                ends = self._preview(b) or ends
            self._diamond(p, ends, picked=b == self.bone, ik=b in in_chain)
        for c, v in chains.items():
            tgt = self.ik_target(c) if v["mode"] == "ik" else None
            if self.bone_drag is not None and self.bone_drag.get("ik") == c:
                tgt = np.asarray(self.bone_drag["value"], float)
            ends = self.bone_ends(v["end"])
            if ends is None:
                continue
            tip = self._xy(ends[1][None])
            if tgt is not None:
                tp = self._xy(tgt[None])
                if tp and tip:
                    p.setPen(QPen(self._col("rig.gizmo"), 1.2, Qt.PenStyle.DashLine))
                    p.drawLine(tip[0], tp[0])
                    for pen in (QPen(self._col("rig.halo"), 4.0), QPen(self._col("rig.gizmo"), 1.6)):
                        p.setPen(pen)
                        p.drawLine(tp[0] + QPointF(-7, 0), tp[0] + QPointF(7, 0))
                        p.drawLine(tp[0] + QPointF(0, -7), tp[0] + QPointF(0, 7))
            if tip and (v["mode"] == "fk" or self.chain_of(self.bone) == c):
                self._tag(p, f"{c} · {v['mode'].upper()}", tip[0], live=False)
        if self.bone and self.bone in bones:
            ends = self.bone_ends(self.bone)
            xy = self._xy(ends[0][None]) if ends else None
            if xy:
                word = TOOL_WORDS[self.tool]
                self._tag(p, f"{self.bone} · {word}", xy[0], live=False, strong=True)

    def paint_stroke(self, p: QPainter) -> None:
        st = self.stroke
        if st is None or len(st["rays"]) < 2:
            return
        p.setPen(QPen(self._col("edit.select"), 2.0, Qt.PenStyle.DashLine))
        last = st["press"]
        p.drawEllipse(last, 3, 3)

    def _preview(self, b: str) -> tuple[np.ndarray, np.ndarray] | None:
        j = self.joint_spec(b)
        v = self.bones().get(b)
        val = self.bone_drag["value"] if self.bone_drag else None
        if j is None or v is None or val is None:
            return None
        Tp = self._T(j.get("parent"))
        Rl, tl = self._local(j, val)
        T = K.compose(Tp, (Rl, tl))
        return K.apply(T, v["head"]), K.apply(T, v["tail"])

    @staticmethod
    def _local(j: dict, v) -> K.Xf:
        a = np.asarray(j["anchor"], float)
        if j["kind"] == "ball":
            R = K.euler(v)
        elif j["kind"] == "hinge":
            R = K.rot(j["axis"], float(v))
        else:
            return K.IDENT
        return R, a - R @ a

    def _diamond(self, p: QPainter, ends, picked: bool, ik: bool) -> None:
        pts = self._xy(np.stack(ends))
        if not pts:
            return
        a, b = pts
        dx, dy = b.x() - a.x(), b.y() - a.y()
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return
        nx, ny = -dy / L, dx / L
        w = max(3.0, min(9.0, 0.12 * L))
        m = QPointF(a.x() + 0.18 * dx, a.y() + 0.18 * dy)
        poly = QPolygonF([a, QPointF(m.x() + w * nx, m.y() + w * ny), b, QPointF(m.x() - w * nx, m.y() - w * ny)])
        ink = self._col("edit.select") if picked else self._col("rig.gizmo")
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(self._col("rig.halo"), 4.0 if picked else 3.0))
        p.drawPolygon(poly)
        if picked:
            p.setBrush(self._col("edit.select.fill"))
        p.setPen(
            QPen(ink, 1.8 if picked else 1.2, Qt.PenStyle.DashLine if ik and not picked else Qt.PenStyle.SolidLine)
        )
        p.drawPolygon(poly)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(self._col("rig.halo"), 2.0))
        p.setBrush(ink)
        p.drawEllipse(a, 3.0, 3.0)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def paint_weights(self, p: QPainter) -> None:
        """Weights: every part's tag reads its weight on the picked bone, in words and as a grey swatch."""
        f = self.engine.field(self.rig_node) if self.rig_node else None
        if f is None:
            return
        from ..fields import features as F

        r = f.recipe()
        owner = {x: b for b, parts in (self.info.get("bodies") or {}).items() for x in parts}
        try:
            from ..rig.bones import bindable_parts

            parts = bindable_parts(f)
        except Exception:  # noqa: BLE001 - a model mid-edit
            return
        for part in parts:
            try:
                c = F.part(r, part).point
            except Exception:  # noqa: BLE001 - a part renamed upstream
                continue
            ob = owner.get(part)
            xy = self._xy(K.apply(self._T(ob), c)[None])
            if not xy:
                continue
            w = 1.0 if self.bone and ob == self.bone else 0.0
            if w or not self.bone:  # the picked bone's parts get a tag; with none picked, every part says its bone
                self._tag(p, f"{w:.1f} · {ob or 'world'}", xy[0], live=False, swatch="rig.gizmo" if w else "rig.halo",
                          strong=w > 0)  # fmt: skip
            else:  # weight 0: a dark dot with a light rim (reads in greyscale, no colour needed)
                p.setPen(QPen(self._col("rig.gizmo"), 1.2))
                p.setBrush(self._col("rig.halo"))
                p.drawEllipse(xy[0], 4.0, 4.0)
                p.setBrush(Qt.BrushStyle.NoBrush)
