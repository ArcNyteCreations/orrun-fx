# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig mode's bone tools (hands-on R2a): Edit, Pose and Weights as sub-tools of Rig mode (1, 2, 3).

- **Edit** (1): **E**, then click a limb: a bone from the picked bone's tail (or, with none picked, two clicks:
  head then tail) to the middle of the limb behind the click. **E** and drag along a limb: a chain of bones down
  its middle. A side (+x: ``.L``) on a symmetric model makes the other side too. **Shift+I** puts an IK chain on
  the picked bone, **M** mirrors it, **X** removes it (its children hang on its parent).
- **Pose** (2): drag a bone to turn it (FK), or drag an IK chain's end to move its target; **F** flips the
  chain between IK and FK keeping the pose; I, Alt+R, Alt+G as in R1.
- **Weights** (3): hard bind. Click a part to bind it to the picked bone, Alt+click to unbind it, **A** binds
  every free part to the bone holding most of it. Each part's tag reads its weight on the picked bone (1 or 0)
  in words and as a grey swatch, so the map reads in greyscale.
- **Soft weights** (R2b, in Weights): **Shift+click** a part to make it soft (it bends with weights; again makes
  it hard). On soft parts the picked bone's weights show as a grey ramp, black 0 to white 1, with contours at
  0.25, 0.5 and 0.75, and the numbers under the cursor follow it (the probe). **Drag** paints the picked bone up,
  **Ctrl+drag** down, **Alt+drag** blurs; the ring is the brush (**[** and **]** size it). **K** locks the picked
  bone, **S** smooths the whole map, **M** mirrors the picked bone's side onto the other, **D** switches the deform
  between linear blend and dual quaternion. The model stays posable while you paint: strokes land on the rest
  point under the cursor.

Bones draw as Blender-style diamonds (head to tail) over a dark halo; the picked bone in the element selection
orange, bones in an IK chain with a dashed line to their target cross.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPen, QPolygonF

from ..core.commands import CommandError
from ..rig import solve as K
from ..rig import spec as S

TOOLS = ("build", "pose", "weights")
DAB_STEP = 0.35  # a drag lays a dab each time it travels this share of the brush radius
WEIGHT_DOTS = 1500  # surface samples drawn per soft model
TOOL_WORDS = {"build": "Edit", "pose": "Pose", "weights": "Weights"}
BONE_PICK_PX = 10.0
STROKE_PX = 14.0  # a press that travels further than this lays a chain


def _one_spot(head, m: dict) -> bool:
    """Whether a click's middle is where the bone starts already: a block has one middle, whichever side of it is clicked."""
    return float(np.linalg.norm(np.subtract(m["point"], head))) < 0.5 * float(m["depth"])


def _halfway(m: dict) -> list:
    """Halfway through the shape right behind the click."""
    return [float(v) for v in 0.5 * np.add(m["entry"], m["exit"])]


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
    bone_head: dict | None = None  # a root bone's first click, as rig_medial answers it
    bone_head_pos: QPointF | None = None
    stroke: dict | None = None  # {"press", "rays", "pts"}
    bone_more: bool = False  # a bone is being made: the next click then draws one from its tail
    bone_why: str = ""  # why the last click made no bone
    bone_drag: dict | None = None  # {"bone" | "ik", "press", "now", "value"}
    wpaint: dict | None = None  # a weight drag: {"op", "dabs": [rest points], "last"}
    brush: float | None = None  # weight brush radius (m); None = a tenth of the soft parts' size
    probe: dict | None = None  # under the cursor: {"pos", "rest", "posed", "part", "weights"}

    if TYPE_CHECKING:  # RigMode's own, which these tools use
        win: Any
        info: dict
        rig_node: str | None
        pose_node: str | None
        joint: str | None
        parts: list[str]
        placing: bool
        overlay: Any
        body_of_part: Any
        root: Any
        ready: Any
        row: Any
        joint_at: Any
        _told: set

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
        def _project(self, pts) -> tuple[np.ndarray, np.ndarray]: ...
        def _carry(self) -> np.ndarray: ...
        def _ray(self, pos: QPointF) -> tuple[np.ndarray, np.ndarray]: ...
        def _unit_px(self, at: np.ndarray) -> float: ...
        def _tag(self, p: QPainter, text: str, at: QPointF, live: bool, swatch: str | None = None,
                 strong: bool = False) -> QRectF: ...  # fmt: skip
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
        self.win.notice({"build": "Edit · E then click a limb for a bone, or drag along it for a chain · "
                                  "Shift+I IK · M mirror",
                         "pose": "Pose · drag a bone to turn it, an IK end to move its target · F IK/FK · I key",
                         "weights": "Weights · click a part to bind it to the picked bone · Alt+click unbinds · "
                                    "A binds every free part · Shift+click makes a part soft, then drag paints"}[tool],
                        5000)  # fmt: skip
        self.refresh()

    # -- building ------------------------------------------------------------------------------------------------
    def start_bone(self) -> None:
        if not self.ready(self.start_bone):
            self.win.notice("Getting the model ready for bones: the tool starts by itself in a moment", 5000)
            return
        self.bone_more = False
        if self.tool != "build":
            self.set_tool("build")
        self.bone_placing = True
        self.bone_head = None
        self.bone_why = went = ""
        if self._moved_from_rest():  # bones go into the model as it stands at frame 0; a click on it elsewhere would miss
            self.bone_why = f"The bones go in at frame 0, before {self.win.ops.label(self.root())} moves, so the time went there"
            self.win.slider.setValue(0)
            went = self.bone_why + ". "
            f = self.engine.field(self.rig_node, frame=0.0)
            if f is not None and not self._in_view(f.bounds()) and self.view.camera.frame(*f.bounds()):
                self.view._framed()  # it stood somewhere else then: the view goes there with it
        what = f"from {self.bone}'s tail" if self.bone else "head first, then tail"
        self.win.notice(f"{went}Click the object for a bone ({what}), or drag along it for a chain · Esc cancels", 5000)
        self.refresh()  # the button stays lit, and the box says what to do now

    def add_single_bone(self) -> None:
        """Add > Armature: one bone up the length of the model, holding it. With bones there already it draws the next one."""
        if not self.ready(self.add_single_bone):
            return
        self.bone_more = False
        if self.tool != "build":  # as in Blender: a new armature is there to be shaped
            self.set_tool("build")
        if self.bones():
            self.start_bone()
            return
        f = self.engine.field(self.rig_node)
        if f is None:
            return
        lo, hi = (np.asarray(v, float) for v in f.bounds())
        size = hi - lo
        i = 2 if size[2] > 0.9 * size.max() else int(np.argmax(size))
        head, tail = 0.5 * (lo + hi), 0.5 * (lo + hi)
        head[i], tail[i] = lo[i] + 0.1 * size[i], hi[i] - 0.1 * size[i]
        self.win.send_args("rig_bone", {"node": self.rig_node, "name": self._bone_name(0.5 * (lo + hi)), "head": [float(v) for v in head],
                                        "tail": [float(v) for v in tail], "bind": True})  # fmt: skip

    def _moved_from_rest(self) -> bool:
        """Whether the model stands somewhere else at this frame than at frame 0 (its keys, a constraint, a parent)."""
        if self.frame() == 0.0:
            return False
        now, rest = (self.engine.field(self.rig_node, frame=t) for t in (self.frame(), 0.0))
        if now is None or rest is None or now is rest:
            return False
        a, b = (np.asarray(f.bounds(), float) for f in (now, rest))
        if not np.allclose(a, b, atol=1e-6):
            return True
        p = np.random.default_rng(0).uniform(b[0], b[1], (64, 3))  # turned about a middle that stays
        return not np.allclose(now.distance(p), rest.distance(p), atol=1e-6)

    def _in_view(self, box) -> bool:
        """Whether the middle of a box is in the picture."""
        pts = self._xy(np.mean(np.asarray(box, float), 0)[None])
        return bool(pts) and QRectF(self.view.rect()).contains(pts[0])

    def _bone_no(self, why: str) -> None:
        """Why the click made no bone; it stays in the box until a click does."""
        self.bone_why = why
        self.win.notice(why, 8000)
        self.refresh()

    def rest_ray(self, pos: QPointF, part: str | None = None) -> tuple[list[float], list[float]]:
        """The view ray under ``pos`` in the rest model: bones are built at rest, so a click on a posed part is
        taken back through that part's bone (``part``: the one under the stroke's start)."""
        o, d = (np.asarray(v, float) for v in self._ray(pos))
        part = part or self._pick(pos, "part")
        body = next((b for b, ps in (self.info.get("bodies") or {}).items() if part in ps), None) if part else None
        R, t = self._T(body)
        R = np.asarray(R, float)
        return [float(x) for x in R.T @ (o - np.asarray(t, float))], [float(x) for x in R.T @ d]

    def _medial(self, pos: QPointF) -> dict | None:
        """The middle of the limb under the click (rig_medial's answer); None with the reason said."""
        o, d = self.rest_ray(pos)
        try:
            return self.engine.rig_medial(self.rig_node, o, d)
        except CommandError as e:
            missed = "misses the model" in str(e)
            self._bone_no(f"No bone there: click on {self.win.ops.label(self.win.ops.key_of(self.root()) or self.root())} itself, the bone goes in its middle" if missed
                          else f"No bone there: {e}")
            return None

    def _bone_name(self, at, pos: QPointF | None = None) -> str:
        """A new bone's name: the part under the click (its side token taken off), with the side the bone is on
        (+x ``.L``, -x ``.R``, none on the middle), numbered if taken. In a plain shape, which has no limbs, they are Bone, Bone.001
        and so on, as in Blender."""
        from ..rig import bones as BN

        taken = set(self.bones()) | {j["id"] for j in self.joints()}
        if self._plain():
            return next(n for k in range(len(taken) + 1) if (n := f"Bone.{k:03d}" if k else "Bone") not in taken)

        part = self._pick(pos, "part") if pos is not None else None
        base = "bone"
        if part:
            base = self.named(part)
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
        k, name = 1, side
        while name in taken:
            k += 1
            name = f"{base}{k}" + side[len(base) :]
        return name

    def _plain(self, kind: str = "") -> bool:
        """Whether the model is one shape (of a ``kind``) from the Add menu, whatever was done to it since."""
        nodes, end = self.engine.scene.graph["nodes"], self.root()
        if end not in nodes:
            end = self.win.ops.end(end) if end else None
        chain = self.engine._chain(end) if end in nodes else []
        plain = {kind} if kind else {k for k, *_ in self.win.SHAPES}
        return bool(chain) and nodes[chain[-1]]["type"] in plain and not any(nodes[k]["type"] == "field_boolean" for k in chain)

    def click_bone(self, pos: QPointF) -> None:
        m = self._medial(pos)
        if m is None:
            return
        self.bone_why = ""
        p = m["point"]
        if self.bone:
            head = self.bones()[self.bone]["tail"]
            if self._plain("field_box") or _one_spot(head, m):
                p = _halfway(m)
            self.win.send_args("rig_bone", {"node": self.rig_node, "name": self._bone_name(head, pos), "head": head,
                                            "tail": p, "parent": self.bone, "bind": True, "mirror": self.x_mirror})  # fmt: skip
            self.bone_placing, self.bone_more = False, True
            return
        if self.bone_head is None:
            self.bone_head = m
            self.bone_head_pos = pos
            self.win.notice("Now click where the bone ends", 4000)
            self.refresh()
            return
        first, self.bone_head = self.bone_head, None
        head = first["point"]
        if self._plain("field_box") or _one_spot(head, m):  # a block has no limb whose middle line a bone could follow: it goes where the clicks are
            head, p = _halfway(first), _halfway(m)
        self.bone_placing, self.bone_more = False, True
        self.win.send_args("rig_bone", {"node": self.rig_node, "name": self._bone_name(head, self.bone_head_pos),
                                        "head": head, "tail": p, "bind": True, "mirror": self.x_mirror})  # fmt: skip

    def finish_stroke(self) -> None:
        st, self.stroke = self.stroke, None
        self.bone_placing = False
        if st is None:
            return
        if len(st["rays"]) < 2:
            self._bone_no("No bone there: drag along the limb, or click where the bone starts and then where it ends")
            return
        name = self._bone_name([0.0, 0.0, 0.0], st["press"])  # the part under the stroke's start; the side follows
        from ..rig import bones as BN

        s = BN.side_of(name)
        base = name[: -len(s[0])] if s else name
        args = {"node": self.rig_node, "name": base, "rays": st["rays"], "bind": True, "mirror": self.x_mirror}
        if self.bone:
            args["parent"] = self.bone
        self.win.send_args("rig_chain", args)

    def add_ik(self) -> None:
        if not self.bone:
            self.win.notice("Pick the bone at the end of the chain first (a hand, a foot), then Shift+I", 4000)
            return
        self.win.send_args("rig_ik", {"node": self.rig_node, "bone": self.bone})

    def set_x_mirror(self, on: bool) -> None:
        """X-Axis Mirror: a new bone off the middle comes with its twin on the other side."""
        self.x_mirror = bool(on)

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
        o, d = self._ray(pos)
        o, d = np.asarray(o, float), np.asarray(d, float)
        n = self._carry()[:3, :3].T @ np.asarray(self.view.camera.basis()[0], float)  # the camera's forward: the plane faces it
        den = float(n @ d)
        if abs(den) < 1e-9:
            return through
        t = float(n @ (through - o)) / den
        return o + t * d

    def named(self, body: str) -> str:
        """A part's or body's name as the object list has it."""
        return self.win.ops.label(body).split(" · ")[0] if body in self.engine.scene.graph["nodes"] else body

    def drag_part(self, pos: QPointF, part: str) -> None:
        """Pose: a part dragged turns on the joint it hangs on."""
        body = self.body_of_part(part)
        up = {x["child"]: x for x in self.joints() if x["kind"] in S.TREE}
        j = up.get(body) if body else None
        while j is not None and j["kind"] == "fixed" and j.get("parent") in up:  # fixed to what turns: that one turns
            j = up[j["parent"]]
            body = j["child"]
        if j is None:
            self.win.notice(f"{self.named(part)} has no joint yet: 1 Edit, click it, then Joint (J)", 6000)
            return
        self.joint = j["id"]
        if j["id"] not in (self.info.get("free") or []):
            self.win.notice(f"{self.named(j['id'])} is set by {self.row(j['id']).get('by') or 'another joint'}", 4000)
            return
        if j["kind"] not in ("ball", "hinge"):
            return
        Rp, tp = self._T(j.get("parent"))
        R, _t = self._T(body)
        head = K.apply((Rp, tp), j["anchor"])
        arm = np.asarray(R).T @ (self._plane_point(pos, head) - head)  # as it lies at rest
        if float(np.linalg.norm(arm)) > 1e-6:
            self.bone_drag = {"bone": j["id"], "press": pos, "now": pos, "value": None, "rest": (np.asarray(j["anchor"], float), arm)}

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
        if j is None:
            return
        if "rest" in d:
            at, d0 = d["rest"]
        elif v is not None:
            at, d0 = v["head"], np.subtract(v["tail"], v["head"])
        else:
            return
        Rp, tp = self._T(j.get("parent"))
        head = K.apply((Rp, tp), at)
        want = self._plane_point(pos, head) - head
        if float(np.linalg.norm(want)) < 1e-9:
            return
        local = np.asarray(Rp).T @ want
        if j["kind"] == "ball":
            d["value"] = [round(float(x), 3) for x in K.to_euler(K.min_rot(d0, local))]
        elif j["kind"] == "hinge":
            u = np.asarray(j["axis"], float)
            a0 = d0 - (d0 @ u) * u
            a1 = local - (local @ u) * u
            ang = math.degrees(math.atan2(float(np.cross(a0, a1) @ u), float(a0 @ a1)))
            d["value"] = round(ang, 3)

    def turn_bone(self) -> None:
        """R: the picked bone turns with the mouse or by typed degrees."""
        from .turn_keys import TurnKeys

        b = self.bone
        j = self.joint_spec(b) if b else None
        if b is None or j is None or j["kind"] not in ("ball", "hinge"):
            self.win.notice("Pick a bone that turns first", 4000)
            return
        if b not in (self.info.get("free") or []):
            self.win.notice(f"{b} is set by {self.chain_of(b) or 'another joint'}: F switches its chain to FK", 4000)
            return
        v, ball = self.bones().get(b), j["kind"] == "ball"
        Rp, tp = self._T(j.get("parent"))
        was: Any = self.row(b).get("value") or ([0.0, 0.0, 0.0] if ball else 0.0)
        self.joint = b
        d: dict[str, Any] = {"bone": b, "press": QPointF(), "now": QPointF(), "value": None}
        self.bone_drag = d

        def show(axis: np.ndarray, deg: float) -> None:
            local = np.asarray(Rp).T @ axis
            if ball:
                d["value"] = [round(float(x), 3) for x in K.to_euler(K.rot(local, deg) @ K.euler(was))]
            else:  # it has one way to turn, whichever axis is asked for
                d["value"] = round(float(was) + (deg if float(local @ np.asarray(j["axis"], float)) >= 0 else -deg), 3)
            if self.overlay is not None:
                self.overlay.update()

        def drop() -> None:
            self.bone_drag = None
            self.refresh()

        head = K.apply((Rp, tp), v["head"] if v is not None else j["anchor"])
        self.turning = TurnKeys(self.win, b, head, show, self.end_pose_drag, drop)

    def end_pose_drag(self) -> None:
        d, self.bone_drag = self.bone_drag, None
        if d is None or d.get("value") is None:
            return
        if "ik" in d:
            self.pose_value(d["ik"], [float(x) for x in d["value"]])
        else:
            self.pose_value(d["bone"], d["value"])

    # -- soft weights (R2b) -----------------------------------------------------------------------------------------
    def soft(self) -> list[str]:
        return list((self.info.get("skin") or {}).get("parts") or [])

    def weight_map(self):
        """The rig's soft weights on the rest field (cached on it), or None."""
        if not self.rig_node or not self.soft():
            return None
        from ..rig import weights as W

        try:
            rig = S.parse(self.engine.scene.graph["nodes"][self.rig_node]["params"]["rig"])
            f = self.engine.field(self.rig_node)
            return W.weights(f, rig) if f is not None else None
        except Exception:  # noqa: BLE001 - a rig mid-edit: no map until it cooks
            return None

    def brush_radius(self) -> float:
        if self.brush is None:
            wt = self.weight_map()
            size = float(np.max(wt.shape) * wt.h) if wt is not None else 1.0
            self.brush = 0.05 * size
        return self.brush

    def soft_hit(self, pos: QPointF) -> dict | None:
        """The soft part under the cursor: its posed point and the rest point it came from."""
        if not self.pose_node:
            return None
        f = self.engine.field(self.pose_node, frame=self.frame())
        if f is None:
            return None
        from ..fields.gestures import hit
        from ..rig.deform import rest_point

        o, d = self._ray(pos)
        try:
            p, shape = hit(f, o, d)
        except Exception:  # noqa: BLE001 - nothing under the cursor
            return None
        shape = shape.split("/")[0]
        if shape not in self.soft():
            return None
        q = rest_point(f, shape, p)
        return None if q is None else {"part": shape, "posed": np.asarray(p, float), "rest": q}

    def toggle_soft(self, part: str) -> None:
        soft = part not in self.soft()
        self.win.send_args("rig_soft", {"node": self.rig_node, "parts": [part], "soft": soft})
        self.win.notice(f"{part} is soft: it bends with weights (drag paints the picked bone)" if soft else
                        f"{part} is hard again: click it to bind it to a bone", 4000)  # fmt: skip

    def start_paint(self, e, hitp: dict) -> bool:
        mods = e.modifiers()
        op = ("blur" if mods & Qt.KeyboardModifier.AltModifier else
              "subtract" if mods & Qt.KeyboardModifier.ControlModifier else "add")  # fmt: skip
        if op != "blur" and not self.bone:
            self.win.notice("Pick a bone first (click it), then drag on a soft part to paint its weight", 4000)
            return True
        self.wpaint = {"op": op, "dabs": [hitp["rest"]], "last": hitp["rest"], "part": hitp["part"]}
        return True

    def drag_paint(self, pos: QPointF) -> None:
        h = self.soft_hit(pos)
        self.probe = None if h is None else {**h, "pos": pos}
        if h is None or self.wpaint is None:
            return
        if float(np.linalg.norm(h["rest"] - self.wpaint["last"])) >= DAB_STEP * self.brush_radius():
            self.wpaint["dabs"].append(h["rest"])
            self.wpaint["last"] = h["rest"]

    def end_paint(self) -> None:
        pt, self.wpaint = self.wpaint, None
        if pt is None or not pt["dabs"]:
            return
        rad = self.brush_radius()
        strokes = []
        for q in pt["dabs"]:
            st = {"op": pt["op"], "at": [round(float(x), 6) for x in q], "radius": round(rad, 6), "strength": 0.25}
            if pt["op"] != "blur":
                st["bone"] = self.bone
            strokes.append(st)
        self.win.send_args("rig_weight_paint", {"node": self.rig_node, "strokes": strokes})

    def hover_weights(self, pos: QPointF) -> None:
        if self.tool != "weights" or not self.soft():
            if self.probe is not None:
                self.probe = None
                if self.overlay is not None:
                    self.overlay.update()
            return
        h = self.soft_hit(pos)
        wt = self.weight_map() if h is not None else None
        self.probe = None if h is None or wt is None else {**h, "pos": pos, "weights": wt.probe(h["rest"])}
        if self.overlay is not None:
            self.overlay.update()

    def lock_bone(self) -> None:
        if not self.bone:
            self.win.notice("Pick a bone first, then K locks its weights (strokes and normalising leave them)", 4000)
            return
        locks = list((self.info.get("skin") or {}).get("locks") or [])
        locks = [b for b in locks if b != self.bone] if self.bone in locks else [*locks, self.bone]
        self.win.send_args("rig_weights", {"node": self.rig_node, "locks": locks})

    def smooth_weights(self) -> None:
        if self.soft():
            self.win.send_args("rig_weight_paint", {"node": self.rig_node, "strokes": [{"op": "smooth", "passes": 2}]})

    def mirror_weights(self) -> None:
        from ..rig import bones as BN

        side = BN.side_of(self.bone or "")
        if not self.soft() or side is None:
            self.win.notice("Pick a bone with a side (.L or .R): M copies that side's weights to the other", 4000)
            return
        v = self.bones().get(self.bone) or {}
        src = "+x" if float(np.asarray(v.get("head", [0, 0, 0]))[0]) >= 0 else "-x"
        self.win.send_args("rig_weight_paint", {"node": self.rig_node, "strokes": [{"op": "mirror", "from": src}]})

    def switch_deform(self) -> None:
        if not self.soft():
            return
        mode = "dq" if (self.info.get("skin") or {}).get("deform", "lbs") == "lbs" else "lbs"
        self.win.send_args("rig_weights", {"node": self.rig_node, "deform": mode})
        self.win.notice("Deform: " + ("dual quaternion (keeps twists round)" if mode == "dq" else "linear blend"), 3000)

    def size_brush(self, grow: bool) -> None:
        self.brush = self.brush_radius() * (1.25 if grow else 0.8)
        if self.overlay is not None:
            self.overlay.update()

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
            self.win.notice("Lay bones first (Edit, E), then A binds each part to the bone holding it", 4000)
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
            if part is not None and e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self.toggle_soft(part)
                return True
            if part is not None and part in self.soft():
                h = self.soft_hit(pos)
                return self.start_paint(e, h) if h is not None else True
            if b is not None and part is None:
                self.bone = b
                self.refresh()
                return True
            if part is not None:
                self.bind_part(part, bool(e.modifiers() & Qt.KeyboardModifier.AltModifier))
                return True
            return False
        if self.tool == "pose" and self.joint_at(pos) is None and (part := self._pick(pos, "part")) is not None:
            self.bone, self.parts = None, [part]
            self.drag_part(pos, part)
            self.refresh()
            return True
        if b is not None and self.tool == "build":
            self.bone, self.joint, self.parts = b, None, []
            self.refresh()
            return True
        return None

    def bone_move(self, e, pos: QPointF) -> bool:
        if self.wpaint is not None:
            self.drag_paint(pos)
            if self.overlay is not None:
                self.overlay.update()
            return True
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
        if self.wpaint is not None:
            self.end_paint()
            return True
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
        if self.bone and self.bone in bones and self.bone not in self._told:  # (one label for one bone)
            ends = self.bone_ends(self.bone)
            xy = self._xy(ends[0][None]) if ends else None
            if xy and self.view.below_header().contains(xy[0]):
                word = TOOL_WORDS[self.tool]
                self._tag(p, f"{self.bone} · {word}", xy[0], live=False, strong=True)

    def paint_stroke(self, p: QPainter) -> None:
        st = self.stroke
        if st is None:
            return
        if len(st["rays"]) < 2:  # just pressed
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

    def paint_soft(self, p: QPainter) -> None:
        """Soft parts: the picked bone's weights as grey dots on the posed surface (black 0, white 1), contour dots
        at 0.25 / 0.5 / 0.75 in the far grey, the brush ring and the probe's numbers."""
        wt = self.weight_map()
        if wt is None:
            return
        from PySide6.QtGui import QColor

        from ..rig import weights as W
        from ..rig.deform import posed_points

        f = self.engine.field(self.rig_node)
        pts, Wd = wt.surface(f, WEIGHT_DOTS) if f is not None else (np.zeros((0, 3)), None)
        fp = self.engine.field(self.pose_node, frame=self.frame()) if self.pose_node else None
        if fp is not None and len(pts):
            pts = posed_points(fp, wt, pts)
        if len(pts) and Wd is not None and self.bone in wt.bones:
            w = Wd[:, wt.bones.index(self.bone)]
            xy, z = self._project(pts)
            ok = z > 0.01
            # far dots first, so the near surface reads on top
            order = np.argsort(-z)
            fill, line = W.ramp(w), W.contour_ink(w)
            on = W.contour(w)
            rim = QPen(self._col("rig.gizmo", 0.55), 0.8)  # a light rim: a black (weight 0) dot still reads on dark
            for i in order:
                if not ok[i]:
                    continue
                c = line[i] if on[i] >= 0 else fill[i]
                p.setPen(rim if on[i] < 0 else Qt.PenStyle.NoPen)
                p.setBrush(QColor.fromRgbF(float(c[0]), float(c[1]), float(c[2])))
                r = 4.0 if on[i] >= 0 else 3.4
                p.drawEllipse(QPointF(float(xy[i, 0]), float(xy[i, 1])), r, r)
            p.setBrush(Qt.BrushStyle.NoBrush)
        pr = self.probe
        if pr is not None:
            c = pr["pos"]
            rad = self.brush_radius() / max(self._unit_px(pr["posed"]), 1e-9)
            for pen in (QPen(self._col("rig.halo"), 3.0), QPen(self._col("edit.select"), 1.4)):
                p.setPen(pen)
                p.drawEllipse(c, rad, rad)
            ws = pr.get("weights") or {}
            words = " · ".join(f"{b} {v:.2f}" for b, v in list(ws.items())[:4]) or "no weight"
            self._tag(p, words, c + QPointF(rad + 6, -rad - 6), live=True)

    def paint_weights(self, p: QPainter) -> None:
        """Weights: every part's tag reads its weight on the picked bone, in words and as a grey swatch."""
        self.paint_soft(p)
        soft = set(self.soft())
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
            if part in soft:
                continue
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
