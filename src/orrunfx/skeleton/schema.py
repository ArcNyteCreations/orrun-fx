# SPDX-License-Identifier: GPL-3.0-or-later
"""One skeleton schema for characters and mechanical rigs (docs/plans/rig-foundation.md D1-D3, D7).

A :class:`Skeleton` is a list of :class:`Joint` (parents before children) plus what rides on the joints:

* :class:`Attachment` - a bone surface (Z-Anatomy/BodyParts3D bone chains), a muscle (origin, via points,
  insertion), a ligament, an organ, or any surface, stored as points in the bind frame of one or more joints
  (an :class:`Anchor` per joint). Posing moves each anchor's points rigidly with its joint; nothing is
  regenerated or reshaped.
* :class:`Constraint` - loop joints (piston, pin, aim, IK), gears and drivers. Their solvers stay where they are;
  the schema only gives them one identity for joints.
* :class:`CorrectiveSet` - the data home for pose correctives (MHR's and the import-base thread's): driver DOFs,
  a basis, a displacement per vertex or per brick. Zero at rest by construction.

Every reference to a joint is by name, and :meth:`Skeleton.rename_joint` rewrites all of them. ``side`` is an
attribute set by the adapter (``L``, ``R``, ``C``); nothing parses names at use.

Numpy only: this module must not import splatchar (tests/core/test_skeleton_layering.py).
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import rotation as rot

SIDES = ("L", "R", "C")
DOF_KINDS = ("rot", "trans")
ATTACHMENT_KINDS = ("bone", "muscle", "ligament", "organ", "surface", "marker")
CONSTRAINT_KINDS = ("piston", "pin", "aim", "ik", "gear", "driver", "copy", "limit", "other")
CORRECTIVE_BASES = ("linear", "rbf")
EULER_CHANNELS = ("rx", "ry", "rz")
TRANSLATE_CHANNELS = ("tx", "ty", "tz")


class SkeletonError(ValueError):
    """A skeleton that cannot work; the message says which joint or attachment and why."""


@dataclass
class Dof:
    """One degree of freedom of a joint, relative to its rest: a turn (``rot``, degrees) or a slide (``trans``,
    metres) along ``axis`` in the joint's bind frame, kept in [min, max]. ``rest`` is the anatomical angle the
    rest pose has (an A-pose shoulder is 45 abducted)."""

    name: str
    axis: tuple[float, float, float]
    min: float = -180.0
    max: float = 180.0
    rest: float = 0.0
    kind: str = "rot"

    def __post_init__(self):
        a = np.asarray(self.axis, np.float64)
        n = float(np.linalg.norm(a))
        if a.shape != (3,) or n < 1e-9:
            raise SkeletonError(f"dof {self.name!r}: axis must be a non-zero 3-vector")
        # an already-unit axis is kept bit for bit (adapters copy sources unchanged)
        u = (a if abs(n - 1.0) < 1e-12 else a / n).tolist()
        self.axis = (float(u[0]), float(u[1]), float(u[2]))
        if self.min > self.max:
            raise SkeletonError(f"dof {self.name!r}: min > max")
        if self.kind not in DOF_KINDS:
            raise SkeletonError(f"dof {self.name!r}: kind must be one of {DOF_KINDS}")


@dataclass
class Joint:
    name: str
    parent: int  # index of the parent joint, -1 for a root
    bind: np.ndarray  # (4, 4) world bind matrix, column vectors
    dofs: list[Dof] = field(default_factory=list)  # empty: free (character Euler channels) or rigid (rig)
    roll: float = 0.0
    side: str = "C"
    collection: str = ""
    role: str = "other"
    rotation_order: str = "xyz"
    inherit_rotation: bool = True
    inherit_scale: bool = True
    props: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.bind = np.asarray(self.bind, np.float64).reshape(4, 4)
        if self.side not in SIDES:
            raise SkeletonError(f"joint {self.name!r}: side must be one of {SIDES}")
        if self.rotation_order not in rot.ROTATION_ORDERS:
            raise SkeletonError(f"joint {self.name!r}: rotation order must be one of {rot.ROTATION_ORDERS}")


@dataclass
class Anchor:
    """Points riding one joint: (K, 3) metres in that joint's bind frame."""

    joint: str
    points: np.ndarray

    def __post_init__(self):
        self.points = np.asarray(self.points, np.float64).reshape(-1, 3)


@dataclass
class Attachment:
    """A bone, muscle, ligament, organ or surface riding the skeleton. ``radii`` (one per point over all anchors,
    in anchor order) for round-cone chains; ``data`` keeps the source's other fields unchanged (muscle profile,
    tendon fraction, organ density ...)."""

    name: str
    kind: str
    anchors: list[Anchor]
    radii: np.ndarray | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in ATTACHMENT_KINDS:
            raise SkeletonError(f"attachment {self.name!r}: kind must be one of {ATTACHMENT_KINDS}")
        if not self.anchors:
            raise SkeletonError(f"attachment {self.name!r} has no anchor")
        if self.radii is not None:
            self.radii = np.asarray(self.radii, np.float64).reshape(-1)
            if len(self.radii) != sum(len(a.points) for a in self.anchors):
                raise SkeletonError(f"attachment {self.name!r}: one radius per point")

    @property
    def joints(self) -> list[str]:
        return [a.joint for a in self.anchors]


@dataclass
class Constraint:
    name: str
    kind: str
    joints: list[str]
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in CONSTRAINT_KINDS:
            raise SkeletonError(f"constraint {self.name!r}: kind must be one of {CONSTRAINT_KINDS}")


@dataclass
class CorrectiveSet:
    """Pose correctives: displacement of ``count`` vertices (or bricks) as a function of driver DOF values.

    ``drivers``: ``[(joint, channel), ...]`` (channel ``rx``/``ry``/``rz`` or a DOF name). ``basis`` ``linear``:
    ``shapes`` (D, N, 3) is the displacement per unit (degree) of each driver. ``rbf``: ``samples`` (S, D) driver
    values with ``shapes`` (S, N, 3) displacements, Gaussian RBF of ``radius`` degrees; a rest sample (all zero,
    zero displacement) is always part of it. Either way the result is exactly zero at rest."""

    name: str
    drivers: list[tuple[str, str]]
    basis: str
    shapes: np.ndarray
    samples: np.ndarray | None = None
    radius: float = 30.0
    target: str = "vertices"

    def __post_init__(self):
        if self.basis not in CORRECTIVE_BASES:
            raise SkeletonError(f"corrective {self.name!r}: basis must be one of {CORRECTIVE_BASES}")
        self.shapes = np.asarray(self.shapes, np.float64)
        D = len(self.drivers)
        if self.basis == "linear" and (self.shapes.ndim != 3 or self.shapes.shape[0] != D):
            raise SkeletonError(f"corrective {self.name!r}: linear shapes are (drivers, N, 3)")
        if self.basis == "rbf":
            if self.samples is None:
                raise SkeletonError(f"corrective {self.name!r}: rbf needs samples")
            self.samples = np.asarray(self.samples, np.float64).reshape(-1, D)
            if self.shapes.shape[0] != len(self.samples):
                raise SkeletonError(f"corrective {self.name!r}: one shape per sample")

    def evaluate(self, values) -> np.ndarray:
        """(N, 3) displacement at driver values (D,) in degrees; zero at rest."""
        q = np.asarray(values, np.float64).reshape(-1)
        n = self.shapes.shape[1]
        if not np.any(q):
            return np.zeros((n, 3))
        if self.basis == "linear":
            return np.einsum("d,dnk->nk", q, self.shapes)
        S = np.vstack([np.zeros((1, len(q))), self.samples])
        Y = np.concatenate([np.zeros((1, n, 3)), self.shapes]).reshape(len(S), -1)
        r2 = ((S[:, None] - S[None]) ** 2).sum(-1)
        Phi = np.exp(-r2 / (2.0 * self.radius**2))
        w = np.linalg.solve(Phi + 1e-9 * np.eye(len(S)), Y)
        phi = np.exp(-((S - q) ** 2).sum(-1) / (2.0 * self.radius**2))
        return (phi @ w).reshape(n, 3)


class Skeleton:
    """Joints (parents first) with attachments, constraints and correctives. See the module doc."""

    def __init__(self, joints: list[Joint], attachments: list[Attachment] | None = None,
                 constraints: list[Constraint] | None = None, correctives: list[CorrectiveSet] | None = None,
                 name: str = "skeleton", source: str = ""):  # fmt: skip
        self.name = name
        self.source = source
        self.settle: Callable | None = None  # (skeleton, turns) -> turns: joints that follow others by themselves
        self.joints = list(joints)
        self.attachments = list(attachments or [])
        self.constraints = list(constraints or [])
        self.correctives = list(correctives or [])
        self._reindex()
        self.validate()

    # -- identity
    def _reindex(self) -> None:
        self._index = {j.name: i for i, j in enumerate(self.joints)}
        if len(self._index) != len(self.joints):
            seen, dup = set(), None
            for j in self.joints:
                if j.name in seen:
                    dup = j.name
                seen.add(j.name)
            raise SkeletonError(f"two joints are named {dup!r}")
        self._rest_local = None

    def __len__(self) -> int:
        return len(self.joints)

    @property
    def names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def parents(self) -> np.ndarray:
        return np.array([j.parent for j in self.joints], np.int64)

    @property
    def bind(self) -> np.ndarray:
        return np.stack([j.bind for j in self.joints]) if self.joints else np.zeros((0, 4, 4))

    def index(self, name: str) -> int:
        try:
            return self._index[name]
        except KeyError:
            raise SkeletonError(f"no joint {name!r} in skeleton {self.name!r}") from None

    def has(self, name: str) -> bool:
        return name in self._index

    def joint(self, name: str) -> Joint:
        return self.joints[self.index(name)]

    def children(self, name: str) -> list[str]:
        i = self.index(name)
        return [j.name for j in self.joints if j.parent == i]

    def validate(self) -> None:
        for i, j in enumerate(self.joints):
            if not (-1 <= j.parent < i):
                raise SkeletonError(f"joint {j.name!r} comes before its parent (parents first)")
        for a in self.attachments:
            for an in a.anchors:
                if an.joint not in self._index:
                    raise SkeletonError(f"attachment {a.name!r} rides joint {an.joint!r}, which is not in the skeleton")
        for c in self.constraints:
            for jn in c.joints:
                if jn not in self._index:
                    raise SkeletonError(f"constraint {c.name!r} names joint {jn!r}, which is not in the skeleton")
        for cs in self.correctives:
            for jn, _ in cs.drivers:
                if jn not in self._index:
                    raise SkeletonError(f"corrective {cs.name!r} is driven by joint {jn!r}, which is not in the skeleton")

    # -- edits
    def rename_joint(self, old: str, new: str) -> None:
        """Rename a joint and every reference to it (attachments, constraints, correctives, props that name it)."""
        if old == new:
            return
        i = self.index(old)
        if new in self._index or not new or "/" in new:
            raise SkeletonError(f"cannot rename {old!r} to {new!r}: name taken, empty or has '/'")
        self.joints[i].name = new
        for a in self.attachments:
            for an in a.anchors:
                if an.joint == old:
                    an.joint = new
        for c in self.constraints:
            c.joints = [new if j == old else j for j in c.joints]
            c.data = _rename_in(c.data, old, new)
        for cs in self.correctives:
            cs.drivers = [(new if j == old else j, ch) for j, ch in cs.drivers]
        for j in self.joints:
            j.props = _rename_in(j.props, old, new)
        self._reindex()
        self.validate()

    def copy(self) -> Skeleton:
        return copy.deepcopy(self)

    # -- sides
    def partner(self, name: str, axis: int = 0, tol: float = 0.02) -> str | None:
        """The mirror joint of a side joint (``props["mirror"]`` when the adapter set it, else the other-side
        joint whose mirrored bind position is nearest, within ``tol`` metres); None for a centre joint."""
        j = self.joint(name)
        if j.side == "C":
            return None
        m = j.props.get("mirror")
        if m:
            return m
        want = "R" if j.side == "L" else "L"
        p = j.bind[:3, 3].copy()
        p[axis] = -p[axis]
        best, bd = None, tol
        for o in self.joints:
            if o.side != want:
                continue
            d = float(np.linalg.norm(o.bind[:3, 3] - p))
            if d < bd:
                best, bd = o.name, d
        return best

    # -- kinematics
    def rest_local(self) -> np.ndarray:
        """(J, 4, 4) parent-relative rest transforms."""
        if self._rest_local is None:
            B = self.bind
            out = np.empty_like(B)
            for i, j in enumerate(self.joints):
                out[i] = B[i] if j.parent < 0 else np.linalg.inv(B[j.parent]) @ B[i]
            self._rest_local = out
        return self._rest_local.copy()

    def local_from_euler(self, rotations: dict | None = None, translations: dict | None = None) -> np.ndarray:
        """(J, 4, 4) parent-relative transforms: rest, then each named joint slid by its translation, then turned by its
        XYZ Euler degrees, both in its own (bind) frame (BVH order: position, then rotation)."""
        local = self.rest_local()
        for name, t in (translations or {}).items():  # slide first: the slide is not turned by the joint's own turn
            i = self.index(name)
            local[i] = local[i] @ rot.rigid(t=np.asarray(t, np.float64)[:3])
        for name, e in (rotations or {}).items():
            i = self.index(name)
            local[i] = local[i] @ rot.rigid(rot.euler_matrix(np.asarray(e, np.float64)[:3]))
        return local

    def local_from_dofs(self, q: dict[str, dict[str, float]]) -> np.ndarray:
        """(J, 4, 4) from DOF values ``{joint: {dof name: value}}`` (rotations in list order, then slides)."""
        local = self.rest_local()
        for name, vals in q.items():
            i = self.index(name)
            j = self.joints[i]
            rd = [d for d in j.dofs if d.kind == "rot"]
            td = [d for d in j.dofs if d.kind == "trans"]
            R = rot.dof_matrix([d.axis for d in rd], [vals.get(d.name, 0.0) for d in rd]) if rd else np.eye(3)
            t = sum((np.asarray(d.axis) * vals.get(d.name, 0.0) for d in td), np.zeros(3))
            local[i] = local[i] @ rot.rigid(R, t)
        return local

    def world(self, local: np.ndarray) -> np.ndarray:
        """(J, 4, 4) world matrices from parent-relative ones (stable joint order)."""
        local = np.asarray(local, np.float64)
        if self.settle is not None:
            local = local.copy()
            local[:, :3, :3] = self.settle(self, local[:, :3, :3])
        out = np.empty_like(local)
        for i, j in enumerate(self.joints):
            out[i] = local[i] if j.parent < 0 else out[j.parent] @ local[i]
        return out

    def world_from_euler(self, rotations: dict | None = None, translations: dict | None = None,
                         root: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
        """World matrices of an Euler pose; ``root`` (4, 4) moves the whole skeleton."""
        W = self.world(self.local_from_euler(rotations, translations))
        return W if root is None else np.einsum("ab,jbc->jac", np.asarray(root, np.float64), W)

    def skinning(self, world: np.ndarray) -> np.ndarray:
        """(J, 4, 4) skinning matrices world @ inverse(bind)."""
        return np.einsum("jab,jbc->jac", world, np.linalg.inv(self.bind))

    # -- attachments
    def attachment(self, name: str) -> Attachment:
        for a in self.attachments:
            if a.name == name:
                return a
        raise SkeletonError(f"no attachment {name!r}")

    def attachment_points(self, world: np.ndarray | None = None, kinds: tuple[str, ...] | None = None) -> dict:
        """``{name: (K, 3)}`` world points of every attachment (anchor points moved rigidly by their joint's
        world matrix; the bind pose when ``world`` is None)."""
        W = self.bind if world is None else np.asarray(world, np.float64)
        out = {}
        for a in self.attachments:
            if kinds is not None and a.kind not in kinds:
                continue
            pts = []
            for an in a.anchors:
                M = W[self.index(an.joint)]
                pts.append(an.points @ M[:3, :3].T + M[:3, 3])
            out[a.name] = np.concatenate(pts) if pts else np.zeros((0, 3))
        return out

    # -- channels
    def channels(self) -> list[str]:
        """The animation channel targets of this skeleton: ``<joint>.rx|ry|rz`` for joints that turn freely (no
        DOF list) or ``<joint>.<dof>`` for joints with DOFs, and ``root.x|y|z|yaw``."""
        out = ["root.x", "root.y", "root.z", "root.yaw"]
        for j in self.joints:
            if j.dofs:
                out += [f"{j.name}.{d.name}" for d in j.dofs]
            else:
                out += [f"{j.name}.{c}" for c in EULER_CHANNELS]
        return out

    # -- data
    def to_dict(self) -> dict:
        return {
            "name": self.name, "source": self.source,
            "joints": [{"name": j.name, "parent": j.parent, "bind": j.bind.tolist(),
                        "dofs": [vars(d).copy() for d in j.dofs], "roll": j.roll, "side": j.side,
                        "collection": j.collection, "role": j.role, "rotation_order": j.rotation_order,
                        "inherit_rotation": j.inherit_rotation, "inherit_scale": j.inherit_scale,
                        "props": copy.deepcopy(j.props)} for j in self.joints],
            "attachments": [{"name": a.name, "kind": a.kind,
                             "anchors": [{"joint": an.joint, "points": an.points.tolist()} for an in a.anchors],
                             "radii": None if a.radii is None else a.radii.tolist(),
                             "data": _jsonable(a.data)} for a in self.attachments],
            "constraints": [{"name": c.name, "kind": c.kind, "joints": list(c.joints), "data": _jsonable(c.data)}
                            for c in self.constraints],
            "correctives": [{"name": c.name, "drivers": [list(d) for d in c.drivers], "basis": c.basis,
                             "shapes": c.shapes.tolist(),
                             "samples": None if c.samples is None else c.samples.tolist(),
                             "radius": c.radius, "target": c.target} for c in self.correctives],
        }  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> Skeleton:
        joints = [Joint(j["name"], int(j["parent"]), np.array(j["bind"]), [Dof(**dd) for dd in j.get("dofs", [])],
                        float(j.get("roll", 0.0)), j.get("side", "C"), j.get("collection", ""), j.get("role", "other"),
                        j.get("rotation_order", "xyz"), bool(j.get("inherit_rotation", True)),
                        bool(j.get("inherit_scale", True)), dict(j.get("props", {}))) for j in d["joints"]]  # fmt: skip
        atts = [Attachment(a["name"], a["kind"], [Anchor(an["joint"], np.array(an["points"])) for an in a["anchors"]],
                           None if a.get("radii") is None else np.array(a["radii"]), dict(a.get("data", {})))
                for a in d.get("attachments", [])]  # fmt: skip
        cons = [Constraint(c["name"], c["kind"], list(c["joints"]), dict(c.get("data", {})))
                for c in d.get("constraints", [])]  # fmt: skip
        cors = [CorrectiveSet(c["name"], [tuple(x) for x in c["drivers"]], c["basis"], np.array(c["shapes"]),
                              None if c.get("samples") is None else np.array(c["samples"]),
                              float(c.get("radius", 30.0)), c.get("target", "vertices"))
                for c in d.get("correctives", [])]  # fmt: skip
        return cls(joints, atts, cons, cors, d.get("name", "skeleton"), d.get("source", ""))


def _rename_in(obj, old: str, new: str):
    """Values equal to ``old`` (joint names) inside plain data, renamed."""
    if isinstance(obj, str):
        return new if obj == old else obj
    if isinstance(obj, dict):
        return {(new if k == old else k): _rename_in(v, old, new) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_in(v, old, new) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_rename_in(v, old, new) for v in obj)
    return obj


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj
