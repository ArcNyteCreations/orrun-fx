# SPDX-License-Identifier: GPL-3.0-or-later
"""Constraints on bones: Blender's list with its settings, on any skeleton (docs/POSING.md, "Bone constraints").

A constraint takes the matrix a bone has after its parent, its own pose and the constraints before it, and changes it. ``Pose`` runs
them over a whole skeleton, parents and targets first; ``FIELDS`` says which settings each kind has. Matrices are 4x4 for column vectors.
A bone runs along its ``along`` axis (Y in Blender; here whichever axis of the joint points at its child), which is what "tail" means.

Written from Blender's manual and checked against Blender's own results (tests/core/test_bone_constraints.py)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SIDES = ("x", "y", "z", "-x", "-y", "-z")
PLAIN = ("x", "y", "z")
ORDERS = ("auto", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")
SPACES = ("world", "custom", "pose", "local_with_parent", "local")
MIXES = ("replace", "before_full", "before", "before_split", "after_full", "after", "after_split")
SIDE_OF = ("inside", "outside", "on_surface")
BIG = 1e6
_T = {"target": ("text", "", 0, 256), "bone": ("text", "", 0, 256)}
_TAIL = {**_T, "head_tail": ("number", 0.0, 0.0, 1.0)}
_AXES = ("axes", "xyz")
_IN = {"target_space": ((*SPACES, "local_owner"), "world", 0, 0)}
_OUT = {"owner_space": (SPACES, "world", 0, 0)}
_BULGE = {"bulge": ("number", 1.0, 0.0, 100.0), "bulge_min": ("maybe", None, 0.0, 1.0), "bulge_max": ("maybe", None, 1.0, 100.0),
          "bulge_smooth": ("number", 0.0, 0.0, 1.0)}  # fmt: skip
# setting: (kind, default, least, most). "axes": letters of xyz; "limits": three numbers, None where there is no limit
COMMON: dict[str, tuple] = {"id": ("text", "", 1, 64), "mute": ("yes", False, 0, 1), "influence": ("number", 1.0, 0.0, 1.0),
                            "space_target": ("text", "", 0, 256), "space_bone": ("text", "", 0, 256)}  # fmt: skip
FIELDS: dict[str, dict[str, tuple]] = {
    "copy_location": {**_TAIL, "axes": _AXES, "invert": ("axes", ""), "offset": ("yes", False, 0, 1), **_IN, **_OUT},
    "copy_rotation": {**_T, "axes": _AXES, "invert": ("axes", ""), "order": (ORDERS, "auto", 0, 0),
                      "mix": (("replace", "add", "before", "after"), "replace", 0, 0), **_IN, **_OUT},
    "copy_scale": {**_T, "axes": _AXES, "power": ("number", 1.0, -BIG, BIG), "uniform": ("yes", False, 0, 1),
                   "offset": ("yes", False, 0, 1), "add": ("yes", False, 0, 1), **_IN, **_OUT},
    "copy_transforms": {**_TAIL, "mix": (MIXES, "replace", 0, 0), "remove_shear": ("yes", False, 0, 1), **_IN, **_OUT},
    "limit_distance": {**_TAIL, "distance": ("number", 0.0, 0.0, BIG), "limit": (SIDE_OF, "inside", 0, 0), **_IN, **_OUT},
    "limit_location": {"min": ("limits", None), "max": ("limits", None), **_OUT},
    "limit_rotation": {"min": ("limits", None), "max": ("limits", None), "order": (ORDERS, "auto", 0, 0), **_OUT},
    "limit_scale": {"min": ("limits", None), "max": ("limits", None), **_OUT},
    "maintain_volume": {"free_axis": (PLAIN, "y", 0, 0), "mode": (("strict", "uniform", "single_axis"), "strict", 0, 0),
                        "volume": ("number", 1.0, 0.001, 100.0), **_OUT},
    "transformation": {**_T, "map_from": (("location", "rotation", "scale"), "location", 0, 0),
                       "map_to": (("location", "rotation", "scale"), "location", 0, 0), "extrapolate": ("yes", False, 0, 1),
                       "from_mode": ((*ORDERS, "quaternion", "swing_twist_x", "swing_twist_y", "swing_twist_z"), "auto", 0, 0),
                       "order": (ORDERS, "auto", 0, 0), "source": ("axes3", "xyz"),
                       "from_min": ("numbers", (0.0, 0.0, 0.0), 0, 0), "from_max": ("numbers", (0.0, 0.0, 0.0), 0, 0),
                       "to_min": ("numbers", (0.0, 0.0, 0.0), 0, 0), "to_max": ("numbers", (0.0, 0.0, 0.0), 0, 0),
                       "mix": (("add", "replace", "before", "after", "multiply"), "add", 0, 0), **_IN, **_OUT},
    "clamp_to": {"target": _T["target"], "main_axis": (("auto", *PLAIN), "auto", 0, 0), "cyclic": ("yes", False, 0, 1)},
    "damped_track": {**_TAIL, "track_axis": (SIDES, "y", 0, 0)},
    "locked_track": {**_TAIL, "track_axis": (SIDES, "y", 0, 0), "lock_axis": (PLAIN, "z", 0, 0)},
    "track_to": {**_TAIL, "track_axis": (SIDES, "-z", 0, 0), "up_axis": (PLAIN, "y", 0, 0), "target_z": ("yes", False, 0, 1), **_IN, **_OUT},
    "stretch_to": {**_TAIL, "rest_length": ("number", 0.0, 0.0, BIG), "volume": (("xz", "x", "z", "none"), "xz", 0, 0),
                   "keep_axis": (("swing", "x", "z"), "swing", 0, 0), **_BULGE},
    "ik": {**_T, "chain": ("count", 0, 0, 255), "tail": ("yes", True, 0, 1), "pole": ("text", "", 0, 256), "pole_bone": ("text", "", 0, 256),
           "pole_angle": ("number", 0.0, -180.0, 180.0), "stretch": ("yes", True, 0, 1), "position": ("yes", True, 0, 1),
           "weight": ("number", 1.0, 0.0, 1.0), "turn": ("yes", False, 0, 1), "turn_weight": ("number", 1.0, 0.0, 1.0),
           "iterations": ("count", 500, 1, 10000), "distance": ("maybe", None, 0.0, BIG), "limit": (SIDE_OF, "inside", 0, 0)},
    "spline_ik": {"target": _T["target"], "chain": ("count", 1, 1, 255), "even": ("yes", False, 0, 1), "chain_offset": ("yes", False, 0, 1),
                  "curve_radius": ("yes", True, 0, 1), "length_mode": (("fit_curve", "original", "none"), "fit_curve", 0, 0),
                  "thickness": (("none", "original", "inverse", "volume"), "none", 0, 0), "original_scale": ("yes", False, 0, 1), **_BULGE},
    "action": {**_T, "channel": (tuple(f"{w}_{a}" for w in ("location", "rotation", "scale") for a in PLAIN), "rotation_x", 0, 0),
               "min": ("number", 0.0, -BIG, BIG), "max": ("number", 90.0, -BIG, BIG), "motion": ("text", "", 0, 256),
               "start": ("number", 0.0, -BIG, BIG), "end": ("number", 24.0, -BIG, BIG), "time": ("maybe", None, 0.0, 1.0),
               "mix": (MIXES, "after", 0, 0), "target_space": ((*SPACES, "local_owner"), "local", 0, 0)},
    "armature": {"targets": ("targets", None), "keep_volume": ("yes", False, 0, 1), "envelopes": ("yes", False, 0, 1)},
    "child_of": {**_T, "location": _AXES, "rotation": _AXES, "scale": _AXES, "inverse": ("matrix", None)},
    "floor": {**_T, "side": (SIDES, "z", 0, 0), "gap": ("number", 0.0, -BIG, BIG), "use_rotation": ("yes", False, 0, 1), **_IN, **_OUT},
    "follow_path": {"target": _T["target"], "offset_factor": ("number", 0.0, -BIG, BIG), "follow_curve": ("yes", False, 0, 1),
                    "forward_axis": (SIDES, "y", 0, 0), "up_axis": (PLAIN, "z", 0, 0), "curve_radius": ("yes", False, 0, 1)},
    "pivot": {**_TAIL, "offset": ("numbers", (0.0, 0.0, 0.0), 0, 0), "relative": ("yes", True, 0, 1),
              "when": (("always", *SIDES), "-x", 0, 0)},
    "shrinkwrap": {"target": _T["target"], "how": (("nearest", "project", "vertex", "smooth"), "nearest", 0, 0),
                   "side": (("on", "inside", "outside", "outside_surface", "above"), "on", 0, 0), "distance": ("number", 0.0, 0.0, BIG),
                   "axis": (SIDES, "z", 0, 0), "axis_space": (SPACES, "local", 0, 0), "limit": ("number", 0.0, 0.0, BIG),
                   "both_ways": ("yes", False, 0, 1), "cull": (("off", "front", "back"), "off", 0, 0), "align": ("yes", False, 0, 1),
                   "track_axis": (SIDES, "x", 0, 0)},
}  # fmt: skip
TYPES = tuple(FIELDS)
CHAINS = ("ik", "spline_ik")
LABELS = {
    "copy_location": "Copy Location", "copy_rotation": "Copy Rotation", "copy_scale": "Copy Scale", "copy_transforms": "Copy Transforms",
    "limit_distance": "Limit Distance", "limit_location": "Limit Location", "limit_rotation": "Limit Rotation", "limit_scale": "Limit Scale",
    "maintain_volume": "Maintain Volume", "transformation": "Transformation", "clamp_to": "Clamp To", "damped_track": "Damped Track",
    "locked_track": "Locked Track", "track_to": "Track To", "stretch_to": "Stretch To", "ik": "Inverse Kinematics", "spline_ik": "Spline IK",
    "action": "Action", "armature": "Armature", "child_of": "Child Of", "floor": "Floor", "follow_path": "Follow Path", "pivot": "Pivot",
    "shrinkwrap": "Shrinkwrap",
}  # fmt: skip


def of(c: dict, name: str) -> Any:
    """A constraint's setting, or its default."""
    v = c.get(name)
    return v if v is not None else {**FIELDS[c["type"]], **COMMON}[name][1]


KEYED = ("influence", "offset_factor", "time")
MOST = 32  # on one bone


class ConstraintError(ValueError):
    """A constraint that cannot work; the message says why."""


def checked(c) -> dict:
    """A checked copy of a constraint, without the settings that say nothing."""
    if not isinstance(c, dict) or c.get("type") not in FIELDS:
        raise ConstraintError(f"a bone constraint has type one of {', '.join(TYPES)}; got {c!r}")
    fields = {**FIELDS[c["type"]], **COMMON}
    out: dict[str, Any] = {"type": c["type"]}
    for k, v in c.items():
        if k == "type":
            continue
        if k not in fields:
            raise ConstraintError(f"{c['type']}: no setting {k!r}; it has {', '.join(fields)}")
        if v is not None:
            v = _setting(f"{c['type']}: {k}", v, *(*fields[k], 0, 0)[:4])
            default = fields[k][1]
            if k == "id" or v != (list(default) if isinstance(default, tuple) else default):
                out[k] = v
    for a, b in (("track_axis", "up_axis"), ("track_axis", "lock_axis"), ("forward_axis", "up_axis")):
        if a in fields and b in fields and of(out, a)[-1] == of(out, b)[-1]:
            said = [w.replace("_", " ").title() for w in (c["type"], a, b)]
            raise ConstraintError(f"{said[0]}: {said[1]} and {said[2]} can't be the same axis")
    return out


def _setting(what: str, v, kind, default, lo, hi):
    if isinstance(kind, tuple):
        if v not in kind:
            raise ConstraintError(f"{what} is one of {', '.join(kind)}; got {v!r}")
        return v
    if kind == "yes":
        if not isinstance(v, bool):
            raise ConstraintError(f"{what} is true or false; got {v!r}")
        return v
    if kind == "text":
        if not isinstance(v, str) or not lo <= len(v) <= hi:
            raise ConstraintError(f"{what} is text of at most {hi} characters; got {v!r}")
        return v
    if kind == "axes":
        if not isinstance(v, str) or set(v) - set("xyz") or len(set(v)) != len(v):
            raise ConstraintError(f"{what} is some of x, y and z, such as 'xz'; got {v!r}")
        return "".join(a for a in "xyz" if a in v)
    if kind == "axes3":
        if not isinstance(v, str) or len(v) != 3 or set(v) - set("xyz"):
            raise ConstraintError(f"{what} is three of x, y and z, such as 'xyz' or 'zzy'; got {v!r}")
        return v
    if kind in ("number", "maybe", "count"):
        x = _number(what, v, lo, hi)
        if kind == "count" and x != int(x):
            raise ConstraintError(f"{what} is a whole number; got {v!r}")
        return int(x) if kind == "count" else x
    if kind in ("numbers", "limits"):
        if not isinstance(v, list | tuple) or len(v) != 3:
            raise ConstraintError(f"{what} is three numbers" + (", None where there is no limit" if kind == "limits" else "") + f"; got {v!r}")
        got = [None if x is None and kind == "limits" else _number(what, x, -BIG, BIG) for x in v]
        return None if all(x is None for x in got) else got
    if kind == "matrix":
        m = np.asarray(v, float) if isinstance(v, list | tuple | np.ndarray) else np.zeros(0)
        if m.shape != (4, 4) or not np.isfinite(m).all():
            raise ConstraintError(f"{what} is a 4x4 matrix of numbers")
        return m.tolist()
    if not isinstance(v, list | tuple) or len(v) > MOST or not all(isinstance(t, dict) and t.get("bone") for t in v):
        raise ConstraintError(f"{what} is a list of {{target, bone, weight, reach}}; got {v!r}")
    out = []
    for t in v:
        if set(t) - {"target", "bone", "weight", "reach"}:
            raise ConstraintError(f"{what}: target, bone, weight and reach, got {sorted(t)}")
        row = {"bone": str(t["bone"]), "weight": _number(f"{what} weight", t.get("weight", 1.0), 0.0, 1.0),
               "reach": _number(f"{what} reach", t.get("reach", 0.25), 0.001, BIG)}  # fmt: skip
        out.append({"target": str(t["target"]), **row} if t.get("target") else row)
    return out or None


def _number(what: str, v, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float | np.number) or not lo <= float(v) <= hi:
        raise ConstraintError(f"{what} is a number from {lo:g} to {hi:g}; got {v!r}")
    return float(v)


# -- matrices --------------------------------------------------------------------------------------------------------------------
EYE = np.eye(4)


def unit(v, other=(0.0, 0.0, 1.0)) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return np.asarray(v, float) / n if n > 1e-12 else np.asarray(other, float)


def axis(a: str) -> np.ndarray:
    v = np.zeros(3)
    v["xyz".index(a[-1])] = -1.0 if a[0] == "-" else 1.0
    return v


def sizes(M: np.ndarray) -> np.ndarray:
    return np.linalg.norm(M[:3, :3], axis=0)


def turn_of(M: np.ndarray) -> np.ndarray:
    """The rotation of a matrix that may be scaled, mirrored or sheared: X as it is, Y and Z squared up to it."""
    A = M[:3, :3] / np.maximum(sizes(M), 1e-12)
    if np.linalg.det(A) < 0:
        A = -A
    if np.abs(A.T @ A - np.eye(3)).max() < 1e-7:
        return A
    if abs(np.linalg.det(A)) < 1e-9:  # squashed flat, or to nothing
        U, _s, Vt = np.linalg.svd(A)
        return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(A).as_matrix()


def inverse(M: np.ndarray) -> np.ndarray:
    """The inverse; of a bone made flat or gone (its size 0), the nearest there is."""
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M)


def axes_of(M: np.ndarray) -> np.ndarray:
    """A matrix's axes as units, as they lean when it is sheared."""
    A = M[:3, :3] / np.maximum(sizes(M), 1e-12)
    return -A if np.linalg.det(A) < 0 else A


def unsheared(M: np.ndarray) -> np.ndarray:
    """The same without shear: Y stays, X and Z lose what leans to it and meet in the middle."""
    y = unit(M[:3, 1], (0, 1, 0))
    x, z = (M[:3, k] - y * float(M[:3, k] @ y) for k in (0, 2))
    a, b = unit(x, (1, 0, 0)), unit(z, (0, 0, 1))
    u, w = unit(a + b), unit(a - b, np.cross(a, y))
    a2, b2 = unit(u + w), unit(u - w)
    out = M.copy()
    keep = math.sqrt(math.sqrt(max(1.0 - float(a @ b) ** 2, 0.0)))  # the volume stays
    out[:3, 0], out[:3, 2] = a2 * float(np.linalg.norm(x)) * keep, b2 * float(np.linalg.norm(z)) * keep
    return out


def build(loc, R, size) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = np.asarray(R) * np.asarray(size, float)
    M[:3, 3] = loc
    return M


def about(a, rad: float) -> np.ndarray:
    a = unit(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(rad) * K + (1 - math.cos(rad)) * (K @ K)


def from_euler(e, order: str = "XYZ") -> np.ndarray:
    R = np.eye(3)
    for x in order:
        i = "XYZ".index(x)
        R = about(np.eye(3)[i], float(e[i])) @ R
    return R


def to_euler(R: np.ndarray, order: str = "XYZ", near=None) -> np.ndarray:
    """The three angles (radians, about X, Y and Z) applied first letter first; of the two ways to say it the smaller, or the one
    nearest ``near``."""
    i, j, k = ("XYZ".index(x) for x in order)
    s = 1.0 if (j - i) % 3 == 1 else -1.0
    c = math.hypot(R[i, i], R[j, i])
    both = []
    if c > 1e-7:
        for f in (1.0, -1.0):
            e = np.zeros(3)
            e[i], e[j], e[k] = (
                math.atan2(f * s * R[k, j], f * R[k, k]),
                math.atan2(-s * R[k, i], f * c),
                math.atan2(f * s * R[j, i], f * R[i, i]),
            )
            both.append(e)
    else:
        e = np.zeros(3)
        e[i], e[j] = math.atan2(-s * R[j, k], R[j, j]), math.atan2(-s * R[k, i], c)
        both.append(e)
    if near is None:
        return min(both, key=lambda e: np.abs(e).sum())
    near = np.asarray(near, float)
    both = [e + 2 * np.pi * np.round((near - e) / (2 * np.pi)) for e in both]
    return min(both, key=lambda e: np.abs(e - near).sum())


def between(a, b) -> np.ndarray:
    """The smallest turn from the direction ``a`` to ``b``."""
    a, b = unit(a), unit(b)
    c, v = float(a @ b), np.cross(a, b)
    if c < -1.0 + 1e-10:
        n = unit(np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))]))
        return 2.0 * np.outer(n, n) - np.eye(3)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def quat(R: np.ndarray) -> np.ndarray:
    """(w, x, y, z), w not below 0."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    return -q if q[0] < 0 else q


def blend(A: np.ndarray, B: np.ndarray, w: float) -> np.ndarray:
    """Part of the way from ``A`` to ``B``: places go straight, turns the short way round, stretch and shear on their own."""
    if w >= 1.0:
        return B
    if w <= 0.0:
        return A
    from scipy.linalg import polar
    from scipy.spatial.transform import Rotation

    (Ra, Pa), (Rb, Pb) = polar(A[:3, :3]), polar(B[:3, :3])
    if np.linalg.det(Ra) < 0:
        Ra, Pa = -Ra, -Pa
    if np.linalg.det(Rb) < 0:
        Rb, Pb = -Rb, -Pb
    R = Ra @ Rotation.from_rotvec(Rotation.from_matrix(Ra.T @ Rb).as_rotvec() * w).as_matrix()
    M = np.eye(4)
    M[:3, :3] = R @ ((1 - w) * Pa + w * Pb)
    M[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
    return M


def mixed(own: np.ndarray, other: np.ndarray, how: str) -> np.ndarray:
    """``other`` put on ``own``: instead of it, before it (as a parent would) or after it (as if turned further)."""
    if how == "replace":
        return other.copy()
    a, b = (other, own) if how.startswith("before") else (own, other)
    if how.endswith("full"):
        return a @ b
    loc = a[:3, 3] + b[:3, 3] if how.endswith("split") else (a @ b)[:3, 3]
    return build(loc, axes_of(a) @ axes_of(b), sizes(a) * sizes(b))


# -- a skeleton with constraints on it ----------------------------------------------------------------------------------------------
@dataclass
class Thing:
    """What a target is: where it stands in the world and, for a bone, its length, ``along`` axis, and how it is held."""

    matrix: np.ndarray
    length: float = 0.0
    along: tuple[float, float, float] = (0.0, 1.0, 0.0)
    rest: Any = None  # a bone: (4, 4) at rest, in its skeleton's space
    held: np.ndarray | None = None  # a bone: where its parent puts it before its own pose, in its skeleton's space
    space: np.ndarray = field(default_factory=lambda: np.eye(4))  # its skeleton in the world


@dataclass
class Bones:
    names: list[str]
    parents: list[int]
    rest: np.ndarray  # (N, 4, 4) in the skeleton's space
    lengths: Any = None  # (N,)
    along: Any = None  # (N, 3)
    hinges: dict[int, list] = field(
        default_factory=dict
    )  # bone -> [(axis in its own frame, least, most degrees from rest)], or it turns any way
    stiffness: dict[int, float] = field(default_factory=dict)
    ik_stretch: dict[int, float] = field(default_factory=dict)
    takes: dict[int, tuple[bool, str]] = field(default_factory=dict)  # bone -> (turns with its parent, which of its sizes it takes): TAKES

    def __post_init__(self):
        self.at = {n: i for i, n in enumerate(self.names)}
        self.kids: list[list[int]] = [[] for _ in self.names]
        for i, p in enumerate(self.parents):
            if p >= 0:
                self.kids[p].append(i)
        if self.lengths is None or self.along is None:
            L, A = np.zeros(len(self.names)), np.tile([0.0, 1.0, 0.0], (len(self.names), 1))
            for i, ks in enumerate(self.kids):
                if ks:
                    d = [self.rest[i, :3, :3].T @ (self.rest[k, :3, 3] - self.rest[i, :3, 3]) for k in ks]
                    far = max(d, key=np.linalg.norm)
                    L[i], A[i] = np.linalg.norm(far), unit(far, (0, 1, 0))
                elif self.parents[i] >= 0:
                    L[i], A[i] = 0.5 * L[self.parents[i]], A[self.parents[i]]
            self.lengths = L if self.lengths is None else self.lengths
            self.along = A if self.along is None else self.along

    def chain(self, i: int, count: int) -> list[int]:
        """``i`` and the bones above it, the first of them first; 0: all the way up."""
        out = [i]
        while self.parents[out[-1]] >= 0 and (count <= 0 or len(out) < count):
            out.append(self.parents[out[-1]])
        return out[::-1]


class Loop(ValueError):
    """Constraints that wait for each other."""


@dataclass
class Host:
    """What a skeleton asks its scene for."""

    thing: Callable[[str, str], Thing | None] = lambda name, bone: None  # another object, or a bone of another skeleton
    curve: Callable[[str], Any] = lambda name: None  # an anim.curve_path.Path in the world
    surface: Callable[[str], Any] = lambda name: None  # (points in the world, triangles)
    motion: Callable[[str, str, float], np.ndarray | None] = lambda motion, bone, frame: (
        None
    )  # a bone's own pose matrix in a saved motion
    number: Callable[[str, dict, str], float] | None = None  # a setting that may be keyed


def order_of(bones: Bones, cons: dict[int, list[dict]], own: str = "") -> list[int]:
    """The bones in the order they are worked out: parents and targets first. ``own``: the skeleton's own name."""
    N = len(bones.names)
    ends = {}  # bone -> the end of the chain that places it
    for i, cs in cons.items():
        for c in cs:
            if c["type"] in CHAINS and not c.get("mute"):
                n = int(of(c, "chain"))
                for k in bones.chain(i, n + 1 if n and c["type"] == "ik" and not of(c, "tail") else n):  # (bone_ik.solve bends the same ones)
                    ends[k] = i
    needs: list[set[int]] = [set() for _ in range(N)]
    for i, p in enumerate(bones.parents):
        if p >= 0:
            needs[i].add(p if ends.get(p) in (None, ends.get(i)) else ends[p])
    for i, cs in cons.items():
        for c in cs:
            if c.get("mute"):
                continue
            for name, b in looks_at(c):
                if name in ("", own) and b in bones.at:
                    k = bones.at[b]
                    k = ends.get(k, k) if ends.get(k) != i else k
                    if k != i:
                        needs[i].add(k)
    out, state = [], [0] * N

    def visit(i: int, trail: tuple = ()):
        if state[i] == 2:
            return
        if state[i] == 1:
            raise Loop(
                "these bones wait for each other: " + ", ".join(bones.names[k] for k in (*trail[trail.index(i) :], i))
            )
        state[i] = 1
        for k in sorted(needs[i]):
            visit(k, (*trail, i))
        state[i] = 2
        out.append(i)

    for i in range(N):
        visit(i)
    return out


def looks_at(c: dict) -> list[tuple[str, str]]:
    """[(object, bone)] a constraint reads."""
    out = [(c.get("target", ""), c["bone"])] if c.get("bone") else [(c["target"], "")] if c.get("target") else []
    if c.get("pole") or c.get("pole_bone"):
        out.append((c.get("pole", ""), c.get("pole_bone", "")))
    if c.get("space_target") or c.get("space_bone"):
        out.append((c.get("space_target", ""), c.get("space_bone", "")))
    return out + [(t.get("target", ""), t.get("bone", "")) for t in c.get("targets") or ()]


TAKES = ("full", "fix_shear", "aligned", "average", "none")  # which of its parent's sizes a bone takes, as Blender names them


def taken(parent: np.ndarray, rest: np.ndarray, reach: np.ndarray, turns: bool, size: str) -> tuple[np.ndarray, np.ndarray]:
    """(what a bone turns and grows on, sizes along its own axes put on at the end) where it does not take all its parent has."""
    volume = abs(float(np.linalg.det(parent)))
    if size in ("full", "fix_shear") and turns:
        base = parent
    else:
        base = axes_of(squared(parent)) if turns else rest
        if size in ("full", "fix_shear"):
            base = base * _whole(sizes(parent), volume)
        elif size == "average":
            base = base * np.cbrt(volume)
    base = base @ reach
    if size == "fix_shear":
        base = squared(base)
    if size != "aligned":
        return base, np.ones(3)
    return base, sizes(squared(parent)) if turns else _whole(sizes(parent), volume)


def _whole(long: np.ndarray, volume: float) -> np.ndarray:
    """Sizes that give the volume a sheared thing has."""
    return long * np.cbrt(volume / max(float(np.prod(long)), 1e-12))


def squared(M: np.ndarray) -> np.ndarray:
    """``M`` without shear: Y keeps its direction, X and Z are turned as little as makes them square to it and each other; the volume stays."""
    long = np.maximum(sizes(M), 1e-12)
    x, y, z = (M / long).T
    x, z = x - y * (x @ y), z - y * (z @ y)
    a, b = np.linalg.norm(x), np.linalg.norm(z)
    x, z = x / a, z / b
    fits = math.sqrt(abs(float(np.linalg.det(M))) / max(float(np.prod(long)) * a * b, 1e-12))
    long = long * [a * fits, 1.0, b * fits]
    a, b = x + z, x - z  # as far from the one as from the other
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    x, z = (a + b) / math.sqrt(2), (a - b) / math.sqrt(2)
    return np.stack([x, y, z], 1) * long


class Pose:
    """One pose of a skeleton: ``local`` (N, 4, 4) is each bone's own pose on its rest; ``matrix`` holds the bones in the skeleton's space."""

    def __init__(self, bones: Bones, local: np.ndarray, cons: dict[int, list[dict]], space=None, host: Host | None = None, own: str = "",
                 order: list[int] | None = None):  # fmt: skip
        self.b, self.local, self.cons, self.host, self.own = bones, local, cons, host or Host(), own
        self.space = np.eye(4) if space is None else np.asarray(space, float)
        self.unspace = inverse(self.space)
        self.matrix = np.zeros_like(bones.rest)
        self.held = np.zeros_like(bones.rest)
        self.reach = [
            bones.rest[i] if p < 0 else inverse(bones.rest[p]) @ bones.rest[i]
            for i, p in enumerate(bones.parents)
        ]
        self.done = [False] * len(bones.names)
        for i in order_of(bones, cons, own) if order is None else order:
            self._place(i)

    def _stand(self, i: int) -> None:
        """Bone ``i`` as it is posed, on its parent as that is now."""
        p, takes = self.b.parents[i], self.b.takes.get(i)
        self.held[i] = self._hold(i)
        self.matrix[i] = self.held[i] @ self.local[i]
        if p >= 0 and takes is not None and takes != (True, "full"):
            self.held[i][:3, :3], after = taken(self.matrix[p][:3, :3], self.b.rest[p][:3, :3], self.reach[i][:3, :3], *takes)
            self.matrix[i][:3, :3] = self.held[i][:3, :3] @ self.local[i][:3, :3] * after

    def _hold(self, i: int) -> np.ndarray:
        p = self.b.parents[i]
        return self.reach[i] if p < 0 else self.matrix[p] @ self.reach[i]

    def _place(self, i: int) -> None:
        self._stand(i)
        self.done[i] = True
        for c in self.cons.get(i, ()):
            if c.get("mute"):
                continue
            w = min(max(self.number(c, "influence"), 0.0), 1.0)
            if w <= 0.0:
                continue
            if c["type"] in CHAINS:
                (self._ik if c["type"] == "ik" else self._spline)(i, c, w)
                continue
            was = self.space @ self.matrix[i]
            now = self._apply(i, c, was.copy())
            if now is not None:
                self.matrix[i] = self.unspace @ blend(was, now, w)

    def number(self, c: dict, name: str) -> float:
        return float(self.host.number(self.own, c, name)) if self.host.number is not None else float(of(c, name))

    # -- targets and spaces -------------------------------------------------------------------------------------------------------
    def thing(self, name: str, bone: str) -> Thing | None:
        if bone and name in ("", self.own):
            i = self.b.at.get(bone)
            if i is None:
                return None
            if not self.done[i]:  # a bone further down the same chain: as it is posed
                self._stand(i)
            return Thing(
                self.space @ self.matrix[i],
                float(self.b.lengths[i]),
                tuple(self.b.along[i]),
                self.b.rest[i],
                self.held[i],
                self.space,
            )
        if name == self.own and name:
            return Thing(self.space)
        return self.host.thing(name, bone) if name else None

    def target(self, i: int, c: dict) -> np.ndarray | None:
        """Where the target is, in the space the constraint reads it in."""
        t = self.thing(c.get("target", ""), c.get("bone", ""))
        if t is None:
            return None
        M = t.matrix.copy()
        if c.get("head_tail") and t.length:
            M[:3, 3] = M[:3, 3] + M[:3, :3] @ (np.asarray(t.along) * t.length * float(c["head_tail"]))
        space = c.get("target_space", "world") if "target_space" in FIELDS[c["type"]] else "world"
        if c["type"] == "action":
            space = of(c, "target_space")
        if t.held is None and space in ("pose", "local_with_parent"):
            space = "world"
        if space == "world":
            return M
        if space == "custom":
            s = self.thing(c.get("space_target", ""), c.get("space_bone", ""))
            return inverse(s.matrix) @ M if s is not None else M
        if t.held is None:
            return M
        P = inverse(t.space) @ M
        if space == "pose":
            return P
        if space == "local_with_parent":
            return inverse(t.rest) @ P
        L = inverse(t.held) @ P
        if space == "local_owner":  # the same turn and move, said in the owner's own axes
            D = np.eye(4)
            D[:3, :3] = self.b.rest[i][:3, :3].T @ t.rest[:3, :3]
            return D @ L @ D.T
        return L

    def _into(self, i: int, c: dict, space: str) -> np.ndarray:
        """The matrix that takes the world to a space of the owner's."""
        if space == "world":
            return EYE
        if space == "custom":
            s = self.thing(c.get("space_target", ""), c.get("space_bone", ""))
            return inverse(s.matrix) if s is not None else EYE
        if space == "pose":
            return self.unspace
        return inverse(self.b.rest[i] if space == "local_with_parent" else self.held[i]) @ self.unspace

    # -- each kind ------------------------------------------------------------------------------------------------------------------
    def _apply(self, i: int, c: dict, M: np.ndarray) -> np.ndarray | None:
        kind = c["type"]
        fn = _KINDS[kind]
        T = None
        if "target" in FIELDS[kind] and kind not in ("clamp_to", "follow_path", "shrinkwrap", "pivot"):
            T = self.target(i, c)
            if T is None and not (kind == "action" and c.get("time") is not None):
                return None
        I = self._into(i, c, of(c, "owner_space")) if "owner_space" in FIELDS[kind] else EYE
        got = fn(self, i, c, I @ M, T)
        if got is None or I is EYE:
            return got
        if abs(np.linalg.det(I)) < 1e-30:  # seen from a bone of no size: there is no way back
            return None
        return np.linalg.solve(I, got)

    # -- chains ---------------------------------------------------------------------------------------------------------------------
    def _write(self, chain: list[int], world: dict[int, np.ndarray], w: float) -> None:
        """Put a chain's bones where a solver wants them, ``w`` of the way."""
        was = {k: self.space @ self.matrix[k] for k in chain}
        if w < 1.0:  # each bone's own turn goes part of the way, so the chain stays joined
            now: dict[int, np.ndarray] = {}
            for k in chain:
                p = self.b.parents[k]
                on_was = inverse(was[p]) @ was[k] if p in was else was[k]
                on_new = inverse(world[p]) @ world[k] if p in world else world[k]
                m = blend(on_was, on_new, w)
                now[k] = now[p] @ m if p in now else m
            world = now
        for k in chain:
            self.matrix[k] = self.unspace @ world[k]
            self.held[k] = self._hold(k) if k == chain[0] or self.b.parents[k] in chain else self.held[k]

    def _ik(self, i: int, c: dict, w: float) -> None:
        from .bone_ik import solve

        world = solve(self, i, c)
        if world is not None:
            self._write(list(world), world, w)

    def _spline(self, i: int, c: dict, w: float) -> None:
        from .bone_ik import along_curve

        world = along_curve(self, i, c)
        if world is not None:
            self._write(list(world), world, w)


def _order(c: dict) -> str:
    o = of(c, "order")
    return "XYZ" if o == "auto" else o


def _picked(c: dict, name: str = "axes") -> np.ndarray:
    return np.array([a in of(c, name) for a in "xyz"])


def _copy_location(s, i, c, M, T):
    use, flip = _picked(c), _picked(c, "invert")
    v = np.where(flip, -T[:3, 3], T[:3, 3]) + (M[:3, 3] if of(c, "offset") else 0.0)
    M[:3, 3] = np.where(use, v, M[:3, 3])
    return M


def _copy_rotation(s, i, c, M, T):
    use, flip, how, o = _picked(c), _picked(c, "invert"), of(c, "mix"), _order(c)
    old = turn_of(M)
    e0 = to_euler(old, o)
    e = to_euler(axes_of(unsheared(T)), o, near=e0)
    e = np.where(flip, -e, e)
    e = np.where(use, e, e0 if how == "replace" else 0.0)
    if how == "add":
        e = e + e0
    R = from_euler(e, o)
    R = R @ old if how == "before" else old @ R if how == "after" else R
    return build(M[:3, 3], R, sizes(M))


def _copy_scale(s, i, c, M, T):
    use, own, z = _picked(c), sizes(M), np.power(np.maximum(sizes(T), 1e-12), float(of(c, "power")))
    if of(c, "uniform"):
        volume = float(np.prod(np.where(use, z, 1.0)))
        if use.all():  # shear counts too
            volume = abs(float(np.linalg.det(T[:3, :3]))) ** float(of(c, "power"))
        z = np.full(3, np.cbrt(volume))
        use = np.ones(3, bool)
    if of(c, "offset"):
        z = z + (own - 1.0) if of(c, "add") else z * own
    M[:3, :3] *= np.where(use, z / np.maximum(own, 1e-12), 1.0)
    return M


def _copy_transforms(s, i, c, M, T):
    if of(c, "remove_shear"):
        T = unsheared(T)
    return mixed(M, T, of(c, "mix"))


def _limit_distance(s, i, c, M, T):
    v = M[:3, 3] - T[:3, 3]
    d, far, how = float(np.linalg.norm(v)), s.number(c, "distance"), of(c, "limit")
    if d < 1e-12 or far <= 0.0 or (how == "inside" and d <= far) or (how == "outside" and d >= far):
        return M
    M[:3, 3] = T[:3, 3] + v * (far / d)
    return M


def _between(c, v):
    for k, f in (("min", max), ("max", min)):
        v = np.array([x if (b := (c.get(k) or (None,) * 3)[a]) is None else f(x, b) for a, x in enumerate(v)])
    return v


def _limit_location(s, i, c, M, T):
    M[:3, 3] = _between(c, M[:3, 3])
    return M


def _limit_rotation(s, i, c, M, T):
    o = _order(c)
    e = np.degrees(to_euler(turn_of(M), o))
    lo, hi = c.get("min") or (None,) * 3, c.get("max") or (None,) * 3
    for a in range(3):
        if lo[a] is None and hi[a] is None:
            continue
        x, y = (0.0 if v is None else float(v) for v in (lo[a], hi[a]))
        if y - x >= 360.0:
            continue
        if y <= x:
            e[a] = x
            continue
        mid = 0.5 * (x + y)
        e[a] = min(max(mid + (e[a] - mid + 180.0) % 360.0 - 180.0, x), y)
    return build(M[:3, 3], from_euler(np.radians(e), o), sizes(M))


def _limit_scale(s, i, c, M, T):
    z = sizes(M)
    M[:3, :3] *= _between(c, z) / np.maximum(z, 1e-12)
    return M


def _maintain_volume(s, i, c, M, T):
    z, k = sizes(M), "xyz".index(of(c, "free_axis"))
    a, b = (x for x in range(3) if x != k)
    vol, mode = float(of(c, "volume")), of(c, "mode")
    now = {"strict": float(np.prod(z)), "uniform": float(z[k] ** 3), "single_axis": float(z[k])}[mode]
    f = math.sqrt(vol / now) if now > 1e-12 else 1.0
    M[:3, a] *= f
    M[:3, b] *= f
    return M


def said(T: np.ndarray, what: str, mode: str = "auto") -> np.ndarray:
    """Three numbers of a matrix: metres, degrees or sizes."""
    if what == "location":
        return T[:3, 3].copy()
    if what == "scale":
        return sizes(T) * (-1.0 if np.linalg.det(T[:3, :3]) < 0 else 1.0)
    R = turn_of(T)
    if mode == "quaternion":
        q = quat(R)
        return np.degrees(2.0 * np.arcsin(np.clip(q[1:], -1, 1)))
    if mode.startswith("swing_twist"):
        k = "xyz".index(mode[-1])
        q = quat(R)
        t = 2.0 * math.atan2(q[1 + k], q[0])
        tw = np.array([math.cos(t / 2), 0.0, 0.0, 0.0])
        tw[1 + k] = math.sin(t / 2)
        sw = quat(R @ about(np.eye(3)[k], -t))
        out = 2.0 * np.arcsin(np.clip(sw[1:], -1, 1))
        out[k] = (t + np.pi) % (2 * np.pi) - np.pi
        return np.degrees(out)
    return np.degrees(to_euler(axes_of(T), "XYZ" if mode == "auto" else mode))


def _transformation(s, i, c, M, T):
    v = said(T, of(c, "map_from"), of(c, "from_mode"))
    lo, hi = (np.asarray(of(c, k), float) for k in ("from_min", "from_max"))
    span = np.where(np.abs(hi - lo) > 1e-12, hi - lo, 1.0)
    f = np.where(np.abs(hi - lo) > 1e-12, (v - lo) / span, 0.0)
    if not of(c, "extrapolate"):
        f = np.clip(f, 0.0, 1.0)
    f = f[["xyz".index(a) for a in of(c, "source")]]
    a, b = (np.asarray(of(c, k), float) for k in ("to_min", "to_max"))
    out, to, how = a + f * (b - a), of(c, "map_to"), of(c, "mix")
    if to == "location":
        M[:3, 3] = out if how == "replace" else M[:3, 3] + out
        return M
    if to == "scale":
        z = sizes(M)
        return build(M[:3, 3], turn_of(M), z * out if how == "multiply" else out)
    o, old = _order(c), turn_of(M)
    if how == "add":
        R = from_euler(np.radians(out) + to_euler(old, o), o)
    else:
        R = from_euler(np.radians(out), o)
        R = R @ old if how == "before" else old @ R if how == "after" else R
    return build(M[:3, 3], R, sizes(M))


def _damped_track(s, i, c, M, T):
    d = T[:3, 3] - M[:3, 3]
    if np.linalg.norm(d) < 1e-12:
        return M
    M[:3, :3] = between(M[:3, :3] @ axis(of(c, "track_axis")), d) @ M[:3, :3]
    return M


def _squared(k: int, a: np.ndarray, up: int, b: np.ndarray) -> np.ndarray:
    """The rotation whose axes ``k`` and ``up`` are the units ``a`` and ``b``."""
    R = np.zeros((3, 3))
    R[:, k], R[:, up] = a, b
    j = 3 - k - up
    R[:, j] = np.cross(a, b) if (up - k) % 3 == 1 else np.cross(b, a)
    return R


def _track_to(s, i, c, M, T):
    d = T[:3, 3] - M[:3, 3]
    k, up = "xyz".index(of(c, "track_axis")[-1]), "xyz".index(of(c, "up_axis"))
    if k == up:
        return M
    n = unit(d, (0, 0, 1))
    u = unit(T[:3, 2]) if of(c, "target_z") else np.array([0.0, 0.0, 1.0])
    p = unit(u - n * float(u @ n), (0.0, 1.0, 0.0))
    return build(M[:3, 3], _squared(k, -n if of(c, "track_axis")[0] == "-" else n, up, p), sizes(M))


def _locked_track(s, i, c, M, T):
    k, lock = "xyz".index(of(c, "track_axis")[-1]), "xyz".index(of(c, "lock_axis"))
    if k == lock:
        return M
    a = unit(M[:3, lock])
    d = T[:3, 3] - M[:3, 3]
    d = d - a * float(d @ a)
    if np.linalg.norm(d) < 1e-12:
        return M
    d = unit(d) * (-1.0 if of(c, "track_axis")[0] == "-" else 1.0)
    now = M[:3, k] - a * float(M[:3, k] @ a)
    turn = math.atan2(float(np.cross(now, d) @ a), float(now @ d))
    M[:3, :3] = about(a, turn) @ M[:3, :3]
    return M


def bulged(c: dict, by: float) -> float:
    """How much thicker something gets when it is ``by`` times as long, by the bulge settings."""
    b = by ** -float(of(c, "bulge"))
    smooth = float(of(c, "bulge_smooth"))
    for most, past in ((c.get("bulge_max"), b > 1.0), (c.get("bulge_min"), b < 1.0)):
        if most is None or not past:
            continue
        up = b > 1.0
        end = max(float(most), 1.0) if up else min(max(float(most), 0.0), 1.0)
        hard, room = (min(b, end), end - 1.0) if up else (max(b, end), 1.0 - end)
        off = (b - 1.0) if up else (1.0 - b)
        soft = room * math.atan(off / room) / (math.pi / 2) if room > 1e-12 else 0.0
        b = (1 - smooth) * hard + smooth * ((1.0 + soft) if up else (1.0 - soft))
    return b


def _stretch_to(s, i, c, M, T):
    d = T[:3, 3] - M[:3, 3]
    far = float(np.linalg.norm(d))
    k = int(np.argmax(np.abs(s.b.along[i])))
    side = 1.0 if s.b.along[i][k] > 0 else -1.0
    x, z = (k - 1) % 3, (k + 1) % 3
    size = sizes(M)
    far /= max(size[k], 1e-12)
    rest = float(of(c, "rest_length")) or float(s.b.lengths[i]) or far
    if far < 1e-12 or rest < 1e-12:
        return M
    by = far / rest
    b = bulged(c, by)
    thick = {"xz": (math.sqrt(b), math.sqrt(b)), "x": (b, 1.0), "z": (1.0, b), "none": (1.0, 1.0)}[of(c, "volume")]
    n, keep = unit(d) * side, of(c, "keep_axis")
    if keep == "swing":
        R = between(M[:3, k], n) @ (M[:3, :3] / np.maximum(size, 1e-12))
    else:
        j = x if keep == "x" else z
        v = M[:3, j] - n * float(M[:3, j] @ n)
        R = _squared(k, n, j, unit(v))
    out = np.ones(3)
    out[[x, k, z]] = thick[0], by, thick[1]
    return build(M[:3, 3], R, size * out)


def _armature(s, i, c, M, T):
    total, ts = 0.0, []
    for t in c.get("targets") or ():
        th = s.thing(t.get("target", ""), t.get("bone", ""))
        if th is None or th.rest is None:
            continue
        # what the bone does to things that hang on it
        D = th.matrix @ inverse(th.rest) @ inverse(th.space)
        w = float(t.get("weight", 1.0))
        if of(c, "envelopes"):
            w *= _near(th, M[:3, 3], float(t.get("reach", 0.25)))
        if w > 0.0:
            ts.append(
                (
                    w,
                    D,
                    th.space[:3, :3]
                    @ turn_of(inverse(th.space) @ th.matrix)
                    @ th.rest[:3, :3].T
                    @ th.space[:3, :3].T,
                )
            )
            total += w
    if total <= 0.0:
        return M
    if of(c, "keep_volume"):
        return _dual(ts, total, (s.space @ s.b.rest[i])[:3, 3]) @ M
    return sum(w * D for w, D, _R in ts) / total @ M


def _near(th: Thing, p: np.ndarray, reach: float) -> float:
    a = th.space @ th.rest
    q = (inverse(a) @ np.append(p, 1.0))[:3]
    on = np.asarray(th.along) * float(np.clip(q @ np.asarray(th.along), 0.0, th.length))
    d = float(np.linalg.norm(q - on)) / max(reach, 1e-9)
    return 0.0 if d >= 1.0 else (1.0 - d * d) ** 2


def _dual(ts: list, total: float, p: np.ndarray) -> np.ndarray:
    """Turns blended as turns, so nothing shrinks in the middle; sizes blended apart, about ``p``."""
    q0, real, dual, S = None, np.zeros(4), np.zeros(4), np.zeros((4, 4))
    for w, D, R in ts:
        q = quat(R)
        if q0 is None:
            q0 = q
        if q @ q0 < 0:
            q = -q
        t = D[:3, :3] @ p + D[:3, 3] - R @ p
        S[:3, :3] += w / total * (R.T @ D[:3, :3])
        real += w / total * q
        dual += w / total * 0.5 * np.array([-t @ q[1:], *(t * q[0] + np.cross(t, q[1:]))])
    n = np.linalg.norm(real)
    q, d = real / n, dual / n
    from scipy.spatial.transform import Rotation

    R = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
    t = 2.0 * (q[0] * d[1:] - d[0] * q[1:] + np.cross(q[1:], d[1:]))
    S[:3, 3], S[3, 3] = p - S[:3, :3] @ p, 1.0
    return build(t, R, (1, 1, 1)) @ S


def _child_of(s, i, c, M, T):
    inv = np.asarray(c["inverse"], float) if c.get("inverse") is not None else EYE
    use = [_picked(c, k) for k in ("location", "rotation", "scale")]
    M = s.unspace @ M  # the bone hangs on the target instead of on its skeleton
    if all(u.all() for u in use):
        return T @ inv @ M
    P, Q = (
        build(
            np.where(use[0], X[:3, 3], 0.0),
            from_euler(np.where(use[1], to_euler(axes_of(X)), 0.0)),
            np.where(use[2], sizes(X), 1.0),
        )
        for X in (T, inv)
    )
    out = P @ Q @ M
    out[:3, 3] = np.where(use[0], out[:3, 3], M[:3, 3])
    return out


def _floor(s, i, c, M, T):
    side = of(c, "side")
    k, up = "xyz".index(side[-1]), side[0] != "-"
    if of(c, "use_rotation"):
        F = T.copy()
        M = np.linalg.solve(F, M)
        level = 0.0
    else:
        level = T[k, 3]
    level += s.number(c, "gap")
    if (M[k, 3] < level) if up else (M[k, 3] > level):
        M[k, 3] = level
    return T @ M if of(c, "use_rotation") else M


def _pivot(s, i, c, M, T):
    T = s.target(i, c) if c.get("target") or c.get("bone") else None
    off = np.asarray(of(c, "offset"), float)
    at = T[:3, 3] + off if T is not None else (M[:3, 3] + off if of(c, "relative") else off)
    R, when = turn_of(M), of(c, "when")
    if when != "always":
        a = to_euler(R)["xyz".index(when[-1])]
        if (a > 0.0) if when[0] == "-" else (a < 0.0):
            return M
    M[:3, 3] = at + R @ (M[:3, 3] - at)
    return M


def _action(s, i, c, M, T):
    if c.get("time") is not None:
        f = s.number(c, "time")
    else:
        what, a = of(c, "channel").rsplit("_", 1)
        v = said(T, what)["xyz".index(a)]
        lo, hi = float(of(c, "min")), float(of(c, "max"))
        f = 0.0 if abs(hi - lo) < 1e-12 else min(max((v - lo) / (hi - lo), 0.0), 1.0)
    frame = float(of(c, "start")) + f * (float(of(c, "end")) - float(of(c, "start")))
    L = s.host.motion(of(c, "motion"), s.b.names[i], frame)
    if L is None:
        return M
    H = s.space @ s.held[i]  # both are read as the bone's own pose
    return H @ mixed(np.linalg.solve(H, M), L, of(c, "mix"))


def _follow_path(s, i, c, M, T):
    p = s.host.curve(of(c, "target"))
    if p is None:
        return None
    u = s.number(c, "offset_factor")
    u = u - math.floor(u) if p.closed and not 0.0 <= u <= 1.0 else min(max(u, 0.0), 1.0)
    at = p.at(u * p.length)
    F = EYE.copy()
    F[:3, 3] = at.place
    if of(c, "follow_curve"):
        k, up, n = "xyz".index(of(c, "forward_axis")[-1]), "xyz".index(of(c, "up_axis")), unit(at.direction)
        z = about(n, math.radians(float(at.lean))) @ unit(np.array([0.0, 0.0, 1.0]) - n * n[2], (0, 1, 0))
        F[:3, :3] = _squared(k, -n if of(c, "forward_axis")[0] == "-" else n, up, unit(z - n * float(z @ n), (0, 1, 0)))
    if of(c, "curve_radius"):
        F[:3, :3] *= max(float(p.value("radius", u * p.length, 1.0)), 1e-6)
    return F @ M


def _clamp_to(s, i, c, M, T):
    p = s.host.curve(of(c, "target"))
    if p is None:
        return None
    lo, hi = p.points.min(0), p.points.max(0)
    k = of(c, "main_axis")
    k = int(np.argmax(hi - lo)) if k == "auto" else "xyz".index(k)
    x, room = M[k, 3], hi[k] - lo[k]
    if room < 1e-12:
        u = 0.0
    elif of(c, "cyclic"):
        u = (x - lo[k]) / room
        u -= math.floor(u)
    else:
        u = min(max((x - lo[k]) / room, 0.0), 1.0)
    M[:3, 3] = p.at(u * p.length).place
    return M


def _shrinkwrap(s, i, c, M, T):
    from .surface import wrap

    got = s.host.surface(of(c, "target"))
    if got is None:
        return None
    ray = None
    if of(c, "how") == "project":
        space = of(c, "axis_space")
        back = M if space == "local" else inverse(s._into(i, c, space))
        ray = unit(back[:3, :3] @ axis(of(c, "axis")))
    hit = wrap(got, M[:3, 3], c, of, ray, s.number(c, "distance"))
    if hit is None:
        return M
    at, n = hit
    if of(c, "align") and of(c, "how") != "vertex":
        M[:3, :3] = between(M[:3, :3] @ axis(of(c, "track_axis")), n) @ M[:3, :3]
    M[:3, 3] = at
    return M


_KINDS: dict[str, Callable] = {k: globals()[f"_{k}"] for k in TYPES if k not in CHAINS}
