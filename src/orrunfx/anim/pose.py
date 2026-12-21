# SPDX-License-Identifier: GPL-3.0-or-later
"""An owner's pose at any time from the store: the one call characters, cloth, motion blur, live flesh and the app
use (plan D5).

Channel targets of a skeleton owner (``<owner>/<target>``):

* ``<joint>.rx|ry|rz`` - joint-local XYZ Euler degrees on top of the rest pose (characters);
* ``<joint>.tx|ty|tz`` - a slide in the joint's bind frame, metres;
* ``<joint>.<dof>`` - a DOF value by name (mechanical rigs; degrees or metres);
* ``root.x|y|z|yaw`` - where the whole skeleton is (metres, yaw degrees about Z);
* ``muscle:<name>`` - a muscle's activation 0..1; any other target without a known component is a scalar.

``post`` (D5b) is the owner's projection step (a character's limits/channels blend): it gets the raw pose and the
time and returns the pose it should be. With a ``post`` step, velocity is a central difference of the projected
pose in time; without one it is exact, from the curves' own rates.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import store as S

ROOT = "root"
EULER = {"rx": 0, "ry": 1, "rz": 2}
SLIDE = {"tx": 0, "ty": 1, "tz": 2}
ROOT_PARTS = {"x": 0, "y": 1, "z": 2, "yaw": 3}
MUSCLE = "muscle:"
DIFF_STEP = 1e-3  # frames, for the central difference where a projection is active


@dataclass
class OwnerPose:
    t: float
    rotations: dict[str, np.ndarray] = field(default_factory=dict)  # joint -> XYZ Euler degrees (3,)
    translations: dict[str, np.ndarray] = field(default_factory=dict)  # joint -> metres (3,)
    dofs: dict[str, dict[str, float]] = field(default_factory=dict)  # joint -> {dof: value}
    root: np.ndarray | None = None  # (4,) x, y, z, yaw degrees
    scalars: dict[str, float] = field(default_factory=dict)  # muscle activations and other plain channels
    world: np.ndarray | None = None  # (J, 4, 4) when a skeleton was given
    channel_rates: dict[str, object] = field(default_factory=dict)  # target -> d value / d frame
    linear_velocity: np.ndarray | None = None  # (J, 3) world metres per frame of each joint's origin
    angular_velocity: np.ndarray | None = None  # (J, 3) world radians per frame


def parse_target(target: str, skel=None) -> tuple[str, str, int | str | None]:
    """(kind, name, component): kind is "root", "rot", "slide", "dof", "muscle" or "scalar"."""
    if target.startswith(MUSCLE):
        return "muscle", target[len(MUSCLE) :], None
    head, dot, comp = target.rpartition(".")
    if not dot:
        return "scalar", target, None
    if head == ROOT and comp in ROOT_PARTS:
        return "root", ROOT, ROOT_PARTS[comp]
    if comp in EULER:
        return "rot", head, EULER[comp]
    if comp in SLIDE:
        return "slide", head, SLIDE[comp]
    if skel is not None and skel.has(head) and any(d.name == comp for d in skel.joint(head).dofs):
        return "dof", head, comp
    if skel is not None and not skel.has(head):
        # a DOF name that has dots itself (a ball's "<id>.x"): find the joint that owns it
        for j in skel.joints:
            for d in j.dofs:
                if target == f"{j.name}.{d.name}":
                    return "dof", j.name, d.name
    return ("dof", head, comp) if skel is None else ("scalar", target, None)


def _fill(values: dict, owner: str, skel, t: float) -> OwnerPose:
    p = OwnerPose(t)
    root = None
    for path, v in values.items():
        target = path[len(owner) + 1 :]
        kind, name, comp = parse_target(target, skel)
        if kind == "rot" and isinstance(comp, int):
            p.rotations.setdefault(name, np.zeros(3))[comp] = float(v)
        elif kind == "slide" and isinstance(comp, int):
            p.translations.setdefault(name, np.zeros(3))[comp] = float(v)
        elif kind == "dof":
            p.dofs.setdefault(name, {})[str(comp)] = float(v)
        elif kind == "root" and isinstance(comp, int):
            root = np.zeros(4) if root is None else root
            root[comp] = float(v)
        else:
            p.scalars[target if kind == "scalar" else MUSCLE + name] = v
    p.root = root
    return p


def root_matrix(root) -> np.ndarray:
    """(4, 4): turn about Z by yaw degrees, then move (identity for None); the character solver's rule."""
    m = np.eye(4)
    if root is None:
        return m
    a = np.radians(float(root[3]))
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    m[:3, 3] = root[:3]
    return m


def _world(skel, p: OwnerPose) -> np.ndarray:
    local = skel.local_from_euler(p.rotations, p.translations)
    if p.dofs:
        local_d = skel.local_from_dofs(p.dofs)
        rest = skel.rest_local()
        for name in p.dofs:
            i = skel.index(name)
            local[i] = local[i] @ np.linalg.inv(rest[i]) @ local_d[i]
    W = skel.world(local)
    if p.root is not None:
        W = np.einsum("ab,jbc->jac", root_matrix(p.root), W)
    return W


def owner_pose(store: dict, owner: str, t: float, skel=None,
               post: Callable[[OwnerPose], OwnerPose] | None = None, velocity: bool = True) -> OwnerPose:  # fmt: skip
    """The owner's pose at frame ``t``: channel values, world matrices (with ``skel``) and velocities.

    Pure: the same (store, owner, t, skel, post) always gives the same bits."""
    paths = S.channel_paths(store, owner)
    vals = S.evaluate(store, t, paths=paths)
    p = _fill(vals, owner, skel, t)
    if post is not None:
        p = post(p)
    if skel is not None:
        p.world = _world(skel, p)
    if not velocity:
        return p
    rates = S.velocity(store, t, paths=paths)
    p.channel_rates = {k[len(owner) + 1 :]: v for k, v in rates.items()}
    if skel is None:
        return p
    if post is None:
        h = 1e-4
        plus = {k: vals[k] + h * np.asarray(rates[k]) for k in vals}
        minus = {k: vals[k] - h * np.asarray(rates[k]) for k in vals}
        Wp = _world(skel, _fill(plus, owner, skel, t))
        Wm = _world(skel, _fill(minus, owner, skel, t))
        dW = (Wp - Wm) / (2 * h)
    else:
        h = DIFF_STEP
        Wp = _world(skel, owner_pose(store, owner, t + h, skel, post, velocity=False))
        Wm = _world(skel, owner_pose(store, owner, t - h, skel, post, velocity=False))
        dW = (Wp - Wm) / (2 * h)
    from ..skeleton.rotation import angular_velocity

    W = _world(skel, p) if p.world is None else p.world
    p.linear_velocity = dW[:, :3, 3]
    p.angular_velocity = angular_velocity(W[:, :3, :3], dW[:, :3, :3])
    return p
