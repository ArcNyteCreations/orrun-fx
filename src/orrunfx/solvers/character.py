# SPDX-License-Identifier: GPL-3.0-or-later
"""Character solver: anatomical characters (``orrunfx.character.core``) inside an Orrastra simulation.

Each character owns a :class:`orrunfx.character.core.flesh.solver.FleshSolver`: the anatomy field (bones, muscles,
fat), the skin sheet sliding over it and any rigid implants. The skeleton follows the character's pose
keys; the solver runs one flesh frame per scene frame, at the scene's frame rate, with the flesh
solver's own substeps (fat jiggle and skin slide are stiff, and they never couple back).

It is a time-driven solver (``substeps = 0``): the scheduler calls :meth:`advance_to` and the
character catches up to that time. Other solvers do not push it (one way, like keyframed colliders).

Colliders (phase M3): the simulated skin, as one Warp mesh refit every frame, is a
:class:`MeshColliders` for water (rule character -> liquid, one way). Rigid bodies couple the other
way round (rule rigid -> character, lagged): the character takes their boxes and hands back contact
forces from the skin, so a box can land and rest on a shoulder. Cloth reads the character's posed skin
through :func:`character_frames` (ZOZO: the whole shot, deforming; VBD: a character that holds still).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import warp as wp

from ..core.limits import index32
from ..coupling.interfaces import BoxColliders, ForceBatch, MeshColliders
from ..scene.scene import Character, Scene

FPS_TOLERANCE = 1e-6


def _smooth(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def root_at(c: Character, t: float) -> tuple[float, float, float, float] | None:
    """Where the keys put the whole skeleton at time ``t``: ``(x, y, z, yaw degrees)`` on top of the character's
    position, in a straight line between the keys that have a root (held before the first and after the last);
    None when no key has one (format 5 on; an imported walk). Live in-betweens and layers included."""
    if not (getattr(c, "live", None) or getattr(c, "layers", None)):
        return base_root_at(c, t)
    from ..character.motion import played_root

    return played_root(c, t)


def base_root_at(c: Character, t: float) -> tuple[float, float, float, float] | None:
    """``root_at`` from the keys alone, without live in-betweens and layers."""
    if getattr(c, "blend", "euler") == "curves":
        got = _curves(c, t).root
        return None if got is None else (float(got[0]), float(got[1]), float(got[2]), float(got[3]))
    pts = [(k.time, k.root) for k in c.keys if getattr(k, "root", None) is not None]
    if not pts:
        return None
    if t <= pts[0][0]:
        return tuple(pts[0][1])
    if t >= pts[-1][0]:
        return tuple(pts[-1][1])
    i = next(i for i in range(1, len(pts)) if pts[i][0] >= t)
    (ta, a), (tb, b) = pts[i - 1], pts[i]
    w = (t - ta) / (tb - ta) if tb > ta else 1.0
    return tuple(float(x) for x in (1.0 - w) * np.asarray(a, float) + w * np.asarray(b, float))


def root_matrix(root) -> np.ndarray:
    """(4, 4) world matrix of a root ``(x, y, z, yaw degrees)``: turn about Z, then move (identity for None)."""
    m = np.eye(4)
    if root is None:
        return m
    a = math.radians(float(root[3]))
    m[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    m[:3, 3] = root[:3]
    return m


def place_points(points: np.ndarray, position, root) -> np.ndarray:
    """Points posed at the character's ``position`` (no root) moved rigidly by ``root``: the Pose tool's live
    flesh and the playblast take the body there without simulating the travel."""
    if root is None:
        return points
    m = root_matrix(root)
    p = np.asarray(position, float)
    return ((np.asarray(points, float) - p) @ m[:3, :3].T + m[:3, 3] + p).astype(np.asarray(points).dtype)


def live_head(c: Character, t: float, euler: dict, points: np.ndarray, root=None) -> tuple[np.ndarray, tuple | None]:
    """What the live flesh leaves out: (``points`` placed in the scene, with the face of time ``t`` on them; the hair, brows and lashes as
    viewport segments or None). The hair rides the head and does not swing: nothing is simulated.
    ``root``: where the Pose tool has the body (None: where its keys do)."""
    from ..character.core.flesh.pose import world_from_spec

    from ..character import hairdo
    from ..character.armory import under_helm
    from ..character import breath
    from ..character.face import find, moves_at, turned
    from ..character.skin_shapes import on_skin

    face = find(c.package)
    if face is None and not breath.settings(c) and not c.rig.get("skin_shapes"):
        return points, None
    ch = load_character(c)
    world, root = world_from_spec(ch, euler), root_at(c, t) if root is None else root
    if root is not None:
        world = np.einsum("ab,jbc->jac", root_matrix(root), world)
    swell = on_skin(c, ch, world, t)
    if swell is not None:
        points = np.array(points + swell, points.dtype)
    if face is None:
        return points, None
    if (moves := moves_at(c, face, ch, t)) is not None:
        points = np.array(points)
        points[face.ids] += turned(face, moves, ch.body, ch.skeleton, world).astype(points.dtype)
    got = hairdo.grow(c.package, under_helm(c.armor, c.hairstyle, c.package))
    if got is None:
        return points, None
    head = list(ch.skeleton.joints).index("c_head")
    at = np.asarray(c.position, float)
    return points, hairdo.Mover(got, ch.skeleton.bind[head], still=True).pose(world[head], points - at, ch.body.points, at).segments()


def worn_pose(c: Character, euler: dict, t: float, made=None, root=None) -> dict:
    """The pose ``euler`` of time ``t`` as it is drawn: with the breath on it, and as the character can take it in its armor
    (``made``, when it is at hand), with the arms clear of the breastplate; then its bone constraints. ``root`` as in ``live_head``."""
    from ..character import breath, constraints, drivers

    euler = drivers.turned(c, euler, t, root)
    if breath.settings(c):
        euler = breath.posed(c, load_character(c), euler, t)
    if c.armor:
        from ..character.armory import with_room

        euler = with_room(c.package, c.armor, c.outfit, load_character(c), euler, made)
    return constraints.held(c, load_character(c), euler, t, root) if constraints.works(c) else euler


def worn_pose_at(c: Character, t: float, made=None) -> dict:
    """``pose_at`` as it is drawn (``worn_pose``)."""
    return worn_pose(c, pose_at(c, t), t, made)


def live_outfit(c: Character, t: float, euler: dict, root=None) -> tuple[dict, np.ndarray | None] | None:
    """The outfit and the armor in a pose shown live: (their pieces as the viewports' cloth, the skin points hidden under
    them), or None. ``euler``: as it is drawn (``worn_pose``).
    ``root`` as in ``live_head``."""
    from ..character.core.flesh.pose import world_from_spec

    from ..character import armory, wardrobe

    def made(make, *what):
        try:
            return make(c.package, *what)
        except (OSError, ValueError, KeyError, TypeError, IndexError):  # the cooked frame says why
            return None

    outfit = made(wardrobe.make, c.outfit) if c.outfit else None
    armor = made(armory.make, c.armor, c.outfit) if c.armor else None
    if outfit is None and armor is None:
        return None
    ch = load_character(c)
    world, root = world_from_spec(ch, euler), root_at(c, t) if root is None else root
    if root is not None:
        world = np.einsum("ab,jbc->jac", root_matrix(root), world)
    at = np.asarray(c.position, float)
    return armory.dressed(c.name, None if outfit is None else outfit.pose(world, at, _breathing(c, ch, outfit, world, t)), None if armor is None else armor.pose(world, at))


def _breathing(c: Character, ch, outfit, world, t: float):
    """What the breath and the skin's shapes do to each piece of the outfit, for ``Outfit.pose``; None without them."""
    from ..character.skin_shapes import on_skin

    d = on_skin(c, ch, world, t)
    if d is None:
        return None
    near = outfit.near(ch.body.points)
    return lambda i: np.einsum("nk,nkc->nc", near[i][1], d[near[i][0]])


def first_boxes(scene: Scene, origin) -> np.ndarray:
    """(n, 10) centre, turn (xyzw) and half size of the scene's boxes when the shot starts, seen from ``origin``: the
    MOST_BOXES nearest."""
    from scipy.spatial.transform import Rotation

    out = [[*b.start_pose(), *b.half_extents] for b in scene.rigid_boxes]
    out += [[*b.keys[0].position, *Rotation.from_euler("xyz", b.keys[0].rotation, degrees=True).as_quat(), *b.half_extents] for b in scene.animated_boxes if b.keys]
    q = np.array(out, float).reshape(-1, 10)
    q[:, :3] -= origin
    return q[np.sort(np.argsort(np.linalg.norm(q[:, :3], axis=1), kind="stable")[:MOST_BOXES])]


def rig_flesh(tier: str, flesh: dict) -> dict:
    """The settings the Pose tool's quick skin takes from a character: none from simulated flesh, whose names it does not know."""
    return {} if tier == "tissue" else dict(flesh)


def character_store(c: Character) -> dict:
    """The character's channels as an animation store (owner = its name, frames at ``c.fps``)."""
    return {"channels": {f"{c.name}/{p}": ch for p, ch in (c.channels or {}).items()}, "layers": []}


def _curves(c: Character, t: float):
    from ..anim import owner_pose

    return owner_pose(character_store(c), c.name, float(t) * float(getattr(c, "fps", 24.0)), velocity=False)


def character_pose(c: Character, t: float, lim=None, skel=None, velocity: bool = True):
    """The one evaluate-at-time call for a character (plan D5): an :class:`orrunfx.anim.OwnerPose` at time ``t``
    (seconds) with rotations, root, muscle activations from keys, world matrices (with ``skel``, an
    ``orrunfx.skeleton.Skeleton``) and velocities per frame. ``blend == "curves"`` evaluates each channel on its own
    curve (handles, easing, modifiers); the older blends keep their exact in-betweens and anatomical projection as
    the owner's post step (D5b), so a shot plays as it was saved."""
    from ..anim import owner_pose

    fps = float(getattr(c, "fps", 24.0))
    post = None
    if getattr(c, "blend", "euler") != "curves" or getattr(c, "live", None) or getattr(c, "layers", None) or getattr(c, "rig", None):
        def post(p):
            p.rotations = {j: np.asarray(v, float) for j, v in pose_at(c, p.t / fps, lim).items()}
            r = root_at(c, p.t / fps)
            p.root = None if r is None else np.asarray(r, float)
            return p

    return owner_pose(character_store(c), c.name, float(t) * fps, skel, post, velocity)


def pose_at(c: Character, t: float, lim=None) -> dict[str, np.ndarray]:
    """The character's pose at time ``t``: ``{joint: [x, y, z] degrees}`` blended smoothly between keys.

    ``blend == "channels"`` (scene format 4 on) is the same but per joint: each joint goes between the keys
    that name it (before its first key it holds that key, after its last the last), so one limb's keys move
    on their own; the joints' degrees of freedom blended this way are projected inside the limits together.
    ``blend == "limits"`` (scene format 3) blends the joints' own degrees of freedom and brings an
    in-between that leaves the body's anatomical limits back inside (:meth:`JointLimits.project`); joints
    the rig gives no degrees of freedom blend their Euler angles. ``"euler"`` (older scenes) blends each
    Euler angle on its own, and keyed times give the key exactly. ``lim``: the package's joint limits,
    when the caller has them. Live in-betweens and layers (format 28) are included."""
    from ..character.travel import ever_led

    if not (getattr(c, "live", None) or getattr(c, "layers", None) or ever_led(c)):
        return base_pose_at(c, t, lim)
    from ..character.motion import played_pose

    return played_pose(c, t, lim)


def base_pose_at(c: Character, t: float, lim=None) -> dict[str, np.ndarray]:
    """``pose_at`` from the keys alone, without live in-betweens and layers."""
    if getattr(c, "blend", "euler") == "curves":
        return {j: v.copy() for j, v in _curves(c, t).rotations.items()}
    if not c.keys:
        return {}
    keys = c.keys
    if getattr(c, "blend", "euler") == "channels":
        return _channels_at(c, t, lim)
    if t <= keys[0].time:
        return _blend(c, keys[0], keys[0], 0.0, lim)
    if t >= keys[-1].time:
        return _blend(c, keys[-1], keys[-1], 0.0, lim)
    i = next(i for i in range(1, len(keys)) if keys[i].time >= t)
    a, b = keys[i - 1], keys[i]
    w = _smooth((t - a.time) / (b.time - a.time))
    return _blend(c, a, b, w, lim)


def _blend(c: Character, a, b, w: float, lim) -> dict[str, np.ndarray]:
    out = {}
    for j in set(a.pose) | set(b.pose):
        va = np.asarray(a.pose.get(j, (0.0, 0.0, 0.0)), float)
        vb = np.asarray(b.pose.get(j, (0.0, 0.0, 0.0)), float)
        out[j] = (1.0 - w) * va + w * vb
    if getattr(c, "blend", "euler") != "limits":
        return out
    if lim is None:
        lim = rig_limits(c.package, c.limits)
        if lim is None:  # no package to read limits from: Euler blend
            return out
    limited = _limited_blend(lim, a, b, w)
    # joints the rig turns come from the limited blend; one at rest is listed only if a key names it
    return {**out, **{j: v for j, v in limited.items() if j in out or v.any()}}


def _joint_spans(keys, t: float) -> dict[str, tuple[tuple, tuple, float]]:
    """Per joint named by any key: (value before, value after, smooth weight) at time ``t``."""
    out: dict[str, tuple[tuple, tuple, float]] = {}
    track: dict[str, list] = {}
    for k in keys:  # keys are kept in time order
        for j, v in k.pose.items():
            track.setdefault(j, []).append((k.time, v))
    for j, tv in track.items():
        if t <= tv[0][0]:
            out[j] = (tv[0][1], tv[0][1], 0.0)
        elif t >= tv[-1][0]:
            out[j] = (tv[-1][1], tv[-1][1], 0.0)
        else:
            i = next(i for i in range(1, len(tv)) if tv[i][0] >= t)
            (ta, va), (tb, vb) = tv[i - 1], tv[i]
            out[j] = (va, vb, _smooth((t - ta) / (tb - ta)))
    return out


def _channels_at(c: Character, t: float, lim) -> dict[str, np.ndarray]:
    """Per-joint keys (``blend == "channels"``): each joint between its own neighbouring keys, in DOF space,
    the whole pose then projected inside the limits. When every key names every joint (as the Pose tool keys)
    this is exactly the "limits" blend."""
    spans = _joint_spans(c.keys, t)
    out = {j: (1.0 - w) * np.asarray(a, float) + w * np.asarray(b, float) for j, (a, b, w) in spans.items()}
    if lim is None:
        lim = rig_limits(c.package, c.limits)
        if lim is None:
            return out
    from ..character.core.rig import control

    q = _key_dofs(lim, _Pose({j: a for j, (a, _b, _w) in spans.items()}))
    qb = _key_dofs(lim, _Pose({j: b for j, (_a, b, _w) in spans.items()}))
    # each DOF takes its own joint's weight
    wd = np.zeros(lim.D)
    names = lim.sk.joints
    for d in range(lim.D):
        span = spans.get(names[int(lim._dof_joint[d])])
        wd[d] = span[2] if span else 0.0
    q = (1.0 - wd) * q + wd * control.nearer(lim, qb, q)
    if not lim.allowed(q):
        q = lim.project(q)
    e = control.euler_of(lim, q)
    zero = np.zeros(3)
    limited = {name: np.asarray(e[name], float) if name in e else zero.copy() for name in _dof_joint_names(lim)}
    return {**out, **{j: v for j, v in limited.items() if j in out or v.any()}}


@dataclass
class _Pose:
    pose: dict


def _limited_blend(lim, a, b, w: float) -> dict[str, np.ndarray]:
    """Euler of every joint with degrees of freedom: the keys blended in DOF space, projected into limits.
    Keyed frames go the same way, so a key the rig cannot make exactly (or past a limit) does not pop."""
    from ..character.core.rig import control

    qa = _key_dofs(lim, a)
    q = qa if w <= 0.0 else (1.0 - w) * qa + w * control.nearer(lim, _key_dofs(lim, b), qa)
    if not lim.allowed(q):
        q = lim.project(q)
    e = control.euler_of(lim, q)
    zero = np.zeros(3)
    return {name: np.asarray(e[name], float) if name in e else zero.copy() for name in _dof_joint_names(lim)}


KEY_DOFS_MEMO = 32768  # keys' degree-of-freedom poses kept per rig (least used go first): an imported clip has a key a frame


def _pose_sig(pose: dict) -> tuple:
    return tuple(sorted((j, tuple(float(x) for x in v)) for j, v in pose.items()))


def _key_dofs(lim, key) -> np.ndarray:
    """A key's degree-of-freedom vector, kept on the limits object per key content (keys are re-read often)."""
    return pose_dofs(lim, key.pose)


def pose_dofs(lim, pose: dict) -> np.ndarray:
    """``control.dofs_of`` of a key pose ({joint: [x, y, z]}), kept on ``lim`` by the pose's values."""
    from collections import OrderedDict

    from ..character.core.rig import control

    memo = lim.__dict__.setdefault("_orrun_key_dofs", OrderedDict())
    sig = _pose_sig(pose)
    q = memo.get(sig)
    if q is None:
        q = memo[sig] = control.dofs_of(lim, {j: list(v) for j, v in pose.items()})
        q.setflags(write=False)  # shared: whoever changes a pose takes a copy
        while len(memo) > KEY_DOFS_MEMO:
            memo.popitem(last=False)
    else:
        try:
            memo.move_to_end(sig)
        except KeyError:  # another thread dropped it meanwhile
            pass
    return q


def warm_pose_dofs(lim, poses: list[dict]) -> np.ndarray:
    """(N, D) ``pose_dofs`` of many key poses, the ones not kept yet worked out in one batch (an import's keys)."""
    from collections import OrderedDict

    from ..character.core.rig import control

    memo = lim.__dict__.setdefault("_orrun_key_dofs", OrderedDict())
    sigs = [_pose_sig(p) for p in poses]
    first: dict = {}
    for i, sg in enumerate(sigs):
        if sg not in memo and sg not in first:
            first[sg] = i
    todo = list(first.values())
    if todo:
        Q = control.dofs_of_many(lim, [{j: list(v) for j, v in poses[i].items()} for i in todo])
        for i, q in zip(todo, Q, strict=True):
            memo[sigs[i]] = q
        while len(memo) > KEY_DOFS_MEMO:
            memo.popitem(last=False)
    out = np.zeros((len(poses), lim.D))
    for i, s in enumerate(sigs):
        q = memo.get(s)
        out[i] = q if q is not None else pose_dofs(lim, poses[i])
    return out


def _dof_joint_names(lim) -> list[str]:
    names = lim.__dict__.get("_orrun_dof_names")
    if names is None:
        names = lim._orrun_dof_names = [lim.sk.joints[j] for j in sorted({int(x) for x in lim._dof_joint})]
    return names


MOTION_TAIL = 12  # frames worked out past the last key (the body settles); later frames hold the last
_MOTION: dict = {}  # (package, file time, keys, muscle keys, fps) -> (names, (T, M) activations)
_ACTIVATION: dict = {}  # (package, file time) -> its Activation
_MOTION_LOCK = threading.Lock()


def activation_at(c: Character, t: float, fps: float = 24.0, wait: bool = True) -> dict[str, float]:
    """Muscle activations of character ``c`` at time ``t`` (s): ``{muscle: 0..1}``.

    ``activation == "keys"``: only the hand-keyed channels (``c.muscles``), the rest relaxed (an empty dict
    with no channels, so a scene without muscle keys plays exactly as before). ``"motion"``: anatomical rig
    A3 works every muscle's effort out of the keyed motion (gravity and the motion's accelerations, least
    effort, smooth in time); keyed channels hold their values and the others make up the difference.
    ``wait=False`` (the UI thread) never starts that work: until it is done only the keyed channels come back."""
    from ..character import drivers
    from ..core.animation import evaluate_keys

    keyed = {m: min(1.0, max(0.0, _muscle_at(c, m, k, t, evaluate_keys))) for m, k in (c.muscles or {}).items() if k}
    for p in drivers.moves(c, "muscle:"):
        keyed[p[7:]] = min(1.0, max(0.0, drivers.value(c, p, t * float(c.fps)) or 0.0))
    if getattr(c, "activation", "keys") != "motion" or not c.keys:
        return keyed
    got = motion_activation(c, fps, wait)
    if got is None:
        return keyed
    names, act = got
    f = min(max(0, round(t * fps)), len(act) - 1)
    return {**dict(zip(names, (float(x) for x in act[f]), strict=True)), **keyed}


def _muscle_at(c: Character, m: str, keys, t: float, evaluate_keys) -> float:
    """A keyed muscle channel at ``t`` s: from the character's channel (frames, handles and easing included) when it
    has one, else from the seconds keys."""
    ch = (getattr(c, "channels", None) or {}).get(f"muscle:{m}")
    if ch is None:
        return evaluate_keys(keys, t)
    from ..anim.curve import value_at

    return float(value_at(ch, float(t) * float(getattr(c, "fps", 24.0))))


def motion_signature(c: Character, fps: float) -> tuple:
    """What the motion's effort depends on: the package file, every key, the muscle keys, fps and blend."""
    import os

    path = os.path.abspath(c.package)
    return ((path, os.path.getmtime(path)),
            tuple((k.time, tuple(sorted((j, tuple(v)) for j, v in k.pose.items()))) for k in c.keys),
            repr(sorted((c.muscles or {}).items())), float(fps), c.limits, getattr(c, "blend", "euler"),
            repr(sorted((getattr(c, "channels", None) or {}).items())),
            repr([getattr(c, n, None) or [] for n in ("layers", "contacts", "live", "rig")]))  # fmt: skip


def motion_activation(c: Character, fps: float, wait: bool = True) -> tuple[list[str], np.ndarray] | None:
    """A3 activations of every muscle for frames 0 .. the last key + MOTION_TAIL, kept per keys and package
    (worked out once per edit; a human takes about 0.14 s a frame on a CPU). ``wait=False``: None unless it is
    already worked out."""
    from ..core.animation import evaluate_keys

    sig = motion_signature(c, fps)
    pkg = sig[0]
    if not wait:
        return _MOTION.get(sig)
    with _MOTION_LOCK:
        hit = _MOTION.get(sig)
        if hit is not None:
            return hit
        from ..character.core.rig import control
        from ..character.core.rig.activation import Activation

        act = _ACTIVATION.get(pkg)
        if act is None:
            if len(_ACTIVATION) > 4:
                _ACTIVATION.clear()
            act = _ACTIVATION[pkg] = Activation(load_character(c))
        last = max([c.keys[-1].time, *(k[-1][0] for k in (c.muscles or {}).values() if k)])
        n = math.ceil(last * fps) + MOTION_TAIL
        lim = rig_limits(c.package, c.limits)
        poses = control.dofs_of_many(act.lim, [{j: list(v) for j, v in pose_at(c, f / fps, lim).items()}
                                               for f in range(n + 1)])  # fmt: skip
        keyed = {m: np.array([_muscle_at(c, m, k, f / fps, evaluate_keys) for f in range(n + 1)]).clip(0.0, 1.0)
                 for m, k in (c.muscles or {}).items() if k and m in act.names}  # fmt: skip
        frames = act.solve(np.array(poses), fps=fps, keyed=keyed or None)
        if len(_MOTION) > 16:
            _MOTION.clear()
        out = _MOTION[sig] = (list(frames.names), frames.activation)
        return out


def rig_limits(package: str, mode: str = "warn"):
    """The joint limits of a character package (built once per package file version and kept: a full human
    takes seconds), as a character whose ``limits`` are ``mode`` reads them: "warn" and "off" leave every pose as it is
    set (``core.rig.freedom``). None when the package cannot be read."""
    import os

    from ..character.core.rig.freedom import reader

    path = os.path.abspath(package)
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return None
    with _LIMITS_LOCK:  # the sim thread and the UI ask for it; build each once
        lim = _LIMITS.pop(key, None)
        if lim is None:
            from ..character.core.package import read_character
            from ..character.core.rig.limits import JointLimits

            lim = JointLimits(read_character(path))
        _LIMITS[key] = lim  # most recently used last
        while len(_LIMITS) > LIMITS_KEPT:
            _LIMITS.pop(next(iter(_LIMITS)))
        return reader(lim, mode)


LIMITS_KEPT = 32  # packages whose limits stay built (a crowd of different bodies)
_LIMITS_LOCK = threading.RLock()
_LIMITS: dict = {}


def load_character(c: Character):
    """The Character of a scene character: its package, with the skin weights painted on it (cached)."""
    from ..character import weights

    ch, rig = _package(c), getattr(c, "rig", None) or {}
    if not weights.fits(ch, rig):
        return ch
    key = (id(ch), weights.stamp(rig))
    out = _PAINTED.get(key)
    if out is None or out.as_made is not ch:
        if len(_PAINTED) > 8:
            _PAINTED.clear()
        out = _PAINTED[key] = weights.painted(ch, rig)
    return out


_PAINTED: dict = {}


def _package(c: Character):
    """The Character as its package has it (cached by path and file time)."""
    import os

    from ..character.core.package import read_character

    path = os.path.abspath(c.package)
    key = (path, os.path.getmtime(path))
    ch = _PACKAGES.get(key)
    if ch is None:
        ch = read_character(path)
        if len(_PACKAGES) > 8:
            _PACKAGES.clear()
        _PACKAGES[key] = ch
    return ch


_PACKAGES: dict = {}


def check_character(c: Character) -> dict:
    """Read the package and check the keys name its joints. Returns a short summary; raises ValueError."""
    import os

    if not os.path.isfile(c.package):
        raise ValueError(f"character {c.name!r}: no package at {c.package!r} (make one with new_character)")
    try:
        ch = load_character(c)
    except Exception as e:  # noqa: BLE001 - any read failure is the package's fault, report it
        raise ValueError(f"character {c.name!r}: cannot read {c.package!r}: {e}") from None
    joints = set(ch.skeleton.joints)
    for k in c.keys:
        unknown = sorted(set(k.pose) - joints)
        if unknown:
            raise ValueError(f"character {c.name!r}: no joints named {unknown[:5]} in {ch.name}")
    from ..character.core.flesh.solver import FleshSettings

    try:
        if c.tier == "tissue":
            from ..flesh.model import TissueSettings
            from ..flesh.setup import refusal

            TissueSettings.of(c.flesh)
            why = refusal(ch, c.package)
            if why:
                raise ValueError(f"character {c.name!r} can't have simulated muscle and skin: {why}")
        else:
            FleshSettings.preset(c.tier, **c.flesh)
    except TypeError as e:
        raise ValueError(f"character {c.name!r}: unknown flesh setting ({e})") from None
    return {"character": ch.name, "joints": len(joints), "skin_points": _skin_count(ch),
            "muscles": len(ch.muscles), "sheet": ch.sheet is not None}  # fmt: skip


def _skin_count(ch) -> int:
    return len(ch.sheet.rest) if getattr(ch, "sheet", None) is not None else len(ch.body.points)


@dataclass
class _Run:
    obj: Character
    ch: Any  # the character core's Character
    flesh: Any  # and its FleshSolver
    frame: int = 0
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    world: np.ndarray | None = None  # this frame's joint world matrices
    world_before: np.ndarray | None = None  # the frame before's
    triangles: Any = None  # (T, 3) body mesh triangles, set by build
    near: np.ndarray | None = None  # (V, K) sheet particles that carry each body vertex (sheet skins only)
    near_w: np.ndarray | None = None  # (V, K) their weights
    splat_order: np.ndarray | None = None  # Z-order of the posed splats (splat_store), found once
    face: Any = None  # character.face.Face of a package that has one
    face_now: np.ndarray | None = None  # this frame's moves of its points, on top of the skinned skeleton (world axes)
    face_before: np.ndarray | None = None  # the frame before's
    swell_now: np.ndarray | None = None  # what this frame's breath (where the flesh isn't simulated) and shapes do to the skin (character/skin_shapes.py)
    swell_before: np.ndarray | None = None  # the frame before's
    hair: Any = None  # character.hairdo.Mover of a person
    outfit: Any = None  # character.wardrobe.Outfit it wears
    outfit_error: str = ""  # why it can't
    armor: Any = None  # character.armory.Armor it wears
    armor_error: str = ""  # why it can't
    outfit_near: list | None = None  # per piece: the skin points next to it and their shares


SHEET_NEIGHBOURS = 4


def _rest_splat_points(ch, s) -> np.ndarray:
    """Where a character's splats sit in its rest pose (float32), for their Z-order: a SplatSet's binding
    point on its rest triangle, or a sheet splat's rest centroid plus its rest offset."""
    if hasattr(s, "triangle"):
        p = np.einsum("nk,nki->ni", np.asarray(s.barycentric, float), np.asarray(ch.body.points, float)[s.triangle])
    else:
        rest = np.asarray(ch.sheet.rest, float)
        p = np.einsum("nk,nki->ni", np.asarray(s.weights, float), rest[s.particles]) + np.asarray(s.rest_delta, float)
    return np.ascontiguousarray(p, np.float32)


def _carry_by_sheet(run: _Run) -> None:
    """For a skin-sheet character: which sheet particles move each body-mesh vertex, and how much."""
    from scipy.spatial import cKDTree

    rest = np.asarray(run.ch.sheet.rest, float)
    d, i = cKDTree(rest).query(np.asarray(run.ch.body.points, float), k=SHEET_NEIGHBOURS)
    w = 1.0 / np.maximum(d, 1e-5)
    run.near, run.near_w = i, w / w.sum(axis=1, keepdims=True)


# contact of rigid boxes on the skin: each box is felt at 26 points (corners, edge middles, face centres)
BOX_SAMPLES = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                        if (x, y, z) != (0, 0, 0)], np.float32)  # fmt: skip
CONTACT_HZ = 25.0  # a resting box bobs on the skin at about this rate
CONTACT_DAMPING = 0.7  # of critical
MOST_BOXES = 16  # boxes that can touch one character's simulated flesh at a time
SKIN_THICKNESS = 0.002  # metres of contact skin around the surface
SKIN_FRICTION = 0.6


@wp.kernel
def _box_contacts(
    mesh: wp.uint64,
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    half: wp.array[wp.vec3],
    mass: wp.array[float],
    samples: wp.array[wp.vec3],
    thickness: float,
    omega: float,
    zeta: float,
    mu: float,
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
):
    b, k = wp.tid()
    m = mass[b]
    if m <= 0.0:
        return
    tf = q[b]
    c = wp.transform_get_translation(tf)
    p = wp.transform_point(tf, wp.cw_mul(samples[k], half[b]))
    res = wp.mesh_query_point_sign_normal(mesh, p, 0.05)
    if not res.result:
        return
    cp = wp.mesh_eval_position(mesh, res.face, res.u, res.v)
    n = wp.normalize(wp.mesh_eval_face_normal(mesh, res.face))
    depth = thickness - wp.dot(p - cp, n)  # how far the sample is inside the contact skin
    if res.sign < 0.0:
        depth = thickness + wp.length(p - cp)
    if depth <= 0.0:
        return
    # a point's share of the box: about four points carry a resting box
    mk = m * 0.25
    stiff = mk * omega * omega
    damp = 2.0 * zeta * mk * omega
    w = wp.spatial_bottom(qd[b])  # (linear at the centre, angular), as BoxColliders carry it
    v = wp.spatial_top(qd[b]) + wp.cross(w, p - c)
    vs = wp.mesh_eval_velocity(mesh, res.face, res.u, res.v)
    vr = v - vs
    vn = wp.dot(vr, n)
    fn = stiff * depth - damp * vn
    if fn <= 0.0:
        return
    vt = vr - vn * n
    ft = -damp * vt
    lt = wp.length(ft)
    if lt > mu * fn:
        ft = ft * (mu * fn / lt)
    f = fn * n + ft
    wp.atomic_add(force, b, f)
    wp.atomic_add(torque, b, wp.cross(p - c, f))


class CharacterSolver:
    name = "character"
    substeps = 0  # time-driven: advance_to
    frame_end = True  # also advanced at each frame's end, so a cached frame holds that frame's skin
    offscreen_policies = ("catch_up",)  # besides freeze (core/activity.py)

    def __init__(self):
        self.runs: list[_Run] = []
        self.fps = 24.0
        self.device = "cpu"
        self.mesh: wp.Mesh | None = None
        self._boxes: dict[str, BoxColliders] = {}
        self._out: dict[str, ForceBatch] = {}
        self.pressed: dict = {}  # character -> coupling.flesh.SkinFlesh, for those cloth meets substep by substep
        self._activity_reset()

    def build(self, scene: Scene, device: str) -> None:
        from ..character.core.flesh.solver import FleshSettings, FleshSolver

        from ..character.face import find as find_face

        self.fps = float(scene.settings.fps)
        self._solid: list = []
        self.device = device
        self.runs = []
        self.pressed = {}
        for c in scene.characters:
            ch = load_character(c)
            if c.tier == "tissue":  # real muscle, fat and skin (docs/plans/flesh-sim.md)
                from ..flesh.model import TissueSettings
                from ..flesh.setup import prepare
                from ..flesh.solver import TissueSolver

                own = TissueSettings.of(c.flesh)
                at = np.asarray(c.position, float)
                sol = TissueSolver(prepare(ch, c.package, own), ch, self.fps, -float(at[2]) if own.floor else None,
                                   first_boxes(scene, at), scene.settings.gravity)
            else:
                settings = FleshSettings.preset(c.tier, **{**c.flesh, "fps": self.fps})
                sol = FleshSolver(settings)
                sol.build(ch, device, sheet=getattr(ch, "sheet", None))
            run = _Run(c, ch, sol, offset=np.asarray(c.position, float), face=find_face(c.package))
            from ..scene.usd_character import triangulate

            run.triangles = triangulate(ch.body.face_counts, ch.body.face_indices)
            if getattr(ch, "sheet", None) is not None:
                _carry_by_sheet(run)
            self._pose(run, 0.0)
            sol.step_frame()  # frame 0: settles on the first pose with no jump
            self._grow_hair(run, scene.settings.gravity)
            self._dress(run)
            self.runs.append(run)
        self._build_mesh()

    # -- the skin as one collision mesh ------------------------------------------------------------
    def _all_skin(self) -> np.ndarray:
        return np.concatenate([self.skin_mesh(r.obj.name)[0] for r in self.runs]).astype(np.float32)

    def _build_mesh(self) -> None:
        self.mesh, self._boxes, self._out = None, {}, {}
        if not self.runs:
            return
        tris, base = [], 0
        for r in self.runs:
            tris.append(r.triangles + base)
            base += len(r.ch.body.points)
        pts = self._all_skin()
        self._skin_prev = pts
        self.mesh = wp.Mesh(
            points=wp.array(pts, dtype=wp.vec3, device=self.device),
            indices=wp.array(index32(np.concatenate(tris), "character triangles", ravel=True), dtype=int,
                             device=self.device),
            velocities=wp.zeros(len(pts), dtype=wp.vec3, device=self.device),
        )

    def _refit(self) -> None:
        if self.mesh is None:
            return
        pts = self._all_skin()
        self.mesh.points.assign(pts)
        self.mesh.velocities.assign((pts - self._skin_prev) * self.fps)
        self._skin_prev = pts
        self.mesh.refit()

    def colliders(self) -> MeshColliders | None:
        """The skin of every character, for water (and anything else that takes a deforming mesh)."""
        if self.mesh is None:
            return None
        return MeshColliders(self.mesh, SKIN_THICKNESS, SKIN_FRICTION)

    def set_colliders(self, source: str, colliders) -> None:
        """Rigid boxes that land on the skin (rule rigid -> character, lagged)."""
        if isinstance(colliders, BoxColliders):
            self._boxes[source] = colliders

    def reaction_forces(self, source: str) -> ForceBatch | None:
        """Contact forces of the skin on the boxes from ``source``: springs and dampers on the samples of each
        box inside the skin, with Coulomb friction. The skin itself does not give way (one way)."""
        cols = self._boxes.get(source)
        if cols is None or self.mesh is None or cols.count == 0:
            return None
        out = self._out.get(source)
        if out is None or out.force.shape[0] != cols.count:
            z = lambda: wp.zeros(cols.count, dtype=wp.vec3, device=self.device)
            out = self._out[source] = ForceBatch(z(), z())
            self._samples = wp.array(BOX_SAMPLES, dtype=wp.vec3, device=self.device)
        out.force.zero_()
        out.torque.zero_()
        if cols.mass is None:
            return None
        dev = self.device
        q = cols.transform if cols.transform.device == dev else cols.transform.to(dev)
        qd = cols.velocity if cols.velocity.device == dev else cols.velocity.to(dev)
        half = cols.half_extents if cols.half_extents.device == dev else cols.half_extents.to(dev)
        mass = cols.mass if cols.mass.device == dev else cols.mass.to(dev)
        wp.launch(_box_contacts, (cols.count, len(BOX_SAMPLES)),
                  [self.mesh.id, q, qd, half, mass, self._samples, SKIN_THICKNESS, 2.0 * math.pi * CONTACT_HZ,
                   CONTACT_DAMPING, SKIN_FRICTION, out.force, out.torque], device=dev)  # fmt: skip
        return out

    # -- cloth on simulated flesh (coupling/body.py) -----------------------------------------------------------------
    def flesh_ahead(self, t: float) -> dict:
        """name -> (skin at time ``t``, skin one frame later, triangles) of every tissue character. The later frame is run
        now, so cloth can follow the skin through the frame; everyone else sees it when the frame ends (advance_to)."""
        at = math.floor(t * self.fps + FPS_TOLERANCE)
        out = {}
        for run in self.runs:
            if run.obj.tier != "tissue":
                continue
            name, now = run.obj.name, self.skin_mesh(run.obj.name)[0].copy()
            if run.frame <= at and name not in self.frozen and name not in self._behind:
                while run.frame < at + 1:
                    run.frame += 1
                    self._pose(run, run.frame / self.fps)
                    run.flesh.step_frame()
                self._ran_ahead = True
            elif run.frame > at and name in self._skin_was:  # asked again for the same frame
                now = self._skin_was[name]
            self._skin_was[name] = now
            out[name] = (now, self.skin_mesh(name)[0], run.triangles)
        return out

    def touch(self, sources: list) -> None:
        """Solvers whose boxes dent simulated flesh (rigid boxes and animated ones)."""
        self._solid = sources

    def _boxes_now(self, run: _Run) -> None:
        """Tell the run where the boxes nearest to it are."""
        n = len(run.flesh.first_boxes)
        cols = [b for s in self._solid if (b := s.colliders()) is not None and b.count] if n else []
        if not cols:
            return
        q, half = (np.concatenate([getattr(b, k).numpy() for b in cols]).astype(float) for k in ("transform", "half_extents"))
        q[:, :3] -= run.offset
        far = np.linalg.norm(q[:, :3] - run.world[0, :3, 3], axis=1) - np.linalg.norm(half, axis=1)
        near = np.sort(np.argsort(far, kind="stable")[:n])
        if len(near) == n:
            run.flesh.set_boxes(np.concatenate([q, half], 1)[near], near)

    def press_flesh(self, contact) -> None:
        """What cloth pressed on a character's skin (coupling.body.BodyContact): felt from its next frame on."""
        self._run(contact.name).flesh.press(contact)

    def _grow_hair(self, run: _Run, gravity) -> None:
        from ..character import hairdo
        from ..character.armory import under_helm

        c = run.obj
        got = hairdo.grow(c.package, under_helm(c.armor, c.hairstyle, c.package)) if run.face is not None else None
        if got is None:
            return
        run.hair = hairdo.Mover(got, run.ch.skeleton.bind[self._head(run)], self.fps, gravity)
        run.hair.start(run.world[self._head(run)])

    @staticmethod
    def _head(run: _Run) -> int:
        return list(run.ch.skeleton.joints).index("c_head")

    def hair(self, name: str):
        """The character's hair, brows and lashes now (``character.hairdo.HairPose``), or None."""
        run = self._run(name)
        if run.hair is None:
            return None
        skin = self.skin_mesh(name)[0] - run.offset
        over = None
        if run.hair.hairdo.has_hair and run.hair.hairdo.reaches_shoulders:
            from ..core.character_view import vertex_normals

            now = self.outfit(name)
            tops = [] if now is None else [(p, x - run.offset) for p, x in zip(now.outfit.pieces, now.points, strict=True)
                                           if now.outfit.settings["pieces"][p.name]["make"] in ("top", "cloak", "scarf")]  # fmt: skip
            over = [(skin, vertex_normals(skin, run.triangles).astype(float))]
            over += [(x[: p.outer], vertex_normals(x, p.tris)[: p.outer].astype(float)) for p, x in tops]
        return run.hair.pose(run.world[self._head(run)], skin, run.ch.body.points, run.offset, over)

    @staticmethod
    def _dress(run: _Run) -> None:
        from ..character import armory, wardrobe

        run.outfit, run.outfit_error, run.outfit_near = None, "", None
        run.armor, run.armor_error = None, ""
        if run.obj.armor:
            try:
                run.armor = armory.make(run.obj.package, run.obj.armor, run.obj.outfit)
            except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
                run.armor_error = str(e) or type(e).__name__
        try:
            run.outfit = wardrobe.make(run.obj.package, run.obj.outfit)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            run.outfit_error = str(e) or type(e).__name__

    def outfit(self, name: str):
        """The character's ready outfit now (``character.wardrobe.OutfitPose``), or None. It goes with the skeleton, and with
        what simulated flesh does on top of that."""
        run = self._run(name)
        if run.outfit is None:
            return None
        skin = self.skin_mesh(name)[0] - run.offset
        off = skin - self._skinned_body(run, run.world)
        moved = None
        if run.face is not None:
            off[run.face.ids] = 0.0  # a talking jaw doesn't pull at the collar
        if np.abs(off).max(initial=0.0) > 1e-4:
            if run.outfit_near is None:
                run.outfit_near = run.outfit.near(run.ch.body.points)

            def moved(i: int) -> np.ndarray:
                at, share = run.outfit_near[i]
                return np.einsum("nk,nkc->nc", share, off[at])

        return run.outfit.pose(run.world, run.offset, moved)

    def outfit_error(self, name: str) -> str:
        """Why the character can't wear the outfit it was given ("" when it can)."""
        return self._run(name).outfit_error

    def armor(self, name: str):
        """The character's armor now (``character.armory.ArmorPose``), or None. Plates go with the skeleton alone."""
        run = self._run(name)
        return None if run.armor is None else run.armor.pose(run.world, run.offset)

    def armor_error(self, name: str) -> str:
        """Why the character can't wear the armor it was given ("" when it can)."""
        return self._run(name).armor_error

    @staticmethod
    def _with_face(run: _Run, points: np.ndarray, part: float = 1.0) -> np.ndarray:
        """The skin with this frame's breath and face on it (``part`` of the way from the last frame's)."""
        swells = [(d, k) for d, k in ((run.swell_now, part), (run.swell_before, 1.0 - part)) if d is not None and k > 0.0]
        if not swells and run.face_now is None and (part >= 1.0 or run.face_before is None):
            return points
        out = np.array(points)
        for d, k in swells:
            out += (k * d).astype(out.dtype)
        for move, k in ((run.face_now, part), (run.face_before, 1.0 - part)):
            if move is not None and k > 0.0:
                out[run.face.ids] += (k * move).astype(out.dtype)
        return out

    def _pose(self, run: _Run, t: float) -> None:
        from ..character.core.flesh.pose import world_from_spec

        from ..character import breath, skin_shapes
        from ..character.face import moves_at, turned

        world = world_from_spec(run.ch, worn_pose_at(run.obj, t, run.armor))
        root = root_at(run.obj, t)
        run.world_before = run.world
        run.world = world if root is None else np.einsum("ab,jbc->jac", root_matrix(root), world)
        run.swell_before = run.swell_now
        if run.obj.tier == "tissue":  # the simulated trunk swells from within
            run.flesh.set_breath(breath.amounts(run.obj, run.ch, t))
            run.swell_now = skin_shapes.moves(run.obj, run.ch, run.world, t)
        else:
            run.swell_now = skin_shapes.on_skin(run.obj, run.ch, run.world, t)
        run.flesh.set_pose(run.world, activation_at(run.obj, t, self.fps) or None)
        run.face_before, run.face_now = run.face_now, None
        if run.face is not None and (moves := moves_at(run.obj, run.face, run.ch, t)) is not None:
            run.face_now = turned(run.face, moves, run.ch.body, run.ch.skeleton, run.world)
        if run.obj.tier == "tissue":
            self._boxes_now(run)

    def advance_to(self, t: float) -> None:
        """Run flesh frames until each character has reached time ``t`` (whole frames, at the scene's fps)."""
        target = math.floor(t * self.fps + FPS_TOLERANCE)
        self._target = target
        moved, self._ran_ahead = self._ran_ahead, False
        for run in self.runs:
            if run.obj.name in self.frozen or run.obj.name in self._behind:
                continue  # dormant off screen, or catching up between frames (catch_up)
            live = self.pressed.get(run.obj.name)
            if live is not None:
                goal = math.floor(t * self.fps * live.substeps + FPS_TOLERANCE)
                while run.frame * live.substeps + live.sub < goal:
                    live.step()
                    if live.sub == 0:
                        run.frame = live.frame
                        if run.hair is not None:
                            run.hair.step(run.world[self._head(run)])
                        moved = True
                continue
            while run.frame < target:
                run.frame += 1
                self._pose(run, run.frame / self.fps)
                run.flesh.step_frame()
                if run.hair is not None:
                    run.hair.step(run.world[self._head(run)])
                moved = True
        if moved:
            self._refit()

    # -- cloth on the skin (coupling/flesh.py) ----------------------------------------------------------
    def press_skins(self) -> list:
        """Every character's flesh as a partner for tight cloth. From now on it steps by its own substeps, so the
        cloth meets the skin on its way through a frame and the skin feels the cloth within it."""
        from ..coupling.flesh import SkinFlesh

        for run in self.runs:
            if run.obj.tier == "tissue" or run.obj.name in self.pressed or run.flesh.settings.mode != "sim":
                continue
            self.pressed[run.obj.name] = SkinFlesh(
                run.obj.name, run.flesh, lambda t, r=run: (self._skin_between(r, t), r.triangles),
                lambda f, r=run: self._pose(r, f / self.fps), self.fps,
                None if run.near is None else (run.near, run.near_w))
        return list(self.pressed.values())

    def _skin_between(self, run: _Run, t: float) -> np.ndarray:
        """The skin mesh ``t`` of the way from the last frame's rig to this one's."""
        if run.near is None:
            return self._with_face(run, run.flesh.points() + run.offset, t)
        f = run.flesh
        a0, a1 = f.anchor0.numpy().astype(float), f.anchor1.numpy().astype(float)
        moved = f.points() - f.origin - ((1.0 - t) * a0 + t * a1)
        base = self._skinned_body(run, run.world)
        if t < 1.0 and run.world_before is not None:
            base = (1.0 - t) * self._skinned_body(run, run.world_before) + t * base
        out = base + np.einsum("vk,vkc->vc", run.near_w, moved[run.near]) + run.offset
        return self._with_face(run, out, t)

    @staticmethod
    def _skinned_body(run: _Run, world) -> np.ndarray:
        from ..character.core.skinning import lbs

        body = run.ch.body
        if body.joint_indices is None or world is None:
            return np.asarray(body.points, float)
        return lbs(body.points, run.ch.skeleton, body.joint_indices, body.joint_weights, world)

    def step(self, dt: float) -> None:  # pragma: no cover - time-driven, never stepped by substeps
        raise RuntimeError("the character solver is driven by advance_to")

    # -- activity regions (core/activity.py) ------------------------------------------------------------
    def _activity_reset(self) -> None:
        self.frozen: set[str] = set()  # characters dormant off screen: their flesh is not run, its frame waits
        self._ran_ahead = False  # flesh_ahead has run a frame the others have not seen yet
        self._skin_was: dict[str, np.ndarray] = {}
        self._behind: set[str] = set()  # relevant again under catch_up, still running the frames they missed
        self._policy = "freeze"
        self._target = 0
        self.frozen_frames = 0
        self.catch_up_frames = 0

    @property
    def missed(self) -> float:
        late = [self._target - r.frame for r in self.runs if r.obj.name in self._behind]
        return max(late, default=0) / self.fps

    def regions(self):
        """One region per character: its skin's box and fastest skin point."""
        from ..core.activity import Regions

        if not self.runs:
            return Regions.empty()
        lo, hi, sp = [], [], []
        for r in self.runs:
            p = r.flesh.points() + r.offset
            lo.append(p.min(0))
            hi.append(p.max(0))
            sp.append(float(np.linalg.norm(r.flesh.velocities(), axis=1).max(initial=0.0)))
        return Regions(np.array(lo), np.array(hi), np.array(sp))

    def set_relevance(self, levels, policy: str = "freeze") -> None:
        """Dormant characters stop running their flesh. Relevant again, they either jump to the pose of now and
        settle in one frame (freeze: nobody saw the jump, a look-ahead before it is in view) or run the frames
        they missed, a few per frame (catch_up)."""
        names = [r.obj.name for r in self.runs]
        frozen = set() if levels is None else {n for n, lv in zip(names, levels, strict=True) if int(lv) == 0}
        thawed = self.frozen - frozen
        self.frozen, self._policy = frozen, policy
        self.frozen_frames += len(frozen)
        if policy == "catch_up":
            self._behind |= thawed
            return
        self._behind.clear()
        moved = False
        for run in self.runs:
            if run.obj.name in thawed and run.frame < self._target:
                run.frame = self._target
                if run.obj.tier == "tissue":
                    run.flesh.reset()  # simulated flesh feels the jump as motion: start it again in the pose of now
                self._pose(run, run.frame / self.fps)
                run.flesh.step_frame()
                if run.hair is not None:
                    run.hair.start(run.world[self._head(run)])
                self._press_again(run)
                moved = True
        if moved:
            self._refit()

    def _press_again(self, run: _Run) -> None:
        """A whole frame ran outside ``SkinFlesh``: it carries on from there, with nothing pressing."""
        if self.pressed.pop(run.obj.name, None) is not None:
            self.press_skins()
            live = self.pressed[run.obj.name]
            live.frame = live.aimed = run.frame

    def catch_up(self, budget: float) -> float:
        """Run up to ``budget`` seconds of missed frames for characters relevant again (catch_up)."""
        most = max(1, round(budget * self.fps))
        moved = False
        for run in self.runs:
            if run.obj.name not in self._behind or run.obj.name in self.frozen:
                continue
            for _ in range(min(most, self._target - run.frame)):
                run.frame += 1
                self._pose(run, run.frame / self.fps)
                run.flesh.step_frame()
                if run.hair is not None:
                    run.hair.step(run.world[self._head(run)])
                self.catch_up_frames += 1
                self._press_again(run)
                moved = True
            if run.frame >= self._target:
                self._behind.discard(run.obj.name)
        if moved:
            self._refit()
        return self.missed

    def reset(self) -> None:
        self._activity_reset()
        for run in self.runs:
            run.flesh.reset()
            run.frame = 0
            self._pose(run, 0.0)
            run.flesh.step_frame()
            if run.hair is not None:
                run.hair.start(run.world[self._head(run)])
        if self.pressed:
            self.pressed.clear()
            self.press_skins()
        self._build_mesh()

    # -- results -----------------------------------------------------------------------------------
    def skin(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Posed skin points and normals (P, 3) of one character, world space, metres."""
        run = self._run(name)
        if run.near is None:
            return self._with_face(run, run.flesh.points() + run.offset), run.flesh.normals()
        return run.flesh.points() + run.offset, run.flesh.normals()

    def joints(self, name: str) -> np.ndarray:
        """This frame's joint world matrices (J, 4, 4) of one character, column vectors, world metres
        (the character's position included): what the skeleton holds, for caches and the USD bake."""
        run = self._run(name)
        w = np.array(run.world, np.float64)
        w[:, :3, 3] += run.offset
        return w

    def skin_faces(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(face_counts, face_indices) of the skin mesh (the body mesh's polygons)."""
        run = self._run(name)
        return np.asarray(run.ch.body.face_counts), np.asarray(run.ch.body.face_indices)

    def skin_mesh(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The simulated skin as a triangle mesh: points (V, 3) world metres and triangles (T, 3), on the body
        mesh's topology. Colliders, caches and the viewport read the skin through this.

        With a body-mesh skin the points are the simulated particles. With a skin sheet (meshless) the body
        mesh is skinned and each vertex moved by the slide, sag and jiggle of its nearest sheet particles
        (their offset from the skinned anchors). The Poly track's mesh carried by the sheet replaces that."""
        run = self._run(name)
        if run.near is None:
            return self._with_face(run, run.flesh.points() + run.offset), run.triangles
        base = self._skinned_body(run, run.world)
        moved = run.flesh.points() - run.flesh.anchors()
        out = base + np.einsum("vk,vkc->vc", run.near_w, moved[run.near]) + run.offset
        return self._with_face(run, out), run.triangles

    def surfels(self, name: str) -> dict[str, np.ndarray]:
        """The character's skin surfels posed on its simulated skin: ``centres`` (N, 3) world metres,
        ``normals`` (N, 3), ``radii`` (N, 2) metres along the disc's two axes, ``albedo`` (N, 3) linear,
        ``opacity`` (N,). Empty arrays when the package has no splats. What draws them reads
        ``splat_store`` instead (32 bytes a splat)."""
        posed = self._posed_splats(name)
        if posed is None:
            z = np.zeros((0, 3))
            return {"centres": z, "normals": z, "radii": np.zeros((0, 2)), "albedo": z, "opacity": np.zeros(0)}
        from ..character.core.splats import quat_to_matrix

        pos, quat, scale, s = posed
        return {"centres": pos, "normals": quat_to_matrix(quat)[:, :, 2], "radii": scale[:, :2],
                "albedo": np.asarray(s.albedo, float), "opacity": np.asarray(s.opacity, float)}  # fmt: skip

    def splat_store(self, name: str, positions: str = "f32"):
        """The posed splats as a compact ``core.splatstore.SplatStore`` (docs/NATIVE_CORE.md "Compact splats"),
        or None when the package has no splats. The viewport, the frame cache and the renderer's file read
        this. Rows keep one Z-order, that of the rest pose: the same in every frame and after a resume, so row i
        is the same splat all through a cache (a skin barely reorders as it moves, and sorting every frame
        would cost more than packing)."""
        posed = self._posed_splats(name)
        if posed is None:
            return None
        from ..core import native
        from ..core.splatstore import SplatStore

        pos, quat, scale, s = posed
        run = self._run(name)
        if run.splat_order is None or len(run.splat_order) != len(pos):
            run.splat_order = native.morton_order(_rest_splat_points(run.ch, s))
        o = run.splat_order
        extra = getattr(s, "extra", None) or {}
        kind = np.asarray(extra["kind"])[o] if "kind" in extra else None
        store = SplatStore.pack(pos[o], scale[o], quat[o], np.asarray(s.albedo)[o], np.asarray(s.opacity)[o],
                                kind=kind, positions=positions, sort=False)
        for b in store.blocks():  # order maps each stored splat back to the SplatSet's row
            b.order = o[b.order]
        return store

    def _posed_splats(self, name: str):
        """(positions with the character's offset, wxyz rotations, scales, the SplatSet), or None."""
        run = self._run(name)
        s = run.ch.splats
        if s is None or len(s) == 0:
            return None
        from ..character.core.splats import SplatSet, pose

        pts = run.flesh.points()
        if isinstance(s, SplatSet):
            pos, quat, scale = pose(run.ch.body.points, pts, s)[:3]
        else:
            from ..character.core.sheet import pose_sheet_splats

            pos, quat, scale, _ = pose_sheet_splats(run.ch.sheet, pts, run.flesh.normals(), s)
        return pos + run.offset, quat, scale, s

    def _run(self, name: str) -> _Run:
        run = next((r for r in self.runs if r.obj.name == name), None)
        if run is None:
            raise KeyError(name)
        return run

    def state_arrays(self) -> list:
        """Tissue runs keep their state on the sims' Vulkan device and check it themselves (TissueSolver._read)."""
        runs = [r for r in self.runs if r.obj.tier != "tissue"]
        return [r.flesh.x for r in runs] + [r.flesh.v for r in runs]

    def close(self) -> None:
        for r in self.runs:
            if hasattr(r.flesh, "close"):
                r.flesh.close()

    def stats(self) -> dict:
        out = {}
        for r in self.runs:
            s = r.flesh.stats()
            tris = len(r.triangles)
            out[r.obj.name] = {"frame": r.frame, "tier": r.obj.tier, "output": r.obj.output,
                               "particles": s["particles"], "triangles": tris,
                               "surfels": len(r.ch.splats) if r.ch.splats is not None else 0,
                               "max_slide_m": s["max_slide_m"], "kinetic_energy": s["kinetic_energy"]}  # fmt: skip
            live = self.pressed.get(r.obj.name)
            if live is not None:
                out[r.obj.name]["cloth_force_n"] = [float(a) for a in live.force]
                out[r.obj.name]["cloth_pressure_capped"] = live.capped
        return {"characters": out, "frozen": sorted(self.frozen), "catching_up": sorted(self._behind)}


def moves_until(c: Character) -> float:
    """Seconds up to which the character's keys, layers or breath move it; 0 when it stands still, inf when it breathes."""
    from ..character import breath

    if breath.settings(c):
        return math.inf
    from ..anim.curve import channel_parts
    from ..character.drivers import moved_until
    from ..anim.keys import frame

    last = max(c.keys[-1].time if len(c.keys) > 1 else 0.0, moved_until(c))
    for p, ch in c.channels.items():
        if p.startswith(("face:", "shape:")) and len(channel_parts(ch)[0]) > 1:
            last = max(last, max(frame(k) for k in channel_parts(ch)[0]) / float(c.fps))
    for ly in getattr(c, "layers", None) or []:
        for ch in () if ly.get("mute") else ly["channels"].values():
            fs = [frame(k) for k in channel_parts(ch)[0]]
            if len(fs) > 1:
                last = max(last, max(fs) / float(c.fps))
    return last


BREATHED = 20.0  # [s]


def character_frames(c: Character, fps: float, device: str, after: float = 1.0):
    """A character's simulated skin through its whole shot, for cloth that needs the body ahead of time
    (ZOZO takes moving colliders as keyframes): (times (K,), frames (K, V, 3), triangles (T, 3), friction).
    Runs from 0 to the last key plus ``after`` seconds (the skin settling); one frame if it never moves. A shot has no end of its
    own, so a breath is followed for ``BREATHED`` seconds, or as long as the keys go."""
    import copy

    from ..scene.scene import Scene

    scene = Scene()
    scene.settings.fps = fps
    one = copy.deepcopy(c)
    scene.characters = [one]
    solver = CharacterSolver()
    try:
        solver.build(scene, device)
        last = moves_until(c)
        if last == math.inf:
            last = max(moves_until(replace(c, rig={})), BREATHED)
        n = int(math.ceil((last + after) * fps)) if last > 0 else 0
        frames = [solver.skin_mesh(c.name)[0]]
        for f in range(1, n + 1):
            solver.advance_to(f / fps)
            frames.append(solver.skin_mesh(c.name)[0])
        tris = solver.runs[0].triangles
    finally:
        solver.close()  # simulated flesh holds a whole solver on the graphics card
    return np.arange(len(frames)) / fps, np.stack(frames), np.asarray(tris), SKIN_FRICTION
