# SPDX-License-Identifier: GPL-3.0-or-later
"""Motion capture onto a character as keys (anatomical rig A8 parts 2 and 3).

``motion_limbs`` reads a BVH file or a USD file's skeletal animation (a UsdSkel Skeleton with its SkelAnimation)
and answers both skeletons' limbs and the automatic mapping (what the Pose Lens's mapping editor shows).
``motion_keys`` retargets the file onto the character's control rig (``splatchar.rig.retarget``: limbs to limbs,
planted feet kept, every pose inside the body's limits, tails and spare limbs swinging after the body) and returns
scene keys, one per scene frame, each with the whole body's ``root`` (format 5). Both are pure (no scene, no undo)
so the app can run the slow part on a worker thread; results are kept by file version and settings, so the
engine command that keys them (``char_rig_import_motion``) answers at once after the worker has run.

Units and up axis: a USD stage's own ``metersPerUnit`` and ``upAxis`` when it states them; otherwise (and for
BVH) ``unit`` "auto" picks the file unit (centimetres, inches, metres, ...) that makes the legs a human-like height,
and ``up`` "auto" the taller rest axis; retargeting scales by leg length anyway, so the unit only matters for how
contacts are found.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

UNITS = (0.01, 0.0254, 1.0, 0.1, 0.001, 0.056444)  # cm, inch, m, dm, mm, CMU (0.45 x 1/0.0254 x ...)
LEG_GUESS = 0.85  # metres: the rest hip height "auto" aims the unit at
MAX_SECONDS = 600.0  # a longer clip is refused (an import that never ends)
_CACHE: OrderedDict = OrderedDict()
_LOCK = threading.Lock()
_KEEP = 6


USD_EXT = (".usd", ".usda", ".usdc", ".usdz")
SCENE_EXT = {".fbx": "fbx", ".gltf": "gltf", ".glb": "gltf"}  # read through orrunfx.interchange
MOTION_EXT = (".bvh", *USD_EXT, *SCENE_EXT)


def kind_of(path: str) -> str:
    """"bvh", "usd", "fbx" or "gltf" by the file's extension."""
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext in USD_EXT:
        return "usd"
    if ext == ".bvh":
        return "bvh"
    if ext in SCENE_EXT:
        return SCENE_EXT[ext]
    raise ValueError(f"motion files are BVH, FBX, glTF or USD ({', '.join(MOTION_EXT)}), got {os.path.basename(path)!r}")


def _read(path: str):
    from splatchar.rig.bvh import read_bvh

    p = os.fspath(path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"no BVH file at {p!r}")
    with open(p, encoding="utf-8", errors="replace") as f:
        return read_bvh(f.read())


# ---------------------------------------------------------------------------------------------- USD (UsdSkel)
@dataclass
class UsdClip:
    """A UsdSkel skeleton's animation as world joint positions, in the file's own axes and units (like a BVH
    ``Clip`` before ``motion``)."""

    names: list[str]
    parents: np.ndarray
    rest_pos: np.ndarray  # (J, 3)
    positions: np.ndarray  # (F, J, 3)
    fps: float
    skeleton: str  # the Skeleton prim's path
    skeletons: list[str]  # every animated Skeleton in the file
    unit: float | None  # metres per unit, when the stage says so
    up: str | None  # "y" or "z", when the stage says so

    def rest(self) -> np.ndarray:
        return self.rest_pos


def _leaf_names(tokens) -> list[str]:
    """Joint names from UsdSkel joint paths: the last path element, a namespace ("mixamorig:") dropped, made
    unique (two "end" joints get the parent's name in front)."""
    leaf = [str(t).rsplit("/", 1)[-1].rsplit(":", 1)[-1] for t in tokens]
    seen: dict[str, int] = {}
    for n in leaf:
        seen[n] = seen.get(n, 0) + 1
    out = []
    for t, n in zip(tokens, leaf, strict=True):
        if seen[n] > 1:
            parts = str(t).split("/")
            n = "_".join(p.rsplit(":", 1)[-1] for p in parts[-2:])
        out.append(n)
    return out


def _read_usd(path: str, prim: str = "") -> UsdClip:
    """The animated skeleton at ``prim`` (default: the file's first Skeleton with an animation) sampled once per
    frame from its first to its last time sample (the stage's time codes per second over frames per second)."""
    try:
        from pxr import Usd, UsdGeom, UsdSkel
    except ImportError as e:  # pragma: no cover - depends on the install
        raise ValueError("reading USD needs Pixar's USD library: pip install usd-core") from e

    p = os.fspath(path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"no USD file at {p!r}")
    stage = Usd.Stage.Open(p, Usd.Stage.LoadAll)
    if stage is None:
        raise ValueError(f"USD could not open {p!r}")
    cache = UsdSkel.Cache()
    found = []
    for x in stage.Traverse():
        if x.IsA(UsdSkel.Skeleton):
            q = cache.GetSkelQuery(UsdSkel.Skeleton(x))
            if q and q.GetAnimQuery() and q.GetAnimQuery().GetJointTransformTimeSamples():
                found.append((str(x.GetPath()), q))
    if not found:
        raise ValueError("the file has no animated skeleton (a UsdSkel Skeleton with a SkelAnimation bound by "
                         "skel:animationSource)")  # fmt: skip
    if prim:
        hit = [f for f in found if f[0] == prim or f[0].endswith("/" + prim.strip("/"))]
        if not hit:
            raise ValueError(f"no animated skeleton {prim!r}; the file has: {[f[0] for f in found]}")
        path_, sq = hit[0]
    else:
        path_, sq = found[0]
    times = list(sq.GetAnimQuery().GetJointTransformTimeSamples())
    tcps = float(stage.GetTimeCodesPerSecond() or 24.0)
    fps = float(stage.GetFramesPerSecond() or tcps)
    step = tcps / fps
    t0, t1 = float(times[0]), float(times[-1])
    n = int(np.floor((t1 - t0) / step + 1e-6)) + 1
    if n / fps > MAX_SECONDS:
        raise ValueError(f"the clip is longer than {MAX_SECONDS:g} s; cut it first")
    skel = sq.GetSkeleton()
    xf = UsdGeom.XformCache()

    def world(code, at_rest=False):
        xf.SetTime(Usd.TimeCode(code))
        m = np.array(sq.ComputeJointSkelTransforms(Usd.TimeCode(code), at_rest), np.float64)  # (J, 4, 4) row-vectors
        L = np.array(xf.GetLocalToWorldTransform(skel.GetPrim()), np.float64)
        return (m @ L)[:, 3, :3]

    pos = np.stack([world(t0 + i * step) for i in range(n)])
    try:
        rest = world(t0, True)
    except Exception:  # noqa: BLE001 - no rest transforms: the bind pose, in the skeleton's space
        bind = np.array(skel.GetBindTransformsAttr().Get(), np.float64)
        rest = (bind @ np.array(xf.GetLocalToWorldTransform(skel.GetPrim()), np.float64))[:, 3, :3]
    topo = sq.GetTopology()
    parents = np.array([int(topo.GetParent(j)) for j in range(len(sq.GetJointOrder()))], np.int64)
    unit = float(UsdGeom.GetStageMetersPerUnit(stage)) if UsdGeom.StageHasAuthoredMetersPerUnit(stage) else None
    up = str(UsdGeom.GetStageUpAxis(stage)).lower() if stage.HasAuthoredMetadata("upAxis") else None
    return UsdClip(_leaf_names(sq.GetJointOrder()), parents, rest, pos, fps, path_, [f[0] for f in found], unit, up)


def _read_scene(path: str, prim: str = "") -> UsdClip:
    """The animated skeleton named ``prim`` (default: the first) of an FBX or glTF file, in metres and Z up."""
    from ..interchange import read
    from ..interchange.model import Skeleton, moved, still

    p = os.fspath(path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"no file at {p!r}")
    d = read(p)
    found = [(i, n) for i, n in enumerate(d.nodes) if isinstance(n.data, Skeleton)
             and n.data.local.ndim == 4 and not still(n.data.local)]
    if not found:
        raise ValueError("the file has no animated skeleton")
    hit = [x for x in found if not prim or x[1].name == prim]
    if not hit:
        raise ValueError(f"no animated skeleton {prim!r}; the file has: {[n.name for _, n in found]}")
    i, n = hit[0]
    if len(d.frames) / d.fps > MAX_SECONDS:
        raise ValueError(f"the clip is longer than {MAX_SECONDS:g} s; cut it first")
    sk, world = n.skeleton(), d.world(i)
    pos = moved(world, sk.posed()[..., :3, 3])
    rest = moved(world if world.ndim == 2 else world[0], sk.bind[:, :3, 3])
    return UsdClip(_leaf_names(sk.names), np.asarray(sk.parents, np.int64), rest, pos, d.fps, n.name,
                   [x.name for _, x in found], 1.0, "z")


def _up_of(clip) -> str:
    rest = clip.rest()
    span = rest.max(0) - rest.min(0)
    return "z" if span[2] > span[1] else "y"


def _unit_of(clip, up: str) -> float:
    """The file unit (metres per unit) that makes the rest pelvis about a human hip height above the feet."""
    from splatchar.rig.bvh import Y_UP

    M = Y_UP if up == "y" else np.eye(3)
    rest = clip.rest() @ M.T
    h = float(rest[:, 2].max() - rest[:, 2].min()) * 0.5  # about the hips' height
    if h <= 0:
        return 0.01
    return min(UNITS, key=lambda u: abs(np.log(u * h / LEG_GUESS)))


def motion_of(path: str, unit: float | str = "auto", up: str = "auto", prim: str = ""):
    """(Motion, unit, up) of a BVH or USD file, with "auto" settled (a USD stage's own metersPerUnit and upAxis
    when it states them, else guessed as for BVH). ``prim``: which animated USD skeleton (default the first)."""
    return _motion_info(path, unit, up, prim)[:3]


def _motion_info(path: str, unit, up, prim: str = ""):
    """``motion_of`` plus the skeleton read and every animated skeleton in the file (USD; "" and [] for BVH)."""
    if kind_of(path) != "bvh":
        return _usd_motion(_read_usd(path, prim) if kind_of(path) == "usd" else _read_scene(path, prim), unit, up)
    clip = _read(path)
    up = _up_of(clip) if up == "auto" else up
    up = str(up).lower()
    if up not in ("y", "z"):
        raise ValueError(f"up: 'y', 'z' or 'auto', got {up!r}")
    u = _unit_of(clip, up) if unit == "auto" else float(unit)
    if not u > 0:
        raise ValueError(f"unit: metres per file unit above 0 (0.01 for centimetres), got {unit!r}")
    if clip.frames.shape[0] / clip.fps > MAX_SECONDS:
        raise ValueError(f"the clip is longer than {MAX_SECONDS:g} s; cut it first")
    return clip.motion(unit=u, up=up), u, up, "", []


def _usd_motion(clip: UsdClip, unit, up):
    """``_motion_info`` of a USD clip: the stage's own unit and up axis for "auto" when it states them."""
    from splatchar.rig.bvh import Y_UP, Motion

    if up == "auto":
        up = clip.up if clip.up in ("y", "z") else _up_of(clip)
    up = str(up).lower()
    if up not in ("y", "z"):
        raise ValueError(f"up: 'y', 'z' or 'auto', got {up!r}")
    u = (clip.unit or _unit_of(clip, up)) if unit == "auto" else float(unit)
    if not u > 0:
        raise ValueError(f"unit: metres per file unit above 0 (0.01 for centimetres), got {unit!r}")
    M = Y_UP if up == "y" else np.eye(3)
    m = Motion(list(clip.names), clip.parents, u * clip.rest_pos @ M.T, u * clip.positions @ M.T, clip.fps)
    return m, u, up, clip.skeleton, clip.skeletons


def _limb_rows(limbs, names) -> list[dict]:
    return [{"key": lb.key, "kind": lb.kind, "side": lb.side, "joints": [names[j] for j in lb.joints],
             "effector": names[lb.effector]} for lb in limbs]  # fmt: skip


def motion_limbs(lim, path: str, unit: float | str = "auto", up: str = "auto", prim: str = "") -> dict:
    """The file's limbs and the character's, the automatic mapping (target limb -> [source limb, phase]; source
    "follow" for a limb that swings after the body) and the character's tails (they always follow through).
    A USD file also answers its animated skeletons and the one read."""
    from splatchar.rig import retarget as RT
    from splatchar.rig.follow import tails_of

    motion, u, up, skel, skels = _motion_info(path, unit, up, prim)
    src = RT.limbs_of(motion.names, motion.parents, motion.rest)
    t_rest = lim.world(np.zeros((1, lim.D)))[1][0]
    names = list(lim.sk.joints)
    tgt = RT.limbs_of(names, lim.parents, t_rest)
    tails = [{"key": c.key, "joints": [names[j] for j in c.joints[1:]]} for c in tails_of(names, lim.parents, t_rest, tgt)]
    return {"source": _limb_rows(src, motion.names), "target": _limb_rows(tgt, names), "tails": tails,
            "kind": kind_of(path), "skeleton": skel, "skeletons": skels,
            "mapping": {k: [s, float(p)] for k, (s, p) in RT.auto_mapping(src, tgt).items()},
            "frames": motion.frames, "fps": float(motion.fps), "seconds": round((motion.frames - 1) / motion.fps, 4),
            "unit": u, "up": up}  # fmt: skip


def resample(motion, fps: float):
    """The motion at ``fps`` (linear between the file's frames): one key per scene frame."""
    from splatchar.rig.bvh import Motion

    if abs(motion.fps - fps) <= 1e-4 * fps:  # the same rate (a BVH's frame time is written to a few digits)
        return motion if motion.fps == fps else Motion(list(motion.names), np.asarray(motion.parents), motion.rest,
                                                        motion.positions, float(fps))  # fmt: skip
    n = int(np.floor((motion.frames - 1) / motion.fps * fps + 1e-3)) + 1
    f = np.arange(n) * motion.fps / fps
    i = np.minimum(np.floor(f).astype(int), motion.frames - 1)
    j = np.minimum(i + 1, motion.frames - 1)
    w = (f - i)[:, None, None]
    pos = (1.0 - w) * motion.positions[i] + w * motion.positions[j]
    return Motion(list(motion.names), np.asarray(motion.parents), motion.rest, pos, float(fps))


def _norm_mapping(mapping) -> dict | None:
    if mapping is None:
        return None
    out = {}
    for k, v in dict(mapping).items():
        if v is None or v == "" or (isinstance(v, (list, tuple)) and (not v or v[0] in (None, ""))):
            continue  # this limb follows nothing: it stays as the rig leaves it
        src, phase = (v, 0.0) if isinstance(v, str) else (v[0], float(v[1]) if len(v) > 1 else 0.0)
        out[str(k)] = (str(src), phase)
    return out


def _check_mapping(lim, motion, mapping: dict) -> None:
    """Target limbs and source limbs must exist, and a leg follows a leg, an arm an arm."""
    from splatchar.rig import retarget as RT

    src = {lb.key: lb.kind for lb in RT.limbs_of(motion.names, motion.parents, motion.rest)}
    tgt = {lb.key: lb.kind for lb in RT.limbs_of(list(lim.sk.joints), lim.parents, lim.world(np.zeros((1, lim.D)))[1][0])}
    from splatchar.rig.follow import FOLLOW

    for t, (s, phase) in mapping.items():
        if t not in tgt:
            raise ValueError(f"mapping: the character has no limb {t!r}; its limbs: {sorted(tgt)}")
        if s == FOLLOW:
            if tgt[t] == "leg":
                raise ValueError(f"mapping: {t} is a leg; legs carry the body, so a leg cannot follow through "
                                 "(map it to a leg of the file or to nothing)")  # fmt: skip
            continue
        if s not in src:
            raise ValueError(f"mapping: the file has no limb {s!r}; its limbs: {sorted(src)}")
        if src[s] != tgt[t]:
            raise ValueError(f"mapping: {t} is a {tgt[t]} and {s} a {src[s]}: a leg follows a leg, an arm an arm")
        if not 0.0 <= phase < 1.0:
            raise ValueError(f"mapping: {t}'s phase is a share of a step, 0 to below 1, got {phase}")
    if not any(tgt[t] == "leg" and s != FOLLOW for t, (s, _p) in mapping.items()):
        raise ValueError("mapping: at least one leg must follow a leg of the file (the body walks on its legs)")


def _signature(package: str, path: str, fps: float, unit, up, mapping, start: float, every: int, place: bool,
               whole: bool, prim: str = "", follow: float = 0.0):  # fmt: skip
    def mtime(p):
        try:
            return os.stat(p).st_mtime_ns
        except OSError:
            return None

    m = None if mapping is None else tuple(sorted((k, v[0], round(v[1], 6)) for k, v in mapping.items()))
    return (os.fspath(package), mtime(package), os.fspath(path), mtime(path), round(float(fps), 6), unit, up, m,
            round(float(start), 6), int(every), bool(place), bool(whole), str(prim), round(float(follow), 4))  # fmt: skip


def motion_keys(lim, package: str, path: str, fps: float, unit: float | str = "auto", up: str = "auto",
                mapping=None, start: float = 0.0, every: int = 1, place: bool = True, whole: bool = False,
                prim: str = "", follow: float = 0.0) -> dict:  # fmt: skip
    """Retarget the BVH or USD file at ``path`` (USD: the animated skeleton ``prim``, default the first) onto the character (``lim``: its joint limits) and answer scene keys:
    ``{"keys": [{"time", "pose", "root"}...], "info": {...}}``. One key every ``every`` scene frames from
    ``start`` s (the last frame always keyed). ``place``: the clip starts where the character stands, facing as
    it faces (else the file's own place and heading). ``mapping``: target limb -> [source limb, phase] (None:
    automatic; a limb mapped to nothing stays as the rig leaves it, one mapped to "follow" swings after the body).
    ``follow`` 0..1: how loosely tails and "follow" limbs swing after the body (0: they ride along). ``whole``:
    every key names every joint (per-joint keys, blend "channels")."""
    from splatchar.rig import retarget as RT

    mapping = _norm_mapping(mapping)
    every = max(1, int(every))
    follow = min(max(float(follow), 0.0), 1.0)
    sig = _signature(package, path, fps, unit, up, mapping, start, every, place, whole, prim, follow)
    with _LOCK:
        hit = _CACHE.get(sig)
        if hit is not None:
            _CACHE.move_to_end(sig)
            return hit
    from .commands import _key_poses

    motion, u, up_ = motion_of(path, unit, up, prim)
    source_fps = float(motion.fps)
    if mapping is not None:
        _check_mapping(lim, motion, mapping)
    motion = resample(motion, float(fps))
    r = RT.retarget(motion, lim, mapping=mapping, follow=follow)
    root, yaw = np.array(r.root, float), np.array(r.yaw, float)
    if place:  # start where the character stands, facing its own way: the path turned and moved to the origin
        a = -np.radians(yaw[0])
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        # the skeleton's own origin (root of the turn) at frame 0 goes to (0, 0, z0)
        o = root[0] * np.array([1.0, 1.0, 0.0])
        root = (root - o) @ R.T
        yaw = yaw - yaw[0]
    F = len(r.q)
    frames = sorted({*range(0, F, every), F - 1})
    keys = [{"time": round(float(start) + f / float(fps), 7), "pose": pose,
             "root": [round(float(x), 6) for x in (*root[f], yaw[f])]}
            for f, pose in zip(frames, _key_poses(lim, r.q[frames], whole), strict=True)]  # fmt: skip
    world = r.world(lim)
    eff = {lb.key: lb.effector for lb in RT.limbs_of(list(lim.sk.joints), lim.parents, lim.world(np.zeros((1, lim.D)))[1][0])}
    sl = {k: round(1000.0 * RT.foot_slide(world, eff[k], c), 3) for k, c in r.contact.items() if c.any() and k in eff}
    viol = int((~np.atleast_1d(lim.allowed(r.q[frames]))).sum())  # one batched check
    info = {"frames": F, "keys": len(keys), "fps": float(fps), "seconds": round((F - 1) / float(fps), 4),
            "source_fps": source_fps, "unit": u, "up": up_, "follow_m": r.stats.get("follow_m", {}),
            "mapping": {k: [s, float(p)] for k, (s, p) in r.mapping.items()}, "scale": round(float(r.scale), 4),
            "foot_slide_mm": sl, "limit_violations": viol, "solve_s": round(float(r.seconds), 3),
            "distance_m": round(float(np.linalg.norm(root[-1, :2] - root[0, :2])), 4)}  # fmt: skip
    out = {"keys": keys, "info": info}
    with _LOCK:
        _CACHE[sig] = out
        while len(_CACHE) > _KEEP:
            _CACHE.popitem(last=False)
    return out


bvh_limbs = motion_limbs  # the A8 part 2 names
bvh_keys = motion_keys

__all__ = ["MOTION_EXT", "bvh_keys", "bvh_limbs", "kind_of", "motion_keys", "motion_limbs", "motion_of", "resample"]
