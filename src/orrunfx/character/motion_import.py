# SPDX-License-Identifier: GPL-3.0-or-later
"""Motion capture onto a character as keys (anatomical rig A8 part 2).

``bvh_limbs`` reads a BVH file and answers both skeletons' limbs and the automatic mapping (what the Pose Lens's
mapping editor shows). ``bvh_keys`` retargets the file onto the character's control rig
(``splatchar.rig.retarget``: limbs to limbs, planted feet kept, every pose inside the body's limits) and returns
scene keys, one per scene frame, each with the whole body's ``root`` (format 5). Both are pure (no scene, no undo)
so the app can run the slow part on a worker thread; results are kept by file version and settings, so the
engine command that keys them (``char_rig_import_bvh``) answers at once after the worker has run.

Units and up axis: ``unit`` "auto" picks the file unit (centimetres, inches, metres, ...) that makes the legs a
human-like height, and ``up`` "auto" the taller rest axis; retargeting scales by leg length anyway, so the unit only
matters for how contacts are found.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict

import numpy as np

UNITS = (0.01, 0.0254, 1.0, 0.1, 0.001, 0.056444)  # cm, inch, m, dm, mm, CMU (0.45 x 1/0.0254 x ...)
LEG_GUESS = 0.85  # metres: the rest hip height "auto" aims the unit at
MAX_SECONDS = 600.0  # a longer clip is refused (an import that never ends)
_CACHE: OrderedDict = OrderedDict()
_LOCK = threading.Lock()
_KEEP = 6


def _read(path: str):
    from splatchar.rig.bvh import read_bvh

    p = os.fspath(path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"no BVH file at {p!r}")
    with open(p, encoding="utf-8", errors="replace") as f:
        return read_bvh(f.read())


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


def motion_of(path: str, unit: float | str = "auto", up: str = "auto"):
    """(Motion, unit, up) of a BVH file, with "auto" settled."""
    clip = _read(path)
    up = _up_of(clip) if up == "auto" else str(up).lower()
    if up not in ("y", "z"):
        raise ValueError(f"up: 'y', 'z' or 'auto', got {up!r}")
    u = _unit_of(clip, up) if unit == "auto" else float(unit)
    if not u > 0:
        raise ValueError(f"unit: metres per file unit above 0 (0.01 for centimetres), got {unit!r}")
    if clip.frames.shape[0] / clip.fps > MAX_SECONDS:
        raise ValueError(f"the clip is longer than {MAX_SECONDS:g} s; cut it first")
    return clip.motion(unit=u, up=up), u, up


def _limb_rows(limbs, names) -> list[dict]:
    return [{"key": lb.key, "kind": lb.kind, "side": lb.side, "joints": [names[j] for j in lb.joints],
             "effector": names[lb.effector]} for lb in limbs]  # fmt: skip


def bvh_limbs(lim, path: str, unit: float | str = "auto", up: str = "auto") -> dict:
    """The file's limbs and the character's, and the automatic mapping (target limb -> [source limb, phase])."""
    from splatchar.rig import retarget as RT

    motion, u, up = motion_of(path, unit, up)
    src = RT.limbs_of(motion.names, motion.parents, motion.rest)
    t_rest = lim.world(np.zeros((1, lim.D)))[1][0]
    names = list(lim.sk.joints)
    tgt = RT.limbs_of(names, lim.parents, t_rest)
    return {"source": _limb_rows(src, motion.names), "target": _limb_rows(tgt, names),
            "mapping": {k: [s, float(p)] for k, (s, p) in RT.auto_mapping(src, tgt).items()},
            "frames": motion.frames, "fps": float(motion.fps), "seconds": round((motion.frames - 1) / motion.fps, 4),
            "unit": u, "up": up}  # fmt: skip


def resample(motion, fps: float):
    """The motion at ``fps`` (linear between the file's frames): one key per scene frame."""
    from splatchar.rig.bvh import Motion

    if abs(motion.fps - fps) < 1e-6:
        return motion
    n = int(np.floor((motion.frames - 1) / motion.fps * fps + 1e-6)) + 1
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
    for t, (s, phase) in mapping.items():
        if t not in tgt:
            raise ValueError(f"mapping: the character has no limb {t!r}; its limbs: {sorted(tgt)}")
        if s not in src:
            raise ValueError(f"mapping: the file has no limb {s!r}; its limbs: {sorted(src)}")
        if src[s] != tgt[t]:
            raise ValueError(f"mapping: {t} is a {tgt[t]} and {s} a {src[s]}: a leg follows a leg, an arm an arm")
        if not 0.0 <= phase < 1.0:
            raise ValueError(f"mapping: {t}'s phase is a share of a step, 0 to below 1, got {phase}")
    if not any(tgt[t] == "leg" for t in mapping):
        raise ValueError("mapping: at least one leg must follow a leg of the file (the body walks on its legs)")


def _signature(package: str, path: str, fps: float, unit, up, mapping, start: float, every: int, place: bool,
               whole: bool):  # fmt: skip
    def mtime(p):
        try:
            return os.stat(p).st_mtime_ns
        except OSError:
            return None

    m = None if mapping is None else tuple(sorted((k, v[0], round(v[1], 6)) for k, v in mapping.items()))
    return (os.fspath(package), mtime(package), os.fspath(path), mtime(path), round(float(fps), 6), unit, up, m,
            round(float(start), 6), int(every), bool(place), bool(whole))  # fmt: skip


def bvh_keys(lim, package: str, path: str, fps: float, unit: float | str = "auto", up: str = "auto",
             mapping=None, start: float = 0.0, every: int = 1, place: bool = True, whole: bool = False) -> dict:  # fmt: skip
    """Retarget the BVH file at ``path`` onto the character (``lim``: its joint limits) and answer scene keys:
    ``{"keys": [{"time", "pose", "root"}...], "info": {...}}``. One key every ``every`` scene frames from
    ``start`` s (the last frame always keyed). ``place``: the clip starts where the character stands, facing as
    it faces (else the file's own place and heading). ``mapping``: target limb -> [source limb, phase] (None:
    automatic; a limb mapped to nothing stays as the rig leaves it). ``whole``: every key names every joint
    (per-joint keys, blend "channels")."""
    from splatchar.rig import retarget as RT

    mapping = _norm_mapping(mapping)
    every = max(1, int(every))
    sig = _signature(package, path, fps, unit, up, mapping, start, every, place, whole)
    with _LOCK:
        hit = _CACHE.get(sig)
        if hit is not None:
            _CACHE.move_to_end(sig)
            return hit
    from .commands import _key_pose

    motion, u, up_ = motion_of(path, unit, up)
    if mapping is not None:
        _check_mapping(lim, motion, mapping)
    motion = resample(motion, float(fps))
    r = RT.retarget(motion, lim, mapping=mapping)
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
    keys = []
    for f in frames:
        keys.append({"time": round(float(start) + f / float(fps), 7), "pose": _key_pose(lim, r.q[f], whole),
                     "root": [round(float(x), 6) for x in (*root[f], yaw[f])]})  # fmt: skip
    world = r.world(lim)
    eff = {lb.key: lb.effector for lb in RT.limbs_of(list(lim.sk.joints), lim.parents, lim.world(np.zeros((1, lim.D)))[1][0])}
    sl = {k: round(1000.0 * RT.foot_slide(world, eff[k], c), 3) for k, c in r.contact.items() if c.any() and k in eff}
    viol = int(sum(not lim.allowed(q) for q in r.q[frames]))
    info = {"frames": F, "keys": len(keys), "fps": float(fps), "seconds": round((F - 1) / float(fps), 4),
            "source_fps": float(_read(path).fps), "unit": u, "up": up_,
            "mapping": {k: [s, float(p)] for k, (s, p) in r.mapping.items()}, "scale": round(float(r.scale), 4),
            "foot_slide_mm": sl, "limit_violations": viol, "solve_s": round(float(r.seconds), 3),
            "distance_m": round(float(np.linalg.norm(root[-1, :2] - root[0, :2])), 4)}  # fmt: skip
    out = {"keys": keys, "info": info}
    with _LOCK:
        _CACHE[sig] = out
        while len(_CACHE) > _KEEP:
            _CACHE.popitem(last=False)
    return out


__all__ = ["bvh_keys", "bvh_limbs", "motion_of", "resample"]
