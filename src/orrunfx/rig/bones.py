# SPDX-License-Identifier: GPL-3.0-or-later
"""Bones on a field (hands-on R2a): placed in the middle of the volume, laid in chains by a stroke, mirrored, and
the parts bound to them rigidly.

The field does the guessing. A click on a limb's surface casts through it: the joint goes halfway through the
thickness, then climbs the distance field to its ridge (the medial line), so a bone sits in the middle of a limb
whichever side it was clicked from. A stroke along a limb is a run of such clicks, smoothed and cut into bones of
even length. Mirror uses the model's own symmetry (x = 0, Blender's convention: +x is the character's left, ``.L``).

Hard bind: each owner shape rides the one bone that holds most of its volume (nearest bone segment, measured
inside the shape). A shape split across bones is flagged: it needs soft weights (R2b) to bend.
"""

from __future__ import annotations

import re

import numpy as np

from ..fields import features as F
from ..fields.model import FieldModel
from . import spec as S

SIDES = ((".L", ".R"), ("_L", "_R"), (".l", ".r"), ("_l", "_r"), ("Left", "Right"), ("left", "right"))
SPLIT = 0.8  # a part with less than this share of its volume nearest one bone spans bones (soft weights: R2b)
BONE_KINDS = ("ball", "hinge", "fixed")


# -- the middle of the volume ---------------------------------------------------------------------------------
def _dist(f: FieldModel, p) -> np.ndarray:
    return np.asarray(f.distance(np.atleast_2d(np.asarray(p, np.float64))), np.float64)


def _grad(f: FieldModel, p: np.ndarray, h: float) -> np.ndarray:
    k = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float64)
    d = _dist(f, p[None] + h * k)
    g = (d[:, None] * k).sum(0)
    return g / max(float(np.linalg.norm(g)), 1e-12)


def surface_hit(f: FieldModel, origin, direction, far: float | None = None) -> float | None:
    """Distance along the ray to the field's surface (sphere tracing), or None for a miss."""
    o = np.asarray(origin, np.float64)
    u = np.asarray(direction, np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    lo, hi = f.bounds()
    size = float(np.linalg.norm(np.subtract(hi, lo)))
    far = far or (float(np.linalg.norm(o - 0.5 * (np.asarray(lo) + np.asarray(hi)))) + 2 * size)
    eps = 1e-5 * max(size, 1e-3)
    t = 0.0
    for _ in range(400):
        d = float(_dist(f, o + t * u)[0])
        if d < eps:
            return t
        t += max(d, eps)
        if t > far:
            return None
    return None


def medial(f: FieldModel, origin, direction, ridge: bool = True) -> dict | None:
    """The point in the middle of the volume behind a click: ``{"point", "depth", "entry", "exit"}`` (depth =
    how far the point is from the surface, m), or None when the ray misses."""
    o = np.asarray(origin, np.float64)
    u = np.asarray(direction, np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    t0 = surface_hit(f, o, u)
    if t0 is None:
        return None
    lo, hi = f.bounds()
    size = float(np.linalg.norm(np.subtract(hi, lo)))
    step = max(size / 400.0, 1e-5)
    a = o + t0 * u
    # march through the solid to where the ray leaves it (the far wall)
    t = t0 + step
    inside = None
    for _ in range(4000):
        d = float(_dist(f, o + t * u)[0])
        if d > 0:
            break
        inside = t
        t += max(step, -d * 0.9)
    if inside is None:  # a grazing hit: the point on the surface itself
        return {"point": [float(x) for x in a], "depth": 0.0, "entry": [float(x) for x in a],
                "exit": [float(x) for x in a]}  # fmt: skip
    lo_t, hi_t = inside, t  # refine the exit by bisection
    for _ in range(30):
        m = 0.5 * (lo_t + hi_t)
        if float(_dist(f, o + m * u)[0]) > 0:
            hi_t = m
        else:
            lo_t = m
    b = o + lo_t * u
    p = 0.5 * (a + b)
    if ridge:
        p = climb(f, p, step)
    return {"point": [float(x) for x in p], "depth": float(-_dist(f, p)[0]), "entry": [float(x) for x in a],
            "exit": [float(x) for x in b]}  # fmt: skip


def climb(f: FieldModel, p: np.ndarray, h: float, iters: int = 60) -> np.ndarray:
    """Walk ``p`` up the depth (minus the distance) to its ridge: the medial line of a limb. Along a limb the
    distance barely changes, so the walk moves across it, not along it."""
    p = np.asarray(p, np.float64).copy()
    d = float(_dist(f, p)[0])
    if d >= 0:
        return p
    s = max(-d * 0.25, h)
    for _ in range(iters):
        g = _grad(f, p, max(h * 0.5, 1e-6))
        q = p - s * g
        dq = float(_dist(f, q)[0])
        if dq < d - 1e-12:
            p, d = q, dq
        else:
            s *= 0.5
            if s < h * 0.05:
                break
    return p


def resample(points, count: int) -> list[list[float]]:
    """``count + 1`` points evenly along a polyline (a stroke cut into ``count`` bones of even length)."""
    P = np.asarray(points, np.float64)
    if len(P) < 2:
        raise S.RigError("a chain needs at least two points along the limb")
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    P = P[keep]
    if len(P) < 2:
        raise S.RigError("the stroke does not move: drag along the limb")
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    want = np.linspace(0.0, s[-1], int(count) + 1)
    return [[float(np.interp(w, s, P[:, i])) for i in range(3)] for w in want]


def smooth(points, passes: int = 2) -> np.ndarray:
    """A stroke's medial points with the wobble of the hand taken out (ends kept)."""
    P = np.asarray(points, np.float64).copy()
    for _ in range(passes):
        if len(P) < 3:
            break
        P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
    return P


def part_run(f: FieldModel, P: np.ndarray, parts: list[str], n: int = 240) -> list[list[float]] | None:
    """The joints of a run that goes through several of ``parts``: one bone for each, a joint where the run crosses from one
    part to the next, and the ends at the outer sides of the first and the last. None when it stays in one part."""
    r = f.recipe()
    Q = np.asarray(resample(P, n))
    on = [p for p in parts if F.placement(r, p)[0] > 0]
    if len(on) < 2:
        return None
    D = np.stack([r.evaluate(Q - F.placement(r, p)[1], p)[0] for p in on])
    D[~np.any(D < 0, axis=1)] = np.inf  # beside the run, not on it
    near = np.argmin(D, axis=0)
    first: dict[int, int] = {}
    for i, p in enumerate(near):
        first.setdefault(int(p), i)
    keep = [p for p in first if np.isfinite(D[p]).any() and (near == p).mean() > 0.04]
    if not 2 <= len(keep) <= 64:
        return None

    def end(at: np.ndarray, way: np.ndarray, part: int) -> np.ndarray:
        """From a point inside ``part`` out to its side."""
        size = float(np.max(np.subtract(*f.bounds()[::-1])))
        far = at + np.linspace(0.0, size, 400)[:, None] * way / max(float(np.linalg.norm(way)), 1e-12)
        out = np.flatnonzero(r.evaluate(far - F.placement(r, on[part])[1], on[part])[0] >= 0)
        return far[out[0]] if len(out) else at

    mids = [0.5 * (Q[first[p] - 1] + Q[first[p]]) for p in keep[1:]]
    first_end, last_end = end(Q[0], Q[0] - mids[0], keep[0]), end(Q[-1], Q[-1] - mids[-1], keep[-1])

    def barely(at: np.ndarray, joint: np.ndarray, side: np.ndarray) -> bool:
        """The run only pokes into this part (a hand, when the drag stopped at the wrist)."""
        return float(np.linalg.norm(at - joint)) < 0.35 * float(np.linalg.norm(side - joint))

    pts = [*([] if barely(Q[0], mids[0], first_end) else [first_end]), *mids, *([] if barely(Q[-1], mids[-1], last_end) else [last_end])]
    if len(pts) < 3:
        return None
    if min(np.linalg.norm(np.diff(pts, axis=0), axis=1)) < 1e-6:
        return None
    return [[float(v) for v in p] for p in pts]


def stroke(f: FieldModel, rays, count: int | None = None, bone_length: float | None = None,
           parts: list[str] | None = None) -> list[list[float]]:  # fmt: skip
    """A chain's joint positions from a stroke along a limb: each ray (``[origin, direction]``, the mouse path
    cast into the view) gives a medial point, the run is smoothed and cut into ``count`` bones (or bones about
    ``bone_length`` long; default: one per about three limb widths, 2 to 12).
    With ``parts`` and no count, a run through several of them gets one bone for each (:func:`part_run`)."""
    pts, depth = [], []
    for o, d in rays:
        m = medial(f, o, d)
        if m is not None:
            pts.append(m["point"])
            depth.append(m["depth"])
    if len(pts) < 2:
        raise S.RigError("the stroke missed the model: drag along a limb, on its surface")
    P = smooth(pts)
    if parts and count is None and (run := part_run(f, P, parts)):
        return run
    length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    if count is None:
        if bone_length is None:
            bone_length = max(6.0 * float(np.median(depth)), 1e-3)
        count = int(np.clip(round(length / bone_length), 2, 12))
    return resample(P, int(count))


# -- mirror -------------------------------------------------------------------------------------------------
def side_of(name: str) -> tuple[str, str] | None:
    """(this side's suffix, the other side's) when ``name`` ends in a side (``.L``, ``_R``, ``Left`` ...)."""
    for a, b in SIDES:
        for x, y in ((a, b), (b, a)):
            if name.endswith(x):
                return x, y
    return None


def mirror_name(name: str) -> str | None:
    """``arm.L`` -> ``arm.R``, also with the side inside the name (``arm.L.2.ik`` -> ``arm.R.2.ik``,
    ``bot_hand_L`` -> ``bot_hand_R``); None when the name has no side."""
    s = side_of(name)
    if s is not None:
        return name[: -len(s[0])] + s[1]
    m = list(re.finditer(r"(?<=[._])([LRlr])(?=[._])", name))
    if m:
        x = m[-1]
        other = {"L": "R", "R": "L", "l": "r", "r": "l"}[x.group(1)]
        return name[: x.start()] + other + name[x.end() :]
    return None


def side_name(base: str, x: float, eps: float = 1e-4) -> str:
    """``base`` with the side its head is on (+x: ``.L``, -x: ``.R``, on the middle: as it is)."""
    if side_of(base) is not None or abs(x) <= eps:
        return base
    return base + (".L" if x > 0 else ".R")


def mirror_point(p) -> list[float]:
    return [-float(p[0]), float(p[1]), float(p[2])]


def symmetric(f: FieldModel, samples: int = 600, tol: float = 0.01) -> bool:
    """Is the model the same either side of x = 0 (within ``tol`` of its size)? Mirror is on by default then."""
    lo, hi = (np.asarray(v, np.float64) for v in f.bounds())
    size = float(np.max(hi - lo))
    if size <= 0 or not (lo[0] < 0 < hi[0]):
        return False
    m = max(abs(lo[0]), abs(hi[0]))
    lo2, hi2 = lo.copy(), hi.copy()
    lo2[0], hi2[0] = -m, m
    rng = np.random.default_rng(7)
    p = lo2 + rng.random((samples, 3)) * (hi2 - lo2)
    q = p * np.array([-1.0, 1.0, 1.0])
    d1, d2 = _dist(f, p), _dist(f, q)
    near = (np.abs(d1) < 0.1 * size) | (np.abs(d2) < 0.1 * size)
    if not np.any(near):
        return False
    return float(np.max(np.abs(d1[near] - d2[near]))) <= tol * size


# -- building bones into a rig ---------------------------------------------------------------------------------
def hinge_axis(head, tail) -> list[float]:
    """A hinge's default axis: across the bone, level (an elbow or a knee bends in the bone's upright plane)."""
    u = np.subtract(tail, head)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    a = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(u, [0.0, 1.0, 0.0])
    a = a / np.linalg.norm(a)
    i = int(np.argmax(np.abs(a) > 1e-9))
    if a[i] < 0:  # R1's convention: the first nonzero component positive
        a = -a
    return [float(x) for x in a]


def add_bone(rig: dict, name: str, head, tail, parent: str = S.WORLD, kind: str = "ball",
             limits: list | None = None, axis: list | None = None) -> dict:  # fmt: skip
    """Add bone ``name`` (a body with a ``bone`` and its joint, id = name) to ``rig`` in place; answers the joint.
    The bone keeps any parts its body already held."""
    if kind not in BONE_KINDS:
        raise S.RigError(f"a bone turns as one of {', '.join(BONE_KINDS)}")
    if parent != S.WORLD and parent not in rig["bodies"]:
        raise S.RigError(f"no parent bone {parent!r}")
    body = rig["bodies"].setdefault(name, {"parts": []})
    body["bone"] = {"head": [float(x) for x in head], "tail": [float(x) for x in tail]}
    rig["joints"] = [j for j in rig["joints"] if not (j["kind"] in S.TREE and j.get("child") == name)]
    if any(j["id"] == name for j in rig["joints"]):
        raise S.RigError(f"there is already a joint called {name!r}: name the bone something else")
    j: dict = {"id": name, "kind": kind, "parent": parent, "child": name, "anchor": body["bone"]["head"]}
    if kind == "hinge":
        j["axis"] = axis or hinge_axis(head, tail)
    if limits is not None:
        j["limits"] = limits
    elif kind == "ball":
        j["limits"] = [-180.0, 180.0]  # free: set limits per bone once it is posed
    elif kind == "hinge":
        j["limits"] = [-150.0, 150.0]
    rig["joints"].append(j)
    return j


def unique(rig: dict, base: str) -> str:
    taken = set(rig["bodies"]) | {j["id"] for j in rig["joints"]}
    if base not in taken:
        return base
    k = 2
    while f"{base}{k}" in taken:
        k += 1
    return f"{base}{k}"


def add_chain(rig: dict, base: str, points, parent: str = S.WORLD, kind: str = "ball") -> list[str]:
    """Bones ``base.1 .. base.n`` through ``points`` (n + 1 of them), each hanging on the one before; the first
    on ``parent``. Names keep a side suffix at the end of the base (``tail.L`` -> ``tail.L.1``)."""
    if len(points) < 2:
        raise S.RigError("a chain needs at least two points")
    names = []
    up = parent
    for i in range(len(points) - 1):
        n = unique(rig, f"{base}.{i + 1}")
        add_bone(rig, n, points[i], points[i + 1], up, kind)
        names.append(n)
        up = n
    return names


def add_ik(rig: dict, bones: list[str], pole: dict | None = None, name: str | None = None) -> dict:
    """An IK chain over ``bones`` (root first): its end is the last bone's tail, its target starts there."""
    if not bones:
        raise S.RigError("an IK chain needs bones")
    last = rig["bodies"].get(bones[-1], {}).get("bone")
    if last is None:
        raise S.RigError(f"{bones[-1]!r} is not a bone")
    chain = []
    for b in bones:
        j = next((x for x in rig["joints"] if x["kind"] in S.TREE and x.get("child") == b), None)
        if j is None or j["kind"] == "fixed":
            raise S.RigError(f"bone {b} has no joint that turns")
        chain.append(j["id"])
    jid = unique(rig, name or f"{bones[-1]}.ik")
    j = {"id": jid, "kind": "ik", "end": {"body": bones[-1], "point": list(last["tail"])}, "chain": chain}
    if pole is None and len(bones) >= 2:
        pole = default_pole(rig, bones)
    if pole is not None:
        j["pole"] = pole
    rig["joints"].append(j)
    return j


def default_pole(rig: dict, bones: list[str]) -> dict:
    """Where a new IK chain's middle joint bends towards, so it never flips or twists: the way it already bends at
    rest; for a straight chain, forward (-y) when it hangs or stands (a knee), back (+y) when it lies level (an
    elbow in a T pose). A chain along y bends up. The pole sits a chain length off the middle joint."""
    bs = [rig["bodies"][b]["bone"] for b in bones]
    root = np.asarray(bs[0]["head"], np.float64)
    end = np.asarray(bs[-1]["tail"], np.float64)
    knee = np.asarray(bs[1]["head"], np.float64)
    a = end - root
    L = float(np.linalg.norm(a))
    a = a / max(L, 1e-12)
    k = (knee - root) - float((knee - root) @ a) * a
    if float(np.linalg.norm(k)) > 1e-3 * L:
        d = k / np.linalg.norm(k)
    else:
        if abs(a[1]) > 0.8:
            d = np.array([0.0, 0.0, 1.0])
        else:
            d = np.array([0.0, -1.0, 0.0]) if abs(a[2]) >= abs(a[0]) else np.array([0.0, 1.0, 0.0])
        d = d - float(d @ a) * a
        d = d / np.linalg.norm(d)
    j = next((x for x in rig["joints"] if x["kind"] == "hinge" and x.get("child") == bones[1]), None)
    if j is not None:  # a hinge knee bends only across its axis: keep the pole in that plane
        u = np.asarray(j["axis"], np.float64)
        u = u / np.linalg.norm(u)
        dd = d - float(d @ u) * u
        if float(np.linalg.norm(dd)) < 1e-6:
            dd = np.cross(u, a)
        d = dd / np.linalg.norm(dd)
    return {"body": S.WORLD, "point": [float(x) for x in knee + L * d]}


def chain_up(rig: dict, bone: str, limit: int = 8) -> list[str]:
    """The run of bones from ``bone`` up to where its line branches (or ``limit`` bones), root first: what Shift+I
    puts an IK chain on."""
    parent = {j["child"]: j.get("parent", S.WORLD) for j in rig["joints"] if j["kind"] in S.TREE}
    kids: dict[str, int] = {}
    for c, p in parent.items():
        kids[p] = kids.get(p, 0) + 1
    out = [bone]
    cur = bone
    while len(out) < limit:
        p = parent.get(cur, S.WORLD)
        if p == S.WORLD or "bone" not in rig["bodies"].get(p, {}) or kids.get(p, 0) > 1:
            break
        out.append(p)
        cur = p
    if len(out) == 1:  # a lone bone under a branch: take its parent too, so the chain can bend
        p = parent.get(bone, S.WORLD)
        if p != S.WORLD and "bone" in rig["bodies"].get(p, {}):
            out.append(p)
    return out[::-1]


def mirror_bones(rig: dict, names: list[str], parts: set[str] | None = None) -> list[str]:
    """Copy bones ``names`` (with a side) to the other side of x = 0 in place, with their joints, limits and parts
    (a part's mirror by name, when ``parts``, the field's parts, has it). Bones already there are updated. An IK
    chain ending on a mirrored bone is mirrored when every joint it turns has its own mirror. Answers the new
    names."""
    made = []
    plan = []
    for b in names:
        m = mirror_name(b)
        if m is None or "bone" not in rig["bodies"].get(b, {}):
            continue
        plan.append((b, m))
    order = {b: i for i, b in enumerate(_tree_order(rig))}
    plan.sort(key=lambda bm: order.get(bm[0], 0))
    for b, m in plan:
        bone = rig["bodies"][b]["bone"]
        j = next(x for x in rig["joints"] if x["kind"] in S.TREE and x.get("child") == b)
        p = j.get("parent", S.WORLD)
        mp = mirror_name(p) if p != S.WORLD else None
        mp = mp if mp and mp in rig["bodies"] else p
        axis = None
        if j.get("axis") is not None:  # a reflection flips the turn: axis (x, -y, -z) keeps the angles and limits
            axis = [float(j["axis"][0]), -float(j["axis"][1]), -float(j["axis"][2])]
        lim = j.get("limits")
        nj = add_bone(rig, m, mirror_point(bone["head"]), mirror_point(bone["tail"]), mp, j["kind"],
                      list(lim) if lim is not None else None, axis)  # fmt: skip
        for k in ("motor", "break"):
            if k in j:
                nj[k] = dict(j[k])
        made.append(m)
    # parts: each part of a mirrored bone binds its mirror by name, when the field has one (arm_L -> arm_R)
    owner = S.owner_of(rig)
    for b, m in plan:
        for part in rig["bodies"][b]["parts"]:
            mpart = mirror_name(part)
            if mpart and (parts is None or mpart in parts) and mpart not in rig["bodies"][m]["parts"]:
                o = owner.get(mpart)
                if o is not None and o != m:
                    rig["bodies"][o]["parts"] = [x for x in rig["bodies"][o]["parts"] if x != mpart]
                rig["bodies"][m]["parts"].append(mpart)
    # IK chains: one ending on a mirrored bone gets its mirror
    for j in [x for x in rig["joints"] if x["kind"] == "ik"]:
        end = j["end"].get("body")
        if end not in dict(plan):
            continue
        mb = mirror_name(end)
        mid = mirror_name(j["id"]) or f"{j['id']}.mirror"
        chain = [mirror_name(c) for c in j["chain"]]
        ids = {x["id"] for x in rig["joints"]}
        if any(c is None or c not in ids or c in j["chain"] for c in chain):
            continue  # part of the limb has no other side yet: mirror the whole chain to get its IK
        if mid in ids:
            rig["joints"] = [x for x in rig["joints"] if x["id"] != mid]
        nj = {"id": mid, "kind": "ik", "end": {"body": mb, "point": mirror_point(j["end"]["point"])}, "chain": chain}
        if j.get("pole") is not None:
            pb = j["pole"].get("body", S.WORLD)
            nj["pole"] = {"body": (mirror_name(pb) or pb) if pb != S.WORLD else S.WORLD,
                          "point": mirror_point(j["pole"]["point"])}  # fmt: skip
        if j.get("fk"):
            nj["fk"] = True
        rig["joints"].append(nj)
    return made


def _tree_order(rig: dict) -> list[str]:
    parent = {j["child"]: j.get("parent", S.WORLD) for j in rig["joints"] if j["kind"] in S.TREE}

    def depth(b, seen=()):
        p = parent.get(b, S.WORLD)
        return 0 if p == S.WORLD or b in seen else 1 + depth(p, (*seen, b))

    return sorted(rig["bodies"], key=lambda b: (depth(b), b))


def remove_bone(rig: dict, name: str) -> set[str]:
    """Take bone ``name`` out of ``rig`` in place: its children hang on its parent, its parts go to the world, and
    the IK chains through it go. Answers the joint ids removed."""
    if name not in rig["bodies"]:
        raise S.RigError(f"no bone {name!r}")
    j = next((x for x in rig["joints"] if x["kind"] in S.TREE and x.get("child") == name), None)
    up = j.get("parent", S.WORLD) if j else S.WORLD
    gone = {j["id"]} if j else set()
    for x in rig["joints"]:
        if x["kind"] in S.TREE and x.get("parent") == name:
            x["parent"] = up
    gone |= {x["id"] for x in rig["joints"] if x["kind"] == "ik" and (x["end"].get("body") == name
                                                                        or gone & set(x["chain"]))}  # fmt: skip
    for x in rig["joints"]:
        for k in ("pole", "target"):
            if isinstance(x.get(k), dict) and x[k].get("body") == name:
                x[k] = {"body": S.WORLD, "point": x[k]["point"]}
    from .commands import _bodies_of, _cascade

    gone |= {x["id"] for x in rig["joints"] if name in _bodies_of(x)}  # pins, aims, rams on it (children re-hung)
    gone = _cascade(rig, gone)
    rig["joints"] = [x for x in rig["joints"] if x["id"] not in gone]
    rig["bodies"].pop(name)
    sk = rig.get("skin")
    if sk:  # its weight strokes and lock go with it (a transfer's column for it is ignored)
        if "strokes" in sk:
            sk["strokes"] = [x for x in sk["strokes"] if x.get("bone") != name]
        if "locks" in sk:
            sk["locks"] = [x for x in sk["locks"] if x != name]
    return gone


# -- hard bind -------------------------------------------------------------------------------------------------
def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-18), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def part_samples(f: FieldModel, part: str, n: int = 14) -> np.ndarray:
    """Points inside owner shape ``part`` (rest frame, where the shape itself is solid), at most n³."""
    r = f.recipe()
    pol, off = F.placement(r, part)
    a, b = r._node_bounds(part)
    lo, hi = np.asarray(a, np.float64) + off, np.asarray(b, np.float64) + off
    size = np.maximum(hi - lo, 1e-6)
    axes = [np.linspace(lo[i] + size[i] / (2 * n), hi[i] - size[i] / (2 * n), n) for i in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    d = r.evaluate(g - off, part)[0]
    pts = g[d < 0]
    if len(pts) == 0:
        pts = g[np.argmin(d)][None]
    return pts


def bindable_parts(f: FieldModel) -> list[str]:
    """The owner shapes a rig can move (Edit mode Parts), adding and cutting."""
    r = f.recipe()
    out = []
    for s in r.shape_ids():
        n = r.nodes[s]
        if s.endswith(":bounds") or "/" in s or n["kind"] in ("halfspace", "edge", "profile", "polyline", "lattice"):
            continue
        try:
            F.placement(r, s)
        except F.FeatureError:
            continue
        out.append(s)
    return out


def free_parts(f: FieldModel, rig: dict) -> list[str]:
    """The parts that nothing moves yet: in no body and no soft skin, or in a body left without a joint and a bone."""
    hung = {j["child"] for j in rig["joints"] if j["kind"] in S.TREE}
    owner = {p: b for p, b in S.owner_of(rig).items() if b in hung or rig["bodies"][b].get("bone")}
    held = set((rig.get("skin") or {}).get("parts", []))
    return [p for p in bindable_parts(f) if p not in owner and p not in held]


def parts_through(f: FieldModel, rig: dict, bones: list[str], n: int = 24) -> list[str]:
    """The parts no body holds yet that one of ``bones`` runs through."""
    r, bs = f.recipe(), S.bones(rig)
    s = np.linspace(0.02, 0.98, n)[:, None]
    lines = np.concatenate([np.asarray(bs[b]["head"], float) * (1 - s) + np.asarray(bs[b]["tail"], float) * s for b in bones])
    return [p for p in free_parts(f, rig) if F.placement(r, p)[0] > 0 and np.any(r.evaluate(lines - F.placement(r, p)[1], p)[0] < 0)]


def touching(f: FieldModel, rig: dict, at, child: str) -> str:
    """The body that a joint of ``child`` at ``at`` hangs on: the one whose part is right there; the world when that part is
    in no body, or nothing is near."""
    r, owner = f.recipe(), S.owner_of(rig)
    lo, hi = f.bounds()
    best, near = S.WORLD, 0.05 * float(np.max(np.subtract(hi, lo)))
    p = np.asarray(at, np.float64)[None]
    for part in bindable_parts(f):
        pol, off = F.placement(r, part)
        if pol > 0 and owner.get(part) != child:
            d = float(r.evaluate(p - off, part)[0][0])
            if d < near - 1e-9:
                best, near = owner.get(part, S.WORLD), d
    return best


def above(rig: dict, body: str) -> set[str]:
    """The bodies that ``body`` hangs on, up to the world, itself included."""
    up = {j["child"]: j.get("parent", S.WORLD) for j in rig["joints"] if j["kind"] in S.TREE}
    out: set[str] = set()
    while body and body != S.WORLD and body not in out:
        out.add(body)
        body = up.get(body, S.WORLD)
    return out


def auto_bind(f: FieldModel, rig: dict, parts: list[str] | None = None, bones_only: list[str] | None = None,
              replace: bool = False) -> dict[str, dict]:  # fmt: skip
    """Bind parts to the bone nearest most of their volume, in place. ``parts``: these (default: every part no
    body holds, or every part with ``replace``; never soft parts); ``bones_only``: choose among these bones. Answers ``{part:
    {"bone", "share"}}``; a share under 0.8 means the part spans bones (it rides the one with most, rigidly)."""
    bs = S.bones(rig)
    if bones_only:
        bs = {b: v for b, v in bs.items() if b in bones_only}
    if not bs:
        raise S.RigError("no bones to bind to: lay bones first (E in Rig mode, or rig_bone)")
    names = list(bs)
    A = np.asarray([bs[b]["head"] for b in names], np.float64)
    B = np.asarray([bs[b]["tail"] for b in names], np.float64)
    owner = S.owner_of(rig)
    if parts is None:  # soft parts follow their weights, not one bone: make them hard first to bind them
        soft = set((rig.get("skin") or {}).get("parts", []))
        parts = [p for p in bindable_parts(f) if p not in soft and (replace or p not in owner)]
    out: dict[str, dict] = {}
    for part in parts:
        pts = part_samples(f, part)
        D = np.stack([_seg_dist(pts, A[i], B[i]) for i in range(len(names))], axis=1)
        near = np.argmin(D, axis=1)
        votes = np.bincount(near, minlength=len(names))
        i = int(np.argmax(votes))
        bone = names[i]
        out[part] = {"bone": bone, "share": round(float(votes[i]) / max(len(pts), 1), 3)}
        o = owner.get(part)
        if o is not None and o != bone:
            rig["bodies"][o]["parts"] = [x for x in rig["bodies"][o]["parts"] if x != part]
        if part not in rig["bodies"][bone]["parts"]:
            rig["bodies"][bone]["parts"].append(part)
        owner[part] = bone
    return out
