# SPDX-License-Identifier: GPL-3.0-or-later
"""Reusable rig parts (docs/RIG_MODE.md "Rig parts"): joints saved with their bodies' measures, and fitted to another model.

A saved part keeps no shapes. Every body has its box (at rest), and every joint's place is told from the box of the body it
moves, so on another model it lands on the same spot of the matching shapes, at their size: a wheel set saved from a toy fits a
truck with a longer wheelbase. Springs, motors and breaking points grow as they would on a real thing of that size."""

from __future__ import annotations

import copy
import itertools
import re

import numpy as np

from . import spec as S
from .solve import rot

VERSION = 1
SPAN = {"stiffness": 2.0, "damping": 2.5, "preload": 3.0, "rest": 1.0, "lead": 1.0, "radius": 1.0}  # power of the size
AXES = {"": None, "x": 0, "y": 1, "z": 2}


def boxes(f, rig: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """body -> (low, high) corner of its parts, for the bodies that have any."""
    from ..vehicle.parts import Tree

    tr = Tree(f)
    out = {}
    for b, spec in rig["bodies"].items():
        got = [tr.box(p) for p in spec["parts"] if p in tr.above]
        got = [g for g in got if np.all(np.isfinite(g[0])) and np.all(np.isfinite(g[1]))]
        if got:
            out[b] = (np.min([g[0] for g in got], 0), np.max([g[1] for g in got], 0))
    return out


def _points(j: dict) -> list[dict]:
    return [j[k] for k in ("a", "b", "end", "target", "pole") if isinstance(j.get(k), dict)]


def _bodies(j: dict) -> set[str]:
    out = {j.get(k) for k in ("parent", "child", "body", "barrel", "rod")} | {e.get("body", S.WORLD) for e in _points(j)}
    return {b for b in out if isinstance(b, str)} - {S.WORLD}


READS = re.compile(r"""ch\(\s*(["'])(.*?)\1\s*\)""")  # a joint named in a driver's expression


def _refs(j: dict) -> set[str]:
    read = {m[2] for m in READS.finditer(j["expr"])} if isinstance(j.get("expr"), str) else set()
    return read | {x for x in [*(j.get("solves") or []), *(j.get("chain") or []), j.get("driver"), j.get("driven")] if isinstance(x, str)}


def save(f, rig: dict, bodies: list[str] | None = None) -> dict:
    """The part made of ``bodies`` (none: all) and every joint that only needs them."""
    want = list(rig["bodies"]) if not bodies else list(bodies)
    for b in want:
        if b not in rig["bodies"]:
            raise S.RigError(f"no body {b!r}")
    if "skin" in rig and not bodies:
        raise S.RigError("soft weights belong to one model and can't be saved in a part: name the bodies to save")
    have = set(want)
    joints = [copy.deepcopy(j) for j in rig["joints"] if _bodies(j) and _bodies(j) - {j.get("parent")} <= have]
    while True:  # a coupling needs both its joints
        ids = {j["id"] for j in rig["joints"]} & {j["id"] for j in joints}
        ids |= {j["id"] for j in rig["joints"] if not _bodies(j) and _refs(j) and _refs(j) <= ids}
        keep = {j["id"] for j in rig["joints"] if j["id"] in ids and _refs(j) <= ids}
        if keep == {j["id"] for j in joints}:
            break
        joints = [copy.deepcopy(j) for j in rig["joints"] if j["id"] in keep]
    if not joints:
        raise S.RigError("those bodies have no joints to save")
    mounts = []
    for j in joints:
        if j["kind"] in S.TREE and j.get("parent", S.WORLD) not in have:
            mounts.append(j["id"])  # hung on what it is fitted to
            j["parent"] = S.WORLD
        for k in ("driver_shape", "driven_shape"):  # shapes of the old model: their radii become a ratio
            if k in j:
                if j.get("ratio") is None:
                    from .deform import radius_reader

                    r = radius_reader(f)
                    j["ratio"] = float(r(j["driver_shape"])) / float(r(j["driven_shape"]))
        for k in ("driver_shape", "driven_shape"):
            j.pop(k, None)
        if j.get("shape"):
            from .deform import radius_reader

            j["radius"] = float(radius_reader(f)(j.pop("shape")))
    at = boxes(f, rig)
    if not any(b in at for b in want):
        raise S.RigError("those bodies hold no shapes to measure")
    keep_body = {}
    for b in want:
        spec = {k: copy.deepcopy(v) for k, v in rig["bodies"][b].items() if k != "parts"}
        if b in at:
            spec["box"] = [at[b][0].tolist(), at[b][1].tolist()]
        keep_body[b] = spec
    return {"version": VERSION, "bodies": keep_body, "joints": joints, "mounts": mounts}


def check(part) -> dict:
    if not isinstance(part, dict) or part.get("version") != VERSION or not isinstance(part.get("bodies"), dict):
        raise S.RigError("this rig part is damaged, or from a newer Orrastra")
    S.check({"bodies": {b: {**{k: v for k, v in s.items() if k != "box"}, "parts": []} for b, s in part["bodies"].items()},
             "joints": part["joints"]})  # fmt: skip
    return part


def _mid(b) -> np.ndarray:
    return 0.5 * (np.asarray(b[0], float) + np.asarray(b[1], float))


def _size(b) -> float:
    return float(np.linalg.norm(np.subtract(b[1], b[0])))


def match(part: dict, shapes: dict[str, tuple], mirror: str = "") -> dict[str, list[str]]:
    """body -> the shape of another model that stands where it stood: by name first, else by place in the whole and size."""
    want = {b: s["box"] for b, s in part["bodies"].items() if "box" in s}
    if len(shapes) < len(want):
        raise S.RigError(f"the part has {len(want)} bodies with shapes and there are {len(shapes)} shapes to fit it to")
    named = {b: b for b in want if b in shapes}
    if len(named) == len(want):
        return {b: [k] for b, k in named.items()}
    from scipy.optimize import linear_sum_assignment

    M = np.ones(3)
    if AXES[mirror] is not None:
        M[AXES[mirror]] = -1.0
    names = list(shapes)
    best: tuple[float, dict] | None = None
    A = np.array([_mid(want[b]) for b in want]) * M
    size = np.array([_size(want[b]) for b in want])
    Bs = np.array([_mid(shapes[k]) for k in names])
    big = np.array([_size(shapes[k]) for k in names])
    for quarter in range(4):
        a = A @ rot([0, 0, 1], 90.0 * quarter).T
        a = (a - a.mean(0)) / max(np.linalg.norm(a - a.mean(0)), 1e-9)
        # (other shapes of the model may be no part of it: start from the ones of matching size)
        ratio = big[None, :] / size[:, None]
        for s in np.unique(np.round(ratio.ravel(), 6))[:64]:
            fits = np.abs(np.log(ratio / s))
            pick = linear_sum_assignment(fits)[1]
            for _ in range(8):
                b = Bs[pick]
                spread = max(float(np.linalg.norm(b - b.mean(0))), 1e-9)
                cost = np.linalg.norm(a[:, None] - (Bs[None] - b.mean(0)) / spread, axis=2) + fits
                new = linear_sum_assignment(cost)[1]
                if np.array_equal(new, pick):
                    break
                pick = new
            err = float(cost[np.arange(len(pick)), pick].sum()) + 0.01 * quarter
            if best is None or err < best[0] - 1e-9:
                best = (err, {b: [names[k]] for b, k in zip(want, pick, strict=True)})
    return best[1] if best is not None else {}


def fit(part: dict, target: dict[str, tuple], onto: str = S.WORLD, mirror: str = "") -> dict:
    """The part's bodies and joints on another model. ``target``: body -> (low, high) of the shapes it gets there."""
    if mirror not in AXES:
        raise S.RigError("mirror is x, y or z")
    M = np.eye(3)
    if AXES[mirror] is not None:
        M[AXES[mirror], AXES[mirror]] = -1.0
    bodies = part["bodies"]
    old = {b: s["box"] for b, s in bodies.items() if "box" in s}
    gone = [b for b in old if b not in target]
    if gone:
        raise S.RigError(f"say which shapes are {gone[0]!r}")
    names = list(old)
    # the turn between the two, in quarter turns about the vertical, and the size
    A = np.array([_mid(old[b]) for b in names]) @ M.T
    B = np.array([_mid(target[b]) for b in names])
    a, b = A - A.mean(0), B - B.mean(0)
    scale = {n: _size(target[n]) / max(_size(old[n]), 1e-12) for n in names}
    whole = float(np.median(list(scale.values())))
    turns = [rot([0, 0, 1], 90.0 * q) for q in range(4)]
    half = [np.abs(np.subtract(old[n][1], old[n][0])) for n in names]
    new = [np.abs(np.subtract(target[n][1], target[n][0])) for n in names]
    err = []
    for q, Q in enumerate(turns):
        across = sum(float(np.linalg.norm(np.abs(Q) @ h * scale[n] - w)) for h, w, n in zip(half, new, names, strict=True))
        err.append(float(np.linalg.norm(a @ Q.T * whole - b)) + across + 1e-6 * q * whole)
    Q = np.round(turns[int(np.argmin(err))])
    W = Q @ M

    near: dict[str, str] = {}
    for j in part["joints"]:  # a body without shapes goes by the nearest one that hangs on it, or that it hangs on
        if j["kind"] in S.TREE:
            near.setdefault(j.get("parent", S.WORLD), j["child"])
    up = {j["child"]: j.get("parent", S.WORLD) for j in part["joints"] if j["kind"] in S.TREE}

    def by(body: str) -> str:
        for step in (near, up):
            k, seen = body, set()
            while k not in old and k in step and k not in seen:
                seen.add(k)
                k = step[k]
            if k in old:
                return k
        return names[0]

    def place(p, body: str) -> list[float]:
        n = by(body)
        return (_mid(target[n]) + scale[n] * (W @ (np.asarray(p, float) - _mid(old[n])))).tolist()

    out = {"bodies": {}, "joints": [], "mounts": list(part.get("mounts", []))}
    for n, s in bodies.items():
        spec = {k: copy.deepcopy(v) for k, v in s.items() if k != "box"}
        if "bone" in spec:
            spec["bone"] = {k: place(v, n) if k in ("head", "tail") else v for k, v in spec["bone"].items()}
        out["bodies"][n] = {**spec, "parts": []}
    flip = -1.0 if mirror else 1.0
    for j in part["joints"]:
        j = copy.deepcopy(j)
        k = scale[by(j["child"])] if j["kind"] in S.TREE else whole
        if j["kind"] in S.TREE:
            j["anchor"] = place(j["anchor"], j["child"])
            if j["id"] in part.get("mounts", []):
                j["parent"] = onto
        if "axis" in j:
            turning = j["kind"] in ("hinge", "screw")
            j["axis"] = ((flip if turning else 1.0) * (W @ np.asarray(j["axis"], float))).tolist()
        for e in _points(j):
            e["point"] = place(e["point"], e.get("body", S.WORLD))
        if j.get("limits") and j["kind"] in ("slider", "spring", "piston"):
            j["limits"] = [float(v) * k for v in j["limits"]]
        for key, power in SPAN.items():
            if S._num(j.get(key)):
                j[key] = float(j[key]) * k**power
        if j["kind"] == "screw" and mirror:
            j["lead"] = -float(j.get("lead", 0.0))
        pull, turn = k**3, k**4
        if isinstance(j.get("motor"), dict) and S._num(j["motor"].get("limit")):
            j["motor"]["limit"] = float(j["motor"]["limit"]) * (turn if j["kind"] in S.ANGULAR else pull)
        if isinstance(j.get("break"), dict):
            for key, by_ in (("force", pull), ("torque", turn)):
                if S._num(j["break"].get(key)):
                    j["break"][key] = float(j["break"][key]) * by_
        out["joints"].append(j)
    return out


def join(rig: dict, more: dict) -> dict[str, str]:
    """Adds a fitted part to ``rig``; returns old -> new names of what had to be renamed."""
    body, jid = {}, {}
    taken = set(rig["bodies"]) | {S.WORLD}
    for b in more["bodies"]:
        body[b] = _free(b, taken)
        taken.add(body[b])
    ids = {j["id"] for j in rig["joints"]}
    for j in more["joints"]:
        jid[j["id"]] = _free(j["id"], ids)
        ids.add(jid[j["id"]])
    for b, spec in more["bodies"].items():
        rig["bodies"][body[b]] = spec
    for j in more["joints"]:
        old, j["id"] = j["id"], jid[j["id"]]
        for k in ("child", "body", "barrel", "rod"):
            if j.get(k) in body:
                j[k] = body[j[k]]
        if j.get("parent") in body and old not in more.get("mounts", ()):
            j["parent"] = body[j["parent"]]
        for e in _points(j):
            if e.get("body") in body:
                e["body"] = body[e["body"]]
        for k in ("solves", "chain"):
            if j.get(k):
                j[k] = [jid.get(x, x) for x in j[k]]
        for k in ("driver", "driven"):
            if j.get(k) in jid:
                j[k] = jid[j[k]]
        if isinstance(j.get("expr"), str):
            j["expr"] = READS.sub(lambda m: f"ch({m[1]}{jid.get(m[2], m[2])}{m[1]})", j["expr"])
        rig["joints"].append(j)
    return {**body, **jid}


def _free(name: str, taken: set[str]) -> str:
    return next(n for n in itertools.chain([name], (f"{name}{i}" for i in itertools.count(2))) if n not in taken)


# -- the ready part ------------------------------------------------------------------------------------------------
def wheel_set(f, forward: str = "auto", steering: str = "front", travel: float = 0.0) -> dict:
    """Joints for all the wheels of a model, of any layout: each turns on its axle, hangs on a spring and, where it steers,
    turns about its upright. {"rig": bodies and joints, "steering", "rolling", "springs": the joints of each}."""
    from ..vehicle import model as VM
    from ..vehicle import parts as VP

    wheels = VP.companions(f, [VM.Wheel(k) for k in VP.find_wheels(f)])
    if not wheels:
        raise S.RigError("no wheels found: call the parts wheel or tire")
    try:
        shape, wheels = VP.measure(f, wheels, forward)
    except VM.VehicleError as e:
        raise S.RigError(str(e)) from None
    steer = VM._which(steering, shape.hub, [None] * len(wheels))
    tr = VP.Tree(f)
    F, mid = shape.frame, shape.hub @ shape.frame.T
    rig: dict = {"bodies": {}, "joints": []}
    out: dict = {"rig": rig, "steering": [], "rolling": [], "springs": []}
    leaf = {k: [x for x in tr.under(k) if not VP._children(tr.nodes[x])] for w in wheels for k in (w.part, *w.more)}
    for i, w in enumerate(wheels):
        r = float(shape.radius[i])
        reach = travel or 0.4 * r
        at, name = mid[i].tolist(), w.part.replace("|", "_")
        up = F[:, 2].tolist()
        rig["bodies"][f"{name}_hub"] = {"parts": []}
        rig["joints"].append({"id": f"{name}_spring", "kind": "spring", "parent": S.WORLD, "child": f"{name}_hub", "anchor": at,
                              "axis": up, "limits": [-reach, reach]})  # fmt: skip
        out["springs"].append(f"{name}_spring")
        hang = f"{name}_hub"
        if steer[i]:
            rig["bodies"][f"{name}_upright"] = {"parts": []}
            rig["joints"].append({"id": f"{name}_steer", "kind": "hinge", "parent": hang, "child": f"{name}_upright", "anchor": at,
                                  "axis": up, "limits": [-45.0, 45.0]})  # fmt: skip
            out["steering"].append(f"{name}_steer")
            hang = f"{name}_upright"
        rig["bodies"][name] = {"parts": [x for k in (w.part, *w.more) for x in leaf[k]]}
        rig["joints"].append({"id": f"{name}_roll", "kind": "hinge", "parent": hang, "child": name, "anchor": at,
                              "axis": F[:, 1].tolist()})  # fmt: skip
        out["rolling"].append(f"{name}_roll")
    return out
