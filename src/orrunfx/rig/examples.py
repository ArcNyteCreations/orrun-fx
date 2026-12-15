# SPDX-License-Identifier: GPL-3.0-or-later
"""Example rigs: an excavator arm (R1's exit test, and the scene Rig mode's docs are shot on).

``excavator(engine)`` models the machine as field shapes (base, turret on a slew ring, boom, stick, bucket with a
pocket cut in it, the bucket's rocker and link, three hydraulic rams), wires them into one field, rigs it (seven
hinges, three pistons, a pin closing the bucket linkage, the slew pinion's gear pair) and keys a dig cycle.
"""

from __future__ import annotations

import json

import numpy as np

from . import solve as K

FOOT = np.array([0.7, 0.0, 1.35])  # boom foot pin
TIP = np.array([3.0, 0.0, 2.6])  # boom tip = stick pin
BUCKET = np.array([3.5, 0.0, 1.0])  # bucket pin
Y = np.array([0.0, -1.0, 0.0])  # hinge axis: positive turns up / away
DIG = 96  # frames in the dig cycle


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def _bar(a, b, w: float, h: float, extra: float = 0.0, back: float = 0.0) -> dict:
    """A box from a to b (plus ``extra`` past each end, ``back`` more behind a), w wide in y, h thick."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = _unit(b - a)
    L = float(np.linalg.norm(b - a)) + 2 * extra + back
    c = 0.5 * (a + b) - 0.5 * back * d
    th = np.degrees(np.arctan2(-d[2], d[0]))
    return {"size": [L, w, h], "center": [float(x) for x in c], "rotation": [0.0, float(th), 0.0]}


def _rod(a, b, r: float, frac: float) -> dict:
    """A cylinder from a towards b, ``frac`` of the way."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = b - a
    L = float(np.linalg.norm(d)) * frac
    R = K.min_rot(np.array([0.0, 0.0, 1.0]), d)
    c = a + _unit(d) * L / 2
    return {"radius": r, "height": L, "center": [float(x) for x in c], "rotation": K.to_euler(R)}


def _pin(p, r: float = 0.07, length: float = 0.42) -> dict:
    return {"radius": r, "height": length, "center": [float(x) for x in p], "rotation": [90.0, 0.0, 0.0]}


def geometry() -> dict:
    """Named points of the machine at rest."""
    bd = _unit(TIP - FOOT)
    bn = np.array([-bd[2], 0.0, bd[0]])  # boom's up side
    sd = _unit(BUCKET - TIP)
    nf = np.array([-sd[2], 0.0, sd[0]])  # stick's front side (towards the bucket's mouth)
    if nf[0] < 0:
        nf = -nf
    h1 = BUCKET - 0.42 * sd
    rk = h1 + 0.3 * nf
    pb = BUCKET + np.array([0.3, 0.0, 0.06])
    return {"bd": bd, "bn": bn, "sd": sd, "nf": nf, "H1": h1, "R": rk, "Pb": pb,
            "A1": np.array([1.0, 0.0, 1.12]), "B1": FOOT + 1.35 * bd - 0.26 * bn,
            "A2": FOOT + 1.0 * bd + 0.3 * bn, "B2": TIP - 0.42 * sd,
            "A3": TIP + 0.22 * sd + 0.22 * nf, "B3": rk}  # fmt: skip


SHAPES_DOC = "base, slew ring, turret, pinion, boom, stick, bucket (with its pocket), rocker, link, rams"


def excavator(e, name: str = "exc") -> dict:
    """Model, rig and key the excavator arm in engine ``e``. Answers the node names."""
    g = geometry()
    P = g
    box = {
        f"{name}_base": {"size": [2.4, 2.2, 0.6], "center": [0, 0, 0.3]},
        f"{name}_turret": {"size": [1.8, 1.6, 0.6], "center": [0, 0, 1.02]},
        f"{name}_boom": _bar(FOOT, TIP, 0.3, 0.34, 0.12),
        f"{name}_stick": _bar(TIP, BUCKET, 0.26, 0.26, 0.08, back=0.5),
        f"{name}_bucket": {
            "size": [0.72, 0.56, 0.52],
            "center": [float(BUCKET[0] + 0.26), 0.0, float(BUCKET[2] - 0.16)],
        },
        f"{name}_pocket": {
            "size": [0.6, 0.46, 0.44],
            "center": [float(BUCKET[0] + 0.34), 0.0, float(BUCKET[2] - 0.08)],
        },
        f"{name}_rocker": _bar(P["H1"], P["R"], 0.34, 0.1, 0.05),
        f"{name}_link": _bar(P["R"], P["Pb"], 0.38, 0.08, 0.05),
    }
    cyl = {
        f"{name}_ring": {"radius": 0.75, "height": 0.12, "center": [0, 0, 0.66]},
        f"{name}_pinion": {"radius": 0.15, "height": 0.12, "center": [0.9, 0, 0.66]},
        f"{name}_foot_pin": _pin(FOOT),
        f"{name}_tip_pin": _pin(TIP, 0.06, 0.36),
        f"{name}_bucket_pin": _pin(BUCKET, 0.05, 0.62),
        f"{name}_boom_barrel": _rod(P["A1"], P["B1"], 0.085, 0.6),
        f"{name}_boom_rod": _rod(P["B1"], P["A1"], 0.045, 0.62),
        f"{name}_stick_barrel": _rod(P["A2"], P["B2"], 0.08, 0.6),
        f"{name}_stick_rod": _rod(P["B2"], P["A2"], 0.042, 0.62),
        f"{name}_bucket_barrel": _rod(P["A3"], P["B3"], 0.07, 0.6),
        f"{name}_bucket_rod": _rod(P["B3"], P["A3"], 0.038, 0.62),
    }
    for k, p in box.items():
        e.create_node("field_box", k, p)
    for k, p in cyl.items():
        e.create_node("field_cylinder", k, p)
    body = f"{name}_body"
    e.create_node("field_boolean", body, {"mode": "union"})
    first, rest = f"{name}_base", [k for k in [*box, *cyl] if k not in (f"{name}_base", f"{name}_pocket")]
    e.connect(first, "field", body, "a")
    for k in rest:
        e.connect(k, "field", body, "b")
    model = f"{name}_model"
    e.create_node("field_boolean", model, {"mode": "subtract"})
    e.connect(body, "field", model, "a")
    e.connect(f"{name}_pocket", "field", model, "b")
    rig_node, pose_node = f"{name}_rig", f"{name}_pose"
    e.create_node("rig", rig_node, {"rig": json.dumps(rig(name))})
    e.connect(model, "field", rig_node, "field")
    e.create_node("rig_pose", pose_node, {"channels": json.dumps(dig_cycle(name))})
    e.connect(rig_node, "field", pose_node, "field")
    e.set_node_flag(pose_node, "display")
    return {"model": model, "rig": rig_node, "pose": pose_node}


def rig(name: str = "exc") -> dict:
    g = geometry()
    n = name

    def v(p):
        return [float(x) for x in p]

    def b(*parts):
        return {"parts": [f"{n}_{p}" for p in parts]}

    bodies = {
        "turret": b("turret", "ring"), "pinion": b("pinion"), "boom": b("boom", "foot_pin"),
        "stick": b("stick", "tip_pin"), "bucket": b("bucket", "pocket", "bucket_pin"), "rocker": b("rocker"),
        "link": b("link"), "boom_barrel": b("boom_barrel"), "boom_rod": b("boom_rod"),
        "stick_barrel": b("stick_barrel"), "stick_rod": b("stick_rod"), "bucket_barrel": b("bucket_barrel"),
        "bucket_rod": b("bucket_rod"),
    }  # fmt: skip
    y = v(Y)
    joints = [
        {"id": "slew", "kind": "hinge", "parent": "world", "child": "turret", "anchor": [0, 0, 0.66],
         "axis": [0, 0, 1], "limits": [-180, 180]},
        {"id": "pinion", "kind": "hinge", "parent": "world", "child": "pinion", "anchor": [0.9, 0, 0.66],
         "axis": [0, 0, 1], "limits": [-900, 900], "motor": {"limit": 0}},
        {"id": "slew_gear", "kind": "gear", "driver": "pinion", "driven": "slew",
         "driver_shape": f"{n}_pinion", "driven_shape": f"{n}_ring"},
        {"id": "boom", "kind": "hinge", "parent": "turret", "child": "boom", "anchor": v(FOOT), "axis": y,
         "limits": [-35, 50]},
        {"id": "stick", "kind": "hinge", "parent": "boom", "child": "stick", "anchor": v(TIP), "axis": y,
         "limits": [-60, 60]},
        {"id": "rocker", "kind": "hinge", "parent": "stick", "child": "rocker", "anchor": v(g["H1"]), "axis": y,
         "limits": [-160, 160]},
        {"id": "link", "kind": "hinge", "parent": "rocker", "child": "link", "anchor": v(g["R"]), "axis": y,
         "limits": [-170, 170]},
        {"id": "bucket", "kind": "hinge", "parent": "stick", "child": "bucket", "anchor": v(BUCKET), "axis": y,
         "limits": [-150, 100]},
        {"id": "boom_ram", "kind": "piston", "a": {"body": "turret", "point": v(g["A1"])},
         "b": {"body": "boom", "point": v(g["B1"])}, "solves": ["boom"], "barrel": "boom_barrel", "rod": "boom_rod"},
        {"id": "stick_ram", "kind": "piston", "a": {"body": "boom", "point": v(g["A2"])},
         "b": {"body": "stick", "point": v(g["B2"])}, "solves": ["stick"], "barrel": "stick_barrel",
         "rod": "stick_rod"},
        {"id": "bucket_ram", "kind": "piston", "a": {"body": "stick", "point": v(g["A3"])},
         "b": {"body": "rocker", "point": v(g["B3"])}, "solves": ["rocker"], "barrel": "bucket_barrel",
         "rod": "bucket_rod"},
        {"id": "bucket_link", "kind": "pin", "a": {"body": "link", "point": v(g["Pb"])},
         "b": {"body": "bucket", "point": v(g["Pb"])}, "solves": ["link", "bucket"]},
    ]  # fmt: skip
    return {"bodies": bodies, "joints": joints}


def rest_lengths() -> dict[str, float]:
    g = geometry()
    return {"boom_ram": float(np.linalg.norm(g["B1"] - g["A1"])), "stick_ram": float(np.linalg.norm(g["B2"] - g["A2"])),
            "bucket_ram": float(np.linalg.norm(g["B3"] - g["A3"]))}  # fmt: skip


def dig_cycle(name: str = "exc") -> dict:
    """Keys for one dig: swing to the trench, boom down with the stick out, curl the bucket through the cut,
    lift, swing back and dump."""
    L = rest_lengths()

    def keys(pairs):
        return {"keys": [[f, round(val, 5), "smooth"] for f, val in pairs]}

    return {
        "pinion": keys([(1, 0.0), (16, 300.0), (72, 300.0), (88, 0.0)]),
        "boom_ram": keys([(1, L["boom_ram"]), (24, L["boom_ram"] * 0.86), (48, L["boom_ram"] * 0.9),
                          (64, L["boom_ram"] * 1.12), (96, L["boom_ram"])]),
        "stick_ram": keys([(1, L["stick_ram"]), (24, L["stick_ram"] * 0.85), (48, L["stick_ram"] * 1.18),
                           (64, L["stick_ram"] * 1.1), (96, L["stick_ram"])]),
        "bucket_ram": keys([(1, L["bucket_ram"]), (24, L["bucket_ram"] * 0.88), (48, L["bucket_ram"] * 1.2),
                            (80, L["bucket_ram"] * 1.2), (92, L["bucket_ram"] * 0.85), (96, L["bucket_ram"])]),
    }  # fmt: skip


# -- R2a: a hard-surface robot with a segmented tentacle tail -----------------------------------------------------
ROBOT_SEG = 6  # tail segments
ROBOT_GAP = 0.006  # m between neighbouring parts (shoulder to arm, segment to segment): no bind may bridge it


def _capsule(a, b, r: float) -> dict:
    """field_capsule params from end centre a to end centre b (its local z along a -> b)."""
    from . import solve as K

    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = b - a
    L = float(np.linalg.norm(d))
    R = K.min_rot(np.array([0.0, 0.0, 1.0]), d / L)
    return {"length": round(L, 6), "radius": r, "center": [round(float(x), 6) for x in 0.5 * (a + b)],
            "rotation": [round(float(x), 6) for x in K.to_euler(R)]}  # fmt: skip


def robot_points() -> dict:
    """Named points of the robot at rest (m; +x is its left, -y its front, z up)."""
    tail = [np.array([0.0, 0.14, 0.98])]
    for i in range(ROBOT_SEG):  # back and curling up
        th = np.radians(10.0 + 14.0 * i)
        tail.append(tail[-1] + 0.13 * np.array([0.0, np.cos(th), np.sin(th)]))
    return {"shoulder": np.array([0.27, 0.0, 1.42]), "elbow": np.array([0.56, 0.0, 1.42]),
            "wrist": np.array([0.84, 0.0, 1.42]), "hip": np.array([0.12, 0.0, 0.9]),
            "knee": np.array([0.12, 0.0, 0.52]), "ankle": np.array([0.12, 0.0, 0.12]), "tail": tail}  # fmt: skip


def robot(e, name: str = "bot", covers: bool = False) -> dict:
    """Model the robot in engine ``e`` (no rig: R2a rigs it by hand). Answers the model node and its parts.
    Arms, legs and hands come in .L/.R pairs named for mirroring (``bot_upper_arm_L``). ``covers`` (R2b) adds soft
    covers: a rubber boot over each knee and a bellows over the waist (``soft``: their names)."""
    P = robot_points()
    g = ROBOT_GAP
    boxes = {f"{name}_pelvis": {"size": [0.36, 0.22, 0.2], "center": [0, 0, 0.98]},
             f"{name}_chest": {"size": [0.44, 0.26, 0.42], "center": [0, 0, 1.3]}}  # fmt: skip
    caps = {f"{name}_head": _capsule([0, 0, 1.6], [0, 0, 1.72], 0.11)}
    for s, x in (("L", 1.0), ("R", -1.0)):
        m = np.array([x, 1.0, 1.0])
        sh, el, wr = P["shoulder"] * m, P["elbow"] * m, P["wrist"] * m
        hp, kn, an = P["hip"] * m, P["knee"] * m, P["ankle"] * m
        u = np.array([x, 0.0, 0.0])
        caps[f"{name}_upper_arm_{s}"] = _capsule(sh + (0.055 + g) * u, el - (0.05 + g / 2) * u, 0.055)
        caps[f"{name}_forearm_{s}"] = _capsule(el + (0.05 + g / 2) * u, wr - (0.045 + g / 2) * u, 0.045)
        boxes[f"{name}_hand_{s}"] = {
            "size": [0.14, 0.05, 0.1],
            "center": [round(float((wr + (0.07 + g / 2) * u)[0]), 6), 0.0, float(wr[2])],
        }
        dn = np.array([0.0, 0.0, -1.0])
        caps[f"{name}_thigh_{s}"] = _capsule(hp + (0.08 + g + 0.07) * dn, kn - (0.07 + g / 2) * dn, 0.07)
        caps[f"{name}_shin_{s}"] = _capsule(kn + (0.06 + g / 2) * dn, an - (0.06 + g / 2) * dn, 0.06)
        boxes[f"{name}_foot_{s}"] = {
            "size": [0.12, 0.24, 0.07],
            "center": [round(float(an[0]), 6), -0.05, float(an[2] - 0.06 - g - 0.035)],
        }
    t = P["tail"]
    for i in range(ROBOT_SEG):
        r = 0.05 - 0.004 * i
        d = (t[i + 1] - t[i]) / np.linalg.norm(t[i + 1] - t[i])
        a = t[i] + (r + g / 2) * d if i else t[i] + (r + 0.02) * d
        caps[f"{name}_tail{i + 1}"] = _capsule(a, t[i + 1] - (r + g / 2) * d, r)
    soft = []
    if covers:
        for s, x in (("L", 1.0), ("R", -1.0)):
            kn = P["knee"] * np.array([x, 1.0, 1.0])
            caps[f"{name}_boot_{s}"] = _capsule(kn + [0, 0, 0.11], kn - [0, 0, 0.11], 0.085)
            soft.append(f"{name}_boot_{s}")
        caps[f"{name}_bellows"] = _capsule([0, 0, 1.0], [0, 0, 1.16], 0.14)
        soft.append(f"{name}_bellows")
    for k, p in boxes.items():
        e.create_node("field_box", k, p)
    for k, p in caps.items():
        e.create_node("field_capsule", k, p)
    model = f"{name}_model"
    e.create_node("field_boolean", model, {"mode": "union"})
    names = [*boxes, *caps]
    e.connect(names[0], "field", model, "a")
    for k in names[1:]:
        e.connect(k, "field", model, "b")
    e.set_node_flag(model, "display")
    return {"model": model, "parts": names, "soft": soft}


# -- R2b: a soft creature with two tentacles a hair apart ----------------------------------------------------------
CRIT_GAP = 0.006  # m between the two tentacles all the way down: no weight may cross it
CRIT_SEG = 6


def creature_points() -> dict:
    """Bone points of the creature: its body's middle line and each tentacle's (m; +x is its left, z up)."""
    r = 0.05
    out = {"body": [np.array([0.0, 0.0, 0.25]), np.array([0.0, 0.0, 0.55])]}
    for s, x in (("L", 1.0), ("R", -1.0)):
        cx = x * (r + CRIT_GAP / 2)
        out[s] = [np.array([cx, 0.0, 0.3 - 0.12 * i]) for i in range(CRIT_SEG + 1)]
    return out


def creature(e, name: str = "crit") -> dict:
    """A soft creature: a round body and two tentacles hanging side by side, CRIT_GAP apart. Each tentacle is a
    run of overlapping capsules joined smooth; the body joins them sharp. Everything is soft."""
    P = creature_points()
    e.create_node("field_sphere", f"{name}_body", {"radius": 0.22, "center": [0.0, 0.0, 0.4]})
    tents = []
    parts = [f"{name}_body"]
    for s in ("L", "R"):
        pts = P[s]
        segs = []
        for i in range(CRIT_SEG):
            k = f"{name}_tentacle_{s}{i + 1}"
            r = 0.05 - 0.005 * i
            e.create_node("field_capsule", k, _capsule(pts[i], pts[i + 1], r))
            segs.append(k)
        t = f"{name}_tentacle_{s}"
        e.create_node("field_boolean", t, {"mode": "union", "seam": "smooth", "radius": 0.012})
        e.connect(segs[0], "field", t, "a")
        for k in segs[1:]:
            e.connect(k, "field", t, "b")
        tents.append(t)
        parts += segs
    model = f"{name}_model"
    e.create_node("field_boolean", model, {"mode": "union"})
    e.connect(f"{name}_body", "field", model, "a")
    for t in tents:
        e.connect(t, "field", model, "b")
    e.set_node_flag(model, "display")
    return {"model": model, "parts": parts, "soft": parts}
