# SPDX-License-Identifier: GPL-3.0-or-later
"""Arrangement points: where a flat panel goes on the body before sewing, as in Marvelous Designer.

The body (animated boxes, mesh colliders, characters) is read at its first pose and cut into regions by
horizontal slices: a torso (the wide middle), a neck above it, two legs below it (the slices split in two
around the middle) and two arms (anything beside the torso). Each region is treated as a cylinder around its
axis, and gets named points around it (front, back, sides, at a few heights). Putting a panel on a point
turns it to face out from the body there, centres it on the point and, by default, rolls it around the
region's cylinder, so sewing only has to close short gaps instead of pulling flat cloth round the body.

Conventions: Z up, the body faces -Y. Point names say left and right from the body's own point of view, as a
tailor does: the body's left is +X (the viewer's right when looking at its front).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

GAP = 0.03  # default clearance between body and panel at the start [m]
SLICE = 0.02  # slice height [m]
SPLIT = 0.04  # a gap this wide in a slice separates two parts (between the legs, torso and arm) [m]


@dataclass
class Region:
    name: str
    centre: np.ndarray  # a point on the axis, at the region's top (the end nearest the torso)
    axis: np.ndarray  # unit, pointing up (towards the torso for arms and legs)
    length: float
    radius: float  # of the cylinder around the axis that holds the body part
    half_x: float = 0.0  # torso and neck: half width and half depth of the slice (flat starts use these)
    half_y: float = 0.0


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def box_points(half_extents, position, quat, step: float = 0.01) -> np.ndarray:
    """Points over a box's surface, ``step`` apart."""
    h = np.asarray(half_extents, float)
    pts = []
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        n0, n1 = (max(2, int(math.ceil(2 * h[a] / step)) + 1) for a in others)
        g0, g1 = np.meshgrid(np.linspace(-h[others[0]], h[others[0]], n0),
                             np.linspace(-h[others[1]], h[others[1]], n1), indexing="ij")  # fmt: skip
        for side in (-1.0, 1.0):
            face = np.zeros((g0.size, 3))
            face[:, others[0]], face[:, others[1]], face[:, axis] = g0.ravel(), g1.ravel(), side * h[axis]
            pts.append(face)
    local = np.concatenate(pts)
    return local @ _quat_matrix(quat).T + np.asarray(position, float)


def body_points(scene, sim=None, extra=None) -> tuple[np.ndarray, list[str], list[str]]:
    """Every collider the cloth can rest on, at its first pose: (points (N, 3), names used, warnings).
    ``extra``: {character name: points} already posed (the app passes what its viewport shows)."""
    from ..solvers.animated import sample

    pts, names, warns = [], [], []
    for b in scene.animated_boxes:
        try:
            pos, q = sample(b, 0.0)
        except ValueError:
            continue
        pts.append(box_points(b.half_extents, pos, q))
        names.append(b.name)
    for m in scene.mesh_colliders:
        try:
            if m.source:
                from ..scene.usd_character import read_body

                body = read_body(m.source, m.prim, m.start)
                p = np.asarray(body.frames[0], float)
            else:
                p = np.asarray(m.points, float).reshape(-1, 3)
        except Exception as e:  # noqa: BLE001 - a body that cannot be read is left out, and said so
            warns.append(f"{m.name}: could not read its mesh ({e})")
            continue
        if len(p):
            pts.append(p + np.asarray(m.position, float))
            names.append(m.name)
    # a person made in the app stands at rest here: their patterns are cut and sewn around that pose, whatever the shot does
    ours = {}
    for c in getattr(scene, "characters", []) or []:
        got = rest_body(c)
        if got is not None:
            ours[c.name] = got
    solver = sim.solvers.get("character") if sim is not None else None
    extra = extra or {}
    for c in getattr(scene, "characters", []) or []:
        if c.name in ours:
            pts.append(ours[c.name][0])
            names.append(c.name)
            continue
        if c.name in extra and len(extra[c.name]):
            pts.append(np.asarray(extra[c.name], float))
            names.append(c.name)
            continue
        try:
            p, _ = solver.skin_mesh(c.name)
            pts.append(np.asarray(p, float))
            names.append(c.name)
        except Exception:  # noqa: BLE001
            warns.append(f"{c.name}: its skin is only known once the scene is built; arrange on its collider")
    if not pts:
        return np.zeros((0, 3)), names, warns
    return np.concatenate(pts), names, warns


def rest_body(c) -> tuple[np.ndarray, np.ndarray] | None:
    """A person's skin at rest where they stand, (points, triangles), or None for a body that is not one of our people."""
    from .worn import body_mesh

    try:
        x, t = body_mesh(c)
    except (OSError, ValueError, KeyError):
        return None
    return x + np.asarray(c.position, float), t


def rest_joints(c) -> dict[str, np.ndarray]:
    """Where a person's joints are at rest, where they stand."""
    from pathlib import Path

    from ..character.wardrobe import _body

    b = _body(str(c.package), Path(c.package).stat().st_mtime_ns)
    return {n: np.asarray(p, float) + np.asarray(c.position, float) for n, p in b.joints.items()}


GUIDE_RADIUS = (0.005, 2.0)  # [m]
GUIDE_POINTS = (2, 12)


def guide_points(scene, gap: float = GAP) -> list[dict]:
    """The arrangement points of the user's own guides: ``points`` of them round each cylinder, near its start and its end."""
    out = []
    for g in getattr(scene, "body_guides", None) or []:
        c = next((c for c in scene.characters if c.name == g["character"]), None)
        if c is None:
            continue
        joints = rest_joints(c)
        if g["start"] not in joints or g["end"] not in joints:
            continue
        a, b = joints[g["start"]], joints[g["end"]]
        length = float(np.linalg.norm(a - b))
        if length < 1e-3:
            continue
        axis = (a - b) / length
        front = _around(axis, np.array([0.0, -1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([0.0, 0.0, 1.0]))
        left = np.cross(axis, front)
        r = Region(g["name"], a, axis, length, float(max(g["radius"], g["depth"])), float(g["radius"]), float(g["depth"]))
        for share, end in ((0.25, "start"), (0.75, "end")):
            for i in range(int(g["points"])):
                th = 2 * math.pi * i / int(g["points"])
                n = math.cos(th) * front + math.sin(th) * left
                at = a - axis * (share * length)
                flat = 1.0 / math.hypot(math.sin(th) / r.half_x, math.cos(th) / r.half_y) + gap
                out.append(_point(f"{g['name']}_{end}_{i + 1}", f"{g['name']}, {end}, {round(math.degrees(th))} degrees", r, at, n,
                                  r.radius + gap, at + n * flat))  # fmt: skip
    return out


def outline(points: np.ndarray, triangles: np.ndarray, step: float = 0.06) -> list[np.ndarray]:
    """Lines round a body at every ``step`` of its height, to show where it stands at rest: (K, 2, 3) segments each."""
    out = []
    for z in np.arange(points[:, 2].min() + 0.5 * step, points[:, 2].max(), step):
        d = points[:, 2] - z
        t = triangles[(d[triangles] >= 0).any(1) & (d[triangles] < 0).any(1)]
        if not len(t):
            continue
        e = np.stack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], axis=1)
        da, db = d[e[..., 0]], d[e[..., 1]]
        cut = (da >= 0) != (db >= 0)
        w = np.where(cut, da / np.where(cut, da - db, 1.0), 0.0)[..., None]
        p = points[e[..., 0]] * (1 - w) + points[e[..., 1]] * w
        out.append(p[cut].reshape(-1, 2, 3))  # two of a cut triangle's edges are crossed
    return out


def _clusters(x: np.ndarray) -> list[tuple[float, float]]:
    """Intervals of sorted values split wherever a gap is wider than SPLIT."""
    x = np.sort(x)
    cuts = np.flatnonzero(np.diff(x) > SPLIT)
    starts = np.concatenate([[0], cuts + 1])
    ends = np.concatenate([cuts, [len(x) - 1]])
    return [(float(x[a]), float(x[b])) for a, b in zip(starts, ends, strict=True)]


def _limb(name: str, pts: np.ndarray, towards: np.ndarray) -> Region | None:
    """A cylinder fitted to an arm's or leg's points; its axis points towards ``towards`` (the torso)."""
    if len(pts) < 8:
        return None
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    a = vt[0] / np.linalg.norm(vt[0])
    if np.dot(towards - c, a) < 0:
        a = -a
    t = (pts - c) @ a
    top = c + a * t.max()
    radial = (pts - c) - np.outer(t, a)
    r = float(np.percentile(np.linalg.norm(radial, axis=1), 90))
    return Region(name, top, a, float(t.max() - t.min()), r)


def regions(points: np.ndarray) -> list[Region]:
    """Torso, neck, legs and arms of a body point cloud (any that are there)."""
    if len(points) < 8:
        return []
    z = points[:, 2]
    z0, z1 = float(z.min()), float(z.max())
    cx = float(np.median(points[:, 0]))
    rows = []  # per slice: (z, central interval or None, all intervals)
    for zs in np.arange(z0, z1 + 1e-9, SLICE):
        band = points[np.abs(z - zs) <= SLICE / 2]
        if not len(band):
            continue
        iv = _clusters(band[:, 0])
        mid = next(((a, b) for a, b in iv if a - 1e-3 <= cx <= b + 1e-3), None)
        rows.append((float(zs), mid, iv, band))
    widths = np.array([(m[1] - m[0]) if m else 0.0 for _, m, _, _ in rows])
    if not len(widths) or widths.max() <= 0:
        return []
    wide = widths >= 0.5 * widths.max()
    # the torso: the longest run of wide slices
    best, run = (0, -1), None
    for i, w in enumerate(wide):
        if w and run is None:
            run = i
        if (not w or i == len(wide) - 1) and run is not None:
            end = i if w else i - 1
            if end - run > best[1] - best[0]:
                best = (run, end)
            run = None
    lo, hi = best
    out: list[Region] = []
    torso_rows = rows[lo : hi + 1]
    tz0, tz1 = torso_rows[0][0], torso_rows[-1][0]
    xs = [m for _, m, _, _ in torso_rows]
    # torso cross-section: the middle 60 % of its height (shoulders and arms at the armpits widen the ends)
    core = torso_rows[len(torso_rows) // 5 : max(len(torso_rows) // 5 + 1, len(torso_rows) * 4 // 5)]
    sel = np.concatenate([b[(b[:, 0] >= m[0] - 1e-3) & (b[:, 0] <= m[1] + 1e-3)] for _, m, _, b in core])
    hx = float(np.median([(m[1] - m[0]) / 2 for _, m, _, _ in core]))
    hy = float((np.percentile(sel[:, 1], 95) - np.percentile(sel[:, 1], 5)) / 2)
    tc = np.array([float(np.median([(m[0] + m[1]) / 2 for m in xs])), float(np.percentile(sel[:, 1], 50)), tz1])
    out.append(Region("torso", tc, np.array([0.0, 0.0, 1.0]), tz1 - tz0, max(hx, hy), hx, hy))
    # the neck: narrow middle slices right above the torso (stop at the head, which widens again)
    neck = []
    for zs, m, _, b in rows[hi + 1 :]:
        if not m or (m[1] - m[0]) > 0.5 * widths.max():
            break
        if neck and (m[1] - m[0]) > 1.3 * min(w for _, w, _ in neck):
            break
        neck.append((zs, m[1] - m[0], b[(b[:, 0] >= m[0] - 1e-3) & (b[:, 0] <= m[1] + 1e-3)]))
    if len(neck) >= 2:
        nb = np.concatenate([b for _, _, b in neck])
        nhx = float(np.median([w for _, w, _ in neck]) / 2)
        nhy = float((nb[:, 1].max() - nb[:, 1].min()) / 2)
        nc = np.array([float(nb[:, 0].mean()), float(nb[:, 1].mean()), neck[-1][0]])
        out.append(Region("neck", nc, np.array([0.0, 0.0, 1.0]), neck[-1][0] - neck[0][0], max(nhx, nhy), nhx, nhy))
    # legs: below the torso, points on each side of the middle
    below = points[z < tz0 - SLICE / 2]
    hip = np.array([tc[0], tc[1], tz0])
    for side, name in ((1.0, "leg_l"), (-1.0, "leg_r")):  # the body's left is +x (it faces -y)
        leg = below[(below[:, 0] - cx) * side > 0]
        r = _limb(name, leg, hip)
        if r is not None:
            out.append(r)
    # arms: torso-height points outside the torso's middle interval
    tmid = (tc[0] - hx, tc[0] + hx)
    for side, name in ((1.0, "arm_l"), (-1.0, "arm_r")):
        sel_pts = []
        for _, m, _, b in rows[lo : hi + 1]:
            edge = m[1] if side > 0 else m[0]
            beyond = b[(b[:, 0] - edge) * side > 1e-3]
            sel_pts.append(beyond)
        # arms hanging below the torso's top, but beside it: also slices below the torso, away from the legs
        arm = np.concatenate(sel_pts) if sel_pts else np.zeros((0, 3))
        side_pts = points[((points[:, 0] - (tmid[1] if side > 0 else tmid[0])) * side > SPLIT) & (z >= tz0 - 0.3 * (tz1 - tz0))]
        arm = np.concatenate([arm, side_pts]) if len(arm) else side_pts
        if len(arm) >= 8:
            arm = np.unique(np.round(arm, 4), axis=0)
            shoulder = np.array([tc[0] + side * hx, tc[1], tz1])
            r = _limb(name, arm, shoulder)
            if r is not None and r.length > 0.08:
                out.append(r)
    return out


LABELS = {"front": "Front", "back": "Back", "left": "Left side", "right": "Right side", "outer": "Outside",
          "inner": "Inside"}  # fmt: skip
REGION_LABELS = {"torso": "Torso", "neck": "Neck", "leg_l": "Left leg", "leg_r": "Right leg", "arm_l": "Left arm",
                 "arm_r": "Right arm"}  # fmt: skip


def _around(axis: np.ndarray, want: np.ndarray) -> np.ndarray:
    """``want`` made square to the axis and unit length."""
    n = want - np.dot(want, axis) * axis
    return n / max(np.linalg.norm(n), 1e-12)


def arrangement_points(regs: list[Region], gap: float = GAP) -> list[dict]:
    """Named points around each region: where a panel's centre goes, which way it faces (normal), which way
    is up along the body (up), and the radius it wraps around. ``surface`` is the point for a flat start."""
    out = []
    front, left = np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    for r in regs:
        if r.name in ("torso", "neck"):
            heights = {"torso": (("chest", 0.25), ("waist", 0.55), ("hip", 0.85)), "neck": (("", 0.5),)}[r.name]
            dirs = {"front": front, "back": -front, "left": left, "right": -left}
            if r.name == "neck":
                dirs = {"front": front, "back": -front}
            for hname, share in heights:
                c = r.centre - r.axis * (share * r.length)
                for dname, d in dirs.items():
                    n = _around(r.axis, d)
                    flat = (r.half_y if dname in ("front", "back") else r.half_x) + gap
                    label = f"{REGION_LABELS[r.name]} {LABELS[dname].lower()}" + (f", {hname}" if hname else "")
                    out.append(_point(f"{r.name}_{dname}" + (f"_{hname}" if hname else ""), label, r, c, n,
                                      r.radius + gap, c + n * flat))  # fmt: skip
        else:
            side = 1.0 if r.name.endswith("_l") else -1.0
            outward = left * side
            dirs = {"front": front, "back": -front, "outer": outward}
            if r.name.startswith("leg"):
                dirs["inner"] = -outward
            parts = (("upper", 0.3), ("lower", 0.72))
            for pname, share in parts:
                c = r.centre - r.axis * (share * r.length)
                for dname, d in dirs.items():
                    n = _around(r.axis, d)
                    if np.linalg.norm(d - np.dot(d, r.axis) * r.axis) < 0.3:  # nearly along the limb: skip
                        continue
                    label = f"{REGION_LABELS[r.name]} {LABELS[dname].lower()}, {pname}"
                    out.append(_point(f"{r.name}_{dname}_{pname}", label, r, c, n, r.radius + gap,
                                      c + n * (r.radius + gap)))  # fmt: skip
    return out


def _point(name, label, r: Region, centre, normal, radius, surface) -> dict:
    return {"name": name, "label": label, "region": r.name, "centre": centre, "normal": normal, "up": r.axis,
            "radius": float(radius), "position": centre + normal * radius, "surface": surface}  # fmt: skip


def placement(point: dict, centre_v: float, wrap: bool = True, offset: float = 0.0):
    """(position, rotation matrix, wrap radius) that put a panel whose centre is at u = 0, v = ``centre_v``
    on the point, facing out: local x = up x normal, local y = up, local z = normal (out of the body)."""
    n, up = np.asarray(point["normal"], float), np.asarray(point["up"], float)
    x = np.cross(up, n)
    m = np.stack([x, up, n], 1)
    at = (point["position"] if wrap else point["surface"]) + up * offset
    return at - m @ np.array([0.0, centre_v, 0.0]), m, (point["radius"] if wrap else 0.0)
