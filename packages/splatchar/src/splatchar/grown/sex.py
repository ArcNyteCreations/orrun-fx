# SPDX-License-Identifier: GPL-3.0-or-later
"""The grown body's primary and secondary sex characteristics as part of its skin (P3b,
docs/plans/grown-body-real-shape.md).

The real-scan base body (``tissue.base_body``) already has the sex's breasts, hips and build; MHR's skin is smooth
at the nipples and the genitals. This module adds them as signed-distance shapes the skin field bakes in one
closed surface with the body (smooth unions and carves, never a separate piece): the nipple and areola on both
sexes, the vulva (labia majora and minora, pudendal cleft, clitoral hood and glans, introitus) and the penis and
scrotum. Every size is a heritable trait (``sex_<measure>``, a z-score; 0 is the adult mean) over the adult (18+)
published means and SDs in ``data/grown_body_sex.json``.

Shapes are placed from landmarks found on the member's own skin (its most forward chest points, its midline
profile between the legs) in the rest frame, and each one names the joint that carries it when posed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from importlib import resources

import numpy as np

DATA = "data/grown_body_sex.json"


@cache
def data() -> dict:
    return json.loads(resources.files("splatchar").joinpath(DATA).read_text())


def size(sex: float, name: str, traits: dict | None = None) -> float:
    """A measure (m) for a sex: its adult mean plus the member's trait (z) times its SD."""
    row = data()["male" if sex >= 0.5 else "female"][name]
    return float(row["mean"] + float((traits or {}).get(f"sex_{name}", 0.0)) * row["sd"])


def modelled(name: str) -> float:
    return float(data()["modelled"][name]["value"])


def trait_names(sex: float) -> list[str]:
    return [f"sex_{k}" for k in data()["male" if sex >= 0.5 else "female"]]


# ------------------------------------------------------------------------------------------------- shapes
@dataclass
class Shape:
    """One signed-distance shape: ``capsule`` (a, b, radii ra -> rb), ``ellipsoid`` (centre, axes rows, radii) or
    ``bump`` (a raised disc on the skin: centre, normal, radius, height). ``op`` adds (smooth union over ``k``) or
    carves (smooth subtraction)."""

    kind: str
    p: dict
    op: str = "add"
    k: float = 0.002
    joint: str = "c_root"
    name: str = ""
    first: bool = False  # merged before the bumps (the breasts, which the areolae sit on)

    def blend(self, q: np.ndarray):
        """The blend radius at ``q``: ``k``, or a breast's join (``tissue.breast_blend``)."""
        if "z_fold" in self.p:
            from .tissue import breast_blend

            return breast_blend(q, np.asarray(self.p["c"]), np.asarray(self.p["r"]))
        return self.k

    def distance(self, q: np.ndarray) -> np.ndarray:
        if self.kind == "capsule":
            a, b = np.asarray(self.p["a"]), np.asarray(self.p["b"])
            ab = b - a
            t = np.clip(((q - a) @ ab) / max(float(ab @ ab), 1e-20), 0.0, 1.0)
            r = self.p["ra"] + t * (self.p["rb"] - self.p["ra"])
            return np.linalg.norm(q - (a + t[:, None] * ab), axis=1) - r
        if self.kind == "ellipsoid" and "r_up" in self.p:
            from .tissue import ellipsoid_distance

            return ellipsoid_distance(q, np.asarray(self.p["c"]), np.asarray(self.p["r"]), self.p["r_up"],
                                      np.asarray(self.p["axes"]))
        if self.kind == "ellipsoid":
            loc = (q - np.asarray(self.p["c"])) @ np.asarray(self.p["axes"]).T
            r = np.asarray(self.p["r"])
            k0 = np.linalg.norm(loc / r, axis=1)
            k1 = np.maximum(np.linalg.norm(loc / (r * r), axis=1), 1e-12)
            return k0 * (k0 - 1.0) / k1
        raise ValueError(self.kind)


@dataclass
class SexShapes:
    """A member's sex characteristics: the shapes and the bumps (areolae), with the measures they were built to."""

    shapes: list[Shape] = field(default_factory=list)
    bumps: list[dict] = field(default_factory=list)
    measures: dict[str, float] = field(default_factory=dict)
    landmarks: dict[str, np.ndarray] = field(default_factory=dict)
    axis: dict[str, np.ndarray] = field(default_factory=dict)  # centrelines (points along a part's middle)

    def box(self, pad: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
        pts = [v for v in self.landmarks.values()]
        lo, hi = np.min(pts, 0) - pad, np.max(pts, 0) + pad
        return lo, hi

    def apply(self, d: np.ndarray, q: np.ndarray) -> np.ndarray:
        """The skin's signed distance ``d`` at world points ``q`` with the shapes merged in."""
        d = np.asarray(d, np.float64).copy()
        for s in self.shapes:
            if s.first:
                d = smooth_min(d, s.distance(q), s.blend(q))
        for b in self.bumps:  # areolae and nipples' bases: a raised disc, read as a displacement of the skin
            c, n = np.asarray(b["c"]), np.asarray(b["n"])
            rel = q - c
            h = rel @ n
            rho = np.linalg.norm(rel - h[:, None] * n, axis=1)
            near = (rho < b["r"] * 1.6) & (np.abs(h) < 0.03)
            if near.any():
                rise = b["h"] * _smoothstep(b["r"] + b["edge"], b["r"] - b["edge"], rho[near])
                d[near] -= rise
        for s in self.shapes:
            if s.first:
                continue
            f = s.distance(q)
            d = smooth_min(d, f, s.k) if s.op == "add" else -smooth_min(-d, f, s.k)
        return d


def smooth_min(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------------------------- landmarks
def _normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = points[faces]
    fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    vn = np.zeros_like(points)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)


def nipples(points: np.ndarray, faces: np.ndarray, normals: np.ndarray, stature: float, chest_z: float,
            half_spacing: float | None = None) -> dict[str, tuple]:
    """Each side's nipple and its normal, on the skin's horizontal section at ANSUR's chest height (the bustpoint
    height; the survey takes women's chest girth there). A woman's: the breast's apex, the section's most forward
    point (-Y is front) out of the cleavage (at least 7 cm from the midline for a 1.7 m member). A man's flat chest
    has no apex: his nipples sit at the published half internipple distance (``half_spacing``) on the front."""
    z0 = float(points[:, 2].min())
    q, nq = section_z(points, faces, normals, z0 + chest_z)
    out = {}
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        x = q[:, 0] * sgn
        front = nq[:, 1] < -0.3
        if half_spacing is None:
            sel = np.nonzero(front & (x > 0.07 * stature / 1.7) & (x < 0.15 * stature / 1.7))[0]
            i = sel[np.argmin(q[sel, 1])]
        else:
            sel = np.nonzero(front & (np.abs(x - half_spacing) < 0.03))[0]
            sel = sel[q[sel, 1] < q[sel, 1].min() + 0.03]  # the front skin, not the arm behind it
            o = sel[np.argsort(x[sel])]
            p = np.array([sgn * half_spacing, np.interp(half_spacing, x[o], q[o, 1]), q[o[0], 2]])
            nv = np.array([np.interp(half_spacing, x[o], nq[o, k]) for k in range(3)])
            out[side] = (p, nv / np.linalg.norm(nv))
            continue
        out[side] = (q[i].copy(), nq[i] / np.linalg.norm(nq[i]))
    return out


def _breast_normal(sh: Shape, x: np.ndarray) -> np.ndarray:
    e = 1e-4
    g = np.array([(sh.distance((x + e * a)[None])[0] - sh.distance((x - e * a)[None])[0]) for a in np.eye(3)])
    return g / max(float(np.linalg.norm(g)), 1e-12)


def section_z(points: np.ndarray, faces: np.ndarray, normals: np.ndarray, z: float):
    """Where the skin's edges cross the horizontal plane at height ``z``: points and their interpolated normals."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    za, zb = points[e[:, 0], 2] - z, points[e[:, 1], 2] - z
    cross = (za * zb) < 0
    t = (za[cross] / (za[cross] - zb[cross]))[:, None]
    pa, pb = points[e[cross, 0]], points[e[cross, 1]]
    na, nb = normals[e[cross, 0]], normals[e[cross, 1]]
    return pa + t * (pb - pa), na + t * (nb - na)


def midline_section(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Where the skin's triangles cross the midsagittal plane x = 0: one point per crossing edge, (N, 3)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    xa, xb = points[e[:, 0], 0], points[e[:, 1], 0]
    cross = (xa * xb) < 0
    t = xa[cross] / (xa[cross] - xb[cross])
    pa, pb = points[e[cross, 0]], points[e[cross, 1]]
    q = pa + t[:, None] * (pb - pa)
    q[:, 0] = 0.0
    return q


def midline_profile(points: np.ndarray, faces: np.ndarray, stature: float):
    """The skin's midline curve between the legs, from the lower belly round under to the back: the outer outline
    of the midsagittal section, ordered front to back, with outward normals (in the plane). Returns (curve (N, 3),
    normals (N, 3), crotch: the curve's lowest point)."""
    q = midline_section(points, faces)
    z0 = float(points[:, 2].min())
    q = q[(q[:, 2] > z0 + 0.35 * stature) & (q[:, 2] < z0 + 0.56 * stature)]
    crotch = q[np.argmin(q[:, 2])]
    ctr = crotch + np.array([0.0, 0.0, 0.10])
    rel = q - ctr
    ang = np.arctan2(rel[:, 1], -rel[:, 2])  # 0 straight down, negative to the front (-Y)
    bins = np.linspace(-1.7, 1.3, 121)
    idx = np.digitize(ang, bins)
    cur = []
    for k in range(1, len(bins)):
        sel = idx == k
        if sel.any():
            cur.append(q[sel][np.argmax(np.linalg.norm(rel[sel], axis=1))])  # the outer skin, not the cleft
    cur = np.array(cur)
    # smooth it a little (the outline of a 1 cm mesh), then normals in the plane: the tangent turned outward
    ker = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
    for k in (1, 2):
        cur[2:-2, k] = np.convolve(cur[:, k], ker, mode="valid")
    tan = np.gradient(cur, axis=0)
    nor = np.stack([np.zeros(len(cur)), -tan[:, 2], tan[:, 1]], 1)
    nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-12)
    out = (cur - ctr) * nor
    nor[out.sum(1) < 0] *= -1.0
    return cur, nor, crotch


def _along(curve: np.ndarray, normals: np.ndarray, start: np.ndarray, s: np.ndarray):
    """Points and normals on the curve at arc lengths ``s`` from its point nearest ``start`` (toward the back)."""
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]
    s0 = arc[np.argmin(np.linalg.norm(curve - start, axis=1))]
    t = np.clip(s0 + s, 0.0, arc[-1])
    pts = np.stack([np.interp(t, arc, curve[:, k]) for k in range(3)], 1)
    nrm = np.stack([np.interp(t, arc, normals[:, k]) for k in range(3)], 1)
    return pts, nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------------------------------------- build
def build(sex: float, traits: dict | None, points: np.ndarray, faces: np.ndarray, stature: float,
          chest_z: float) -> SexShapes:
    """The member's sex characteristics on its rest skin (``points``/``faces``, package frame, -Y front).
    ``chest_z`` is the bust or chest height over the floor (m)."""
    male = sex >= 0.5
    t = traits or {}
    nrm = _normals(points, faces)
    out = SexShapes()
    m = out.measures

    # nipple and areola, both sexes
    m["areola_diameter"] = size(sex, "areola_diameter", t)
    m["nipple_diameter"] = size(sex, "nipple_diameter", t)
    m["nipple_projection"] = modelled("male_nipple_projection") if male else size(sex, "nipple_projection", t)
    rise = modelled("male_areola_rise" if male else "female_nipple_areola_rise")
    if male:
        m["internipple_distance"] = size(sex, "internipple_distance", t)
    half = 0.5 * m["internipple_distance"] if male else None
    found = nipples(points, faces, nrm, stature, chest_z, half)
    if sex < 1.0:  # the breasts: field shapes on the chest (tissue.breast_shapes), shrinking with sex
        from .tissue import breast_shapes

        for side, b in zip(("l", "r"), breast_shapes(points, scale=1.0 - float(sex)), strict=True):
            sh = Shape("ellipsoid", {"c": b["c"], "axes": b["axes"], "r": b["r"], "r_up": b["r_up"],
                                       "z_fold": b["z_fold"]},
                       joint="c_spine3", name=f"breast_{side}", first=True)
            out.shapes.append(sh)
            p0 = np.asarray(b["chest"])  # the nipple sits on the breast's own axis
            ray = -np.asarray(b["axes"][1])  # out of the chest, square to it
            ts = np.linspace(0.0, 0.12, 241)
            pts = p0 + ts[:, None] * ray
            g = smooth_min(ts, sh.distance(pts), sh.blend(pts))
            tip = pts[np.argmax(g >= 0.0)]  # the nipple: where the breast's front meets the ray out of the chest
            found[side] = (tip, _breast_normal(sh, tip))
    for side, (p, n) in found.items():
        out.landmarks[f"nipple_{side}"] = p
        out.bumps.append({"c": p, "n": n, "r": 0.5 * m["areola_diameter"], "h": rise,
                          "edge": 0.12 * m["areola_diameter"]})
        r = 0.5 * m["nipple_diameter"]
        out.shapes.append(Shape("capsule", {"a": p - n * r, "b": p + n * (m["nipple_projection"] + rise - 0.8 * r),
                                            "ra": 1.15 * r, "rb": 0.8 * r}, k=0.7 * r, joint="c_spine3",
                                name=f"nipple_{side}"))

    curve, cn, crotch = midline_profile(points, faces, stature)
    out.landmarks["crotch"] = crotch
    if male:
        _male(out, sex, t, curve, cn, crotch)
    else:
        _female(out, sex, t, curve, cn, crotch)
    return out


def _female(out: SexShapes, sex, t, curve, cn, crotch) -> None:
    m = out.measures
    L = m["labia_majora_length"] = size(sex, "labia_majora_length", t)
    m["labia_minora_length"] = size(sex, "labia_minora_length", t)
    m["labia_minora_width"] = size(sex, "labia_minora_width", t)
    m["clitoral_glans_length"] = size(sex, "clitoral_glans_length", t)
    m["introitus_length"] = size(sex, "introitus_length", t)
    m["perineal_length"] = size(sex, "perineal_length", t)
    # the cleft runs from the anterior commissure (in front of the crotch point by most of its length: the vulva
    # lies on the curve's front and underside) back to the posterior commissure, then the perineum
    ant = _along(curve, cn, crotch, np.array([-0.62 * L]))[0][0]
    s = np.linspace(0.0, L, 12)
    c, n = _along(curve, cn, ant, s)
    out.landmarks["anterior_commissure"], out.landmarks["posterior_commissure"] = c[0], c[-1]
    w = modelled("labia_majora_half_width")
    hgt = modelled("labia_majora_rise")
    taper = np.sin(np.pi * np.clip(s / L, 0.04, 0.96)) ** 0.6
    lat = np.array([1.0, 0.0, 0.0])
    for sgn, side in ((1.0, "l"), (-1.0, "r")):
        for i in range(len(s) - 1):
            r0, r1 = 0.5 * w * (0.55 + 0.45 * taper[i]), 0.5 * w * (0.55 + 0.45 * taper[i + 1])
            a = c[i] + sgn * lat * 0.55 * w + n[i] * (hgt * taper[i] - r0)
            b = c[i + 1] + sgn * lat * 0.55 * w + n[i + 1] * (hgt * taper[i + 1] - r1)
            out.shapes.append(Shape("capsule", {"a": a, "b": b, "ra": r0, "rb": r1}, k=0.006,
                                    name=f"labium_majus_{side}"))
    # pudendal cleft: a narrow slot carved between the labia majora, deepest mid-length
    for i in range(len(s) - 1):
        d0, d1 = 0.004 + 0.006 * taper[i], 0.004 + 0.006 * taper[i + 1]
        out.shapes.append(Shape("capsule", {"a": c[i] + n[i] * (hgt * taper[i] - d0),
                                            "b": c[i + 1] + n[i + 1] * (hgt * taper[i + 1] - d1),
                                            "ra": 0.0016, "rb": 0.0016}, op="carve", k=0.0012, name="cleft"))
    # labia minora: thin folds inside the cleft, from just behind the hood over their length, standing out of the
    # cleft floor by a share of their width
    lm, wm = m["labia_minora_length"], m["labia_minora_width"]
    sm = np.linspace(0.06 * L, 0.06 * L + lm, 8)
    cm_, nm = _along(curve, cn, ant, sm)
    tm = np.sin(np.pi * np.linspace(0.05, 0.95, len(sm)))
    for sgn, side in ((1.0, "l"), (-1.0, "r")):
        base = cm_ + sgn * lat * 0.0022 + nm * (hgt * 0.8 - 0.25 * wm * tm)[:, None]
        for i in range(len(sm) - 1):
            out.shapes.append(Shape("capsule", {"a": base[i], "b": base[i + 1], "ra": 0.0012, "rb": 0.0012},
                                    k=0.0015, name=f"labium_minus_{side}"))
    # clitoral hood (prepuce) and glans at the front of the cleft
    hood = _along(curve, cn, ant, np.array([0.03 * L]))
    hp, hn = hood[0][0], hood[1][0]
    g = m["clitoral_glans_length"]
    ht = _tangent(curve, hp)
    out.shapes.append(Shape("ellipsoid", {"c": hp + hn * (hgt * 0.7 - 0.002), "axes": _frame(ht),
                                          "r": [0.0035, 0.0028, 0.008]}, k=0.003, name="clitoral_hood"))
    out.shapes.append(Shape("ellipsoid", {"c": hp + hn * (hgt * 0.7 - 0.003) + ht * 0.008,
                                          "axes": _frame(ht), "r": [0.5 * g, 0.5 * g, 0.5 * g]}, k=0.001,
                            name="clitoral_glans"))
    # introitus: a short opening carved in the cleft floor, past the minora's middle
    ip, inn = (v[0] for v in _along(curve, cn, ant, np.array([0.06 * L + 0.65 * lm])))
    out.shapes.append(Shape("ellipsoid", {"c": ip + inn * (hgt * 0.3 - 0.004), "axes": _frame(_tangent(curve, ip)),
                                          "r": [0.004, 0.003, 0.5 * m["introitus_length"]]}, op="carve", k=0.002,
                            name="introitus"))
    out.landmarks["perineum_end"] = _along(curve, cn, c[-1], np.array([m["perineal_length"]]))[0][0]


BEND = (40.0, 25.0, 15.0)  # degrees forward of straight down, root to glans (reference rig's flaccid presets)
NECK = 0.93  # shaft girth at the corona's neck over the root's
CORONA = 1.08  # glans width at the corona over the shaft's (reference fit)
SAC_DROP = 0.062  # m: testes' centres below the penis root (reference rig: about 7.7 cm on a larger figure)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _male(out: SexShapes, sex, t, curve, cn, crotch) -> None:
    m = out.measures
    L = m["penis_flaccid_length"] = size(sex, "penis_flaccid_length", t)
    gth = m["penis_flaccid_girth"] = size(sex, "penis_flaccid_girth", t)
    vol = m["testis_volume"] = size(sex, "testis_volume", t)
    wl = m["testis_width_length"] = size(sex, "testis_width_length", t)
    r = gth / (2 * np.pi)
    # the root: on the front midline a hand's breadth in front of the crotch point (the pubic symphysis' lower
    # edge); the flaccid penis hangs mostly down, a little forward
    root, rn = (v[0] for v in _along(curve, cn, crotch, np.array([-0.075])))
    out.landmarks["penis_root"] = root
    down = np.array([0.0, 0.0, -1.0])
    # the flaccid shaft hangs in a curve: out and down from the pubis, then down (the reference rig's flaccid
    # preset bends its first joint about 40 degrees from straight out and the rest about 20 degrees more); its
    # girth tapers slightly to a neck behind the corona, and the glans flares about 8% past it (reference fit,
    # glans about 15% of the length)
    gl = modelled("glans_length")
    dirs = [_unit(down * np.cos(a) + rn * np.sin(a)) for a in np.radians(BEND)]
    seg = (L - 0.6 * gl) / len(dirs)
    pts = [root - rn * r]
    for dv in dirs:
        pts.append(pts[-1] + dv * seg)
    radii = r * np.linspace(1.0, NECK, len(pts))
    for i in range(len(dirs)):
        # only the root segment blends into the body; the joins between segments stay plain (a wide blend there
        # swells each join into a ring)
        out.shapes.append(Shape("capsule", {"a": pts[i], "b": pts[i + 1], "ra": radii[i], "rb": radii[i + 1]},
                                k=0.003 if i == 0 else 0.0003, name="penis_shaft"))
    d = dirs[-1]
    tip = pts[-1] + d * (0.6 * gl)
    out.landmarks["glans_tip"] = tip
    out.axis["penis"] = np.array([*pts, tip])
    out.shapes.append(Shape("ellipsoid", {"c": tip - d * (0.5 * gl), "axes": _frame(d),
                                          "r": [r * CORONA, r * CORONA * 0.9, 0.5 * gl]},
                            k=0.0012, name="glans"))
    out.shapes.append(Shape("capsule", {"a": tip - d * 0.0015 + rn * 0.0008, "b": tip - d * 0.0015 - rn * 0.004,
                                        "ra": 0.0008, "rb": 0.0008}, op="carve", k=0.0006, name="meatus"))
    # scrotum: each testis an ellipsoid of the measured volume and width/length ratio inside its wall, hanging
    # behind the shaft's upper half (the left lower), the two sacs merged into one by a wide blend and a middle fill
    a = (vol / (4.0 / 3.0 * np.pi * wl * wl)) ** (1.0 / 3.0)  # half length
    wall = modelled("scrotal_wall")
    back = -rn
    hang = down * 0.85 + back * 0.15
    ax = _frame(hang)
    for sgn, side in ((1.0, "l"), (-1.0, "r")):
        drop = modelled("left_testis_lower") if side == "l" else 0.0
        side_x = np.array([sgn * 0.95 * wl * a, 0.0, 0.0])
        c = root + down * (SAC_DROP + drop) + back * (0.2 * r + 0.4 * wl * a) + side_x
        out.landmarks[f"testis_{side}"] = c
        out.shapes.append(Shape("ellipsoid", {"c": c, "axes": ax, "r": [wl * a + wall, wl * a + wall, a + wall]},
                                k=0.012, name=f"scrotum_{side}"))
    mid = root + down * (SAC_DROP - 0.01) + back * (0.2 * r + 0.5 * wl * a)
    out.shapes.append(Shape("ellipsoid", {"c": mid, "axes": ax, "r": [0.6 * wl * a, 0.8 * wl * a, a]}, k=0.012,
                            name="scrotum_mid"))
    # the raphe: a faint seam down the scrotum's middle
    top = root + down * (SAC_DROP - 0.025) + back * (0.2 * r + 1.4 * wl * a)
    out.shapes.append(Shape("capsule", {"a": top, "b": top + down * 0.05,
                                        "ra": 0.0007, "rb": 0.0007}, op="carve", k=0.0012, name="raphe"))
    # the sac merges into the body first, then the shaft joins with a tight blend: a crease, not a web, between them
    out.shapes.sort(key=lambda sh: 0 if sh.name.startswith(("scrotum", "raphe")) else 1)


def _frame(w: np.ndarray) -> np.ndarray:
    """Rows (u, v, w): an orthonormal frame whose third axis is ``w`` (u kept near world x)."""
    w = np.asarray(w, np.float64) / np.linalg.norm(w)
    u = np.array([1.0, 0.0, 0.0]) - w[0] * w
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(w, u), w])


def _tangent(curve: np.ndarray, p: np.ndarray) -> np.ndarray:
    i = int(np.clip(np.argmin(np.linalg.norm(curve - p, axis=1)), 1, len(curve) - 2))
    t = curve[i + 1] - curve[i - 1]
    return t / np.linalg.norm(t)
