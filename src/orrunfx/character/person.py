# SPDX-License-Identifier: GPL-3.0-or-later
"""People by age: a posable character with a face, from the MakeHuman team's CC0 shapes (docs/plans/talking-character.md).

``build(Spec(age=10, sex="female"))`` blends the artists' age, sex, weight, height and face-type shapes, puts our skeleton
in the result (``import_body.build_character``), adds round eyes, and carries the 52 ARKit face shapes over to that face
(``face.py`` plays them). ``data/people.npz`` is made by ``scripts/people_data.py``; no scan or measurement of a real
child is in it or used here.

Everyone gets a base layer, a T-shirt and shorts. It is part of the body: the skin under it is not in the package at all.
Under ``ADULT`` it can't be left out."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

DATA = Path(__file__).parent / "data" / "people.npz"
ADULT = 18.0
AGE_RANGE = (1.0, 90.0)
AGE_KNOTS = (1.0, 10.0, 25.0, 90.0)  # MakeHuman's baby, child, young and old
GROWN = 18.0  # full height: on the straight line to 25 someone of 20 would still be a head too short
SEXES = ("female", "male")
FACES = ("african", "asian", "caucasian")
SHIRT_GAP, SHORTS_GAP, HEM = 7e-3, 3e-3, 2e-3  # metres from the skin to the cloth, and how far its edges fold back
TUCK = 0.0015  # [m]
NEAR = 6e-3  # metres sideways to the point of the skin that a piece of cloth is held off
SPAN = 0.05  # of a 1.7 m body, metres: how far the cloth spans it, so only the trunk's broad form is left
CARRY = 0.012  # metres: how local the carrying of the face shapes from the base face to this one is
CORNEA = 0.05  # of the eyeball's radius: how far the cornea stands out


@dataclass
class Spec:
    """Who to make. ``weight`` 0 thin, 0.5 average, 1 heavy; ``height_m`` 0 is usual for the age; ``face`` blends the
    artists' three face types. ``tone`` 0 the palest skin, 1 the darkest."""

    age: float = 25.0
    sex: str = "female"
    weight: float = 0.5
    height_m: float = 0.0
    face: dict = field(default_factory=dict)
    tone: float = 0.3
    eyes: str = "brown"
    base_layer: bool = True
    shirt: tuple = (0.86, 0.85, 0.82)
    shorts: tuple = (0.24, 0.27, 0.34)
    skin_mm: float = 0.0  # the look's detail size; 0: the usual
    ears: bool = True  # without them the side of the head is smooth

    def __post_init__(self):
        if self.sex not in SEXES:
            raise ValueError(f"sex must be one of {SEXES}")
        if not AGE_RANGE[0] <= self.age <= AGE_RANGE[1]:
            raise ValueError(f"age must be {AGE_RANGE[0]:g} to {AGE_RANGE[1]:g} years")
        if not (0.0 <= self.weight <= 1.0 and 0.0 <= self.tone <= 1.0):
            raise ValueError("weight and tone go from 0 to 1")
        if self.skin_mm:
            from .body_look import SKIN_MM_RANGE

            if not SKIN_MM_RANGE[0] <= self.skin_mm <= SKIN_MM_RANGE[1]:
                raise ValueError(f"skin_mm must be {SKIN_MM_RANGE[0]} to {SKIN_MM_RANGE[1]}, or 0")
        if self.age < ADULT and not self.base_layer:
            raise ValueError("a person under 18 always wears the base layer")
        if self.eyes not in EYE_COLOURS:
            raise ValueError(f"eyes must be one of {tuple(EYE_COLOURS)}")
        unknown = set(self.face) - set(FACES)
        if unknown or any(float(v) < 0 for v in self.face.values()):
            raise ValueError(f"face blends {FACES} with amounts of 0 or more")


EYE_COLOURS = {"brown": (92, 58, 34), "hazel": (122, 92, 52), "green": (96, 118, 78), "blue": (92, 124, 150),
               "grey": (120, 130, 136), "dark": (52, 34, 24)}  # fmt: skip


@lru_cache(maxsize=1)
def data() -> dict:
    with np.load(DATA) as z:
        d = {k: z[k] for k in z.files}
    for k in ("kind", "build", "tall", "face"):
        d[k] = d[k].astype(np.float32) * d.pop(k + "_step")[:, None, None]
    d["mask"] = {str(n): m / 255.0 for n, m in zip(d.pop("mask_names"), d.pop("masks"), strict=True)}
    d["points"] = d["points"].astype(np.float64)
    return d


def part_points(name: str) -> np.ndarray:
    d = data()
    return np.unique(d["quads"][d["part"] == list(d["part_names"]).index(name)])


def _blend(age: float, sex: str, weight: float, face: dict) -> tuple[np.ndarray, list]:
    """(points, [the move to the least height, to the most]) of the artists' shapes at their own ``age``."""
    d = data()
    s = SEXES.index(sex)
    i = min(int(np.searchsorted(AGE_KNOTS, age, side="right")) - 1, 2)
    end = GROWN if i == 1 else AGE_KNOTS[i + 1]
    t = min(1.0, (age - AGE_KNOTS[i]) / (end - AGE_KNOTS[i]))
    ages = {i: 1.0 - t, i + 1: t}
    w = 2.0 * weight
    weights = {0: max(1.0 - w, 0.0), 1: 1.0 - abs(w - 1.0), 2: max(w - 1.0, 0.0)}
    total = sum(face.values())
    faces = {k: face.get(n, 0.0) / total if total else 1.0 / 3.0 for k, n in enumerate(FACES)}
    p = d["points"].copy()
    tall = [np.zeros_like(p), np.zeros_like(p)]
    for a, wa in ages.items():
        for k, wk in faces.items():
            p += wa * wk * d["kind"][k * 8 + s * 4 + a]
        for k, wk in weights.items():
            p += wa * wk * d["build"][s * 12 + a * 3 + k]
        for k in (0, 1):
            tall[k] += wa * d["tall"][s * 8 + a * 2 + k]
    return p, tall


def artists_shape(age: float, sex: str) -> np.ndarray:
    """The artists' average person at their own ``age``, before it is set to published heights."""
    return _blend(age, sex, 0.5, {})[0]


def shape(spec: Spec) -> np.ndarray:
    """(14136, 3) the person's points: metres, Z up, facing -Y, soles at 0."""
    from . import ages

    body = part_points("body")
    at = ages.artists_age(spec.age, spec.sex)
    p, tall = _blend(at, spec.sex, spec.weight, spec.face)
    grow = ages.height(spec.age, spec.sex) / np.ptp(artists_shape(at, spec.sex)[body, 2])
    p, tall = grow * p, [grow * x for x in tall]
    if spec.height_m:
        now = np.ptp(p[body, 2])
        side = int(spec.height_m > now)
        full = np.ptp((p + tall[side])[body, 2])
        k = (spec.height_m - now) / (full - now)
        if not 0.0 <= k <= 1.0:
            lo, hi = (np.ptp((p + x)[body, 2]) for x in tall)
            raise ValueError(f"at this age the height goes from {lo:.2f} to {hi:.2f} m")
        p += k * tall[side]
    p[:, 2] -= p[body, 2].min()
    tongue = part_points("tongue")  # the artists' tongue lies against the palate: let it rest behind the lower teeth
    p[tongue, 2] -= 0.35 * np.ptp(p[tongue, 2])
    p = close_lips(p)
    return p if spec.ears else _earless(p)


@lru_cache(maxsize=1)
def _ears() -> tuple[np.ndarray, np.ndarray, Any]:
    """(the points of both ears and a little round them; the skin's points about those; a solver that spreads the first between the second)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    d = data()
    p, body = d["points"], part_points("body")
    eye = p[part_points("eye")]
    size = np.abs(eye[:, 0]).mean() / 0.03  # against the head this was measured on
    mid = np.array([0.078, eye[:, 1].mean() + 0.087 * size, eye[:, 2].mean() - 0.021 * size])
    q = np.stack([np.zeros(len(p)), (p[:, 1] - mid[1]) / (0.036 * size), (p[:, 2] - mid[2]) / (0.045 * size)], 1)
    ears = np.zeros(len(p), bool)
    ears[body] = (np.linalg.norm(q[body], axis=1) < 1) & (np.abs(p[body, 0]) > 0.045 * size)
    quads = d["quads"][d["part"] == list(d["part_names"]).index("body")]
    i, j = quads.ravel(), np.roll(quads, -1, axis=1).ravel()
    a = sp.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (len(p), len(p))).tocsr()
    a.data[:] = 1.0
    ids = np.nonzero(ears)[0]
    rest = np.nonzero(~ears)[0]
    lap = (sp.diags(np.asarray(a.sum(1)).ravel()) - a).tocsr()[ids]
    near = ears.copy()
    for _ in range(4):
        near |= (a @ near) > 0
    ring = np.nonzero(near & ~ears)[0]
    return ids, ring, (splu(lap[:, ids].tocsc()), lap[:, rest], rest)


def _earless(p: np.ndarray) -> np.ndarray:
    """The person's points with skin drawn smooth over where the ears are, as round as the head about them is."""
    from scipy.interpolate import RBFInterpolator

    ids, ring, (solve, beside, rest) = _ears()
    out = p.copy()
    out[ids] = solve.solve(-(beside @ p[rest]))  # evenly spread between the points round them
    for side in (1, -1):
        i, r = ids[side * p[ids, 0] > 0], ring[side * p[ring, 0] > 0]
        out[i, 0] = RBFInterpolator(p[r, 1:], p[r, 0], smoothing=1e-6)(out[i, 1:])
    return out


@lru_cache(maxsize=1)
def _mouth_tris() -> np.ndarray:
    """The fine triangles of the lips and the mouth's lining."""
    S, quads, _corner, part = _fine()
    m = data()["mask"]
    near = S @ np.maximum(m["lips"], m["inside-mouth"]) > 0.05
    return triangles(quads[(part == list(data()["part_names"]).index("body")) & near[quads].any(1)])


def lip_gap(points: np.ndarray, columns: int = 25) -> np.ndarray:
    """(columns, 4) across the mouth as seen from the front: x, height of the middle of the slit between the lips, how far it is
    open, and the front of the lips there (y). In metres; closed columns are 0 open and keep a height between their neighbours'."""
    m = np.asarray(data()["mask"]["lips"]) > 0.5
    lo, hi = points[m].min(0), points[m].max(0)
    T = (_fine()[0] @ points)[_mouth_tris()]
    zs = np.linspace(lo[2], hi[2], 500)
    xs = 0.5 * (lo[0] + hi[0]) + 0.5 * (hi[0] - lo[0]) * np.linspace(-0.94, 0.94, columns) + 1e-6
    out = np.zeros((columns, 4))
    for c, x in enumerate(xs):
        t = T[(T[:, :, 0].min(1) <= x) & (T[:, :, 0].max(1) >= x)]
        a, u, v = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        det = u[:, 0] * v[:, 2] - v[:, 0] * u[:, 2]
        ok = np.abs(det) > 1e-14
        a, u, v, det = a[ok], u[ok], v[ok], det[ok]
        dx, dz = x - a[:, 0], zs[:, None] - a[:, 2]
        s, r = (dx * v[:, 2] - v[:, 0] * dz) / det, (u[:, 0] * dz - dx * u[:, 2]) / det
        y = np.where((s >= 0) & (r >= 0) & (s + r <= 1), a[:, 1] + s * u[:, 1] + r * v[:, 1], np.inf).min(1)
        front = np.median(y[np.isfinite(y)])
        far = np.flatnonzero(y > front + 0.18 * (hi[0] - lo[0]))
        runs = np.split(far, np.flatnonzero(np.diff(far) > 1) + 1)
        runs = [k for k in runs if len(k) and k[0] > 0 and k[-1] < len(zs) - 1]  # (above and below the lips is not the slit)
        k = max(runs, key=len, default=[])
        out[c] = x, zs[k].mean() if len(k) else np.nan, len(k) * (zs[1] - zs[0]), front
    shut = np.isnan(out[:, 1])
    if shut.all():
        out[:, 1] = 0.5 * (lo[2] + hi[2])
    elif shut.any():
        out[shut, 1] = np.interp(out[shut, 0], out[~shut, 0], out[~shut, 1])
    return out


def close_lips(points: np.ndarray) -> np.ndarray:
    """The points with the lips at rest just touching: the artists' mouths stand up to a millimetre open, a black line in a
    close-up. Both lips meet halfway, and the move fades out over the skin round them and into the mouth."""
    p = points.copy()
    m = np.asarray(data()["mask"]["lips"]) > 0.5
    wide = float(np.ptp(p[m, 0]))
    near = np.flatnonzero((np.abs(p - p[m].mean(0)) < np.array([0.8, 1.0, 0.7]) * wide).all(1) & _of_body())
    for _ in range(8):
        x, z, open_, front = lip_gap(p).T
        if open_.max() <= 0.0:
            break
        q = p[near]
        by = 0.5 * np.interp(q[:, 0], x, open_, left=0.0, right=0.0) + 2e-5
        by *= np.interp(q[:, 0], [x[0] - 0.1 * wide, x[0], x[-1], x[-1] + 0.1 * wide], [0.0, 1.0, 1.0, 0.0])
        up = q[:, 2] - np.interp(q[:, 0], x, z)
        deep = np.maximum(q[:, 1] - np.interp(q[:, 0], x, front), 0.0)
        p[near, 2] -= np.sign(up) * by * np.exp(-((up / (0.16 * wide)) ** 2) - (deep / (0.3 * wide)) ** 2)
    return p


def _of_body() -> np.ndarray:
    on = np.zeros(len(data()["points"]), bool)
    on[part_points("body")] = True
    return on


def carry_face(points: np.ndarray) -> np.ndarray:
    """(52, n, 3) the face shapes' moves on this person's face: each point's move goes through the affine map that takes
    the base face around it to this one, so a lid that closes there closes here."""
    d = data()
    ids = d["face_ids"]
    a, b = d["points"][ids], points[ids]
    w = np.exp(-0.5 * ((a[:, None] - a[None]) ** 2).sum(2) / CARRY**2).astype(np.float64)
    w /= w.sum(1, keepdims=True)
    ca, cb = w @ a, w @ b
    aa = np.einsum("ij,jk,jl->ikl", w, a, a, optimize=True) - np.einsum("ik,il->ikl", ca, ca)
    ba = np.einsum("ij,jk,jl->ikl", w, b, a, optimize=True) - np.einsum("ik,il->ikl", cb, ca)
    aa += 1e-7 * np.eye(3)
    m = np.linalg.solve(aa, np.swapaxes(ba + 1e-7 * np.eye(3), 1, 2)).swapaxes(1, 2)
    return np.einsum("nij,fnj->fni", m, d["face"], optimize=True)


# -- meshes ---------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _fine():
    """One Catmull-Clark step of everything but the lashes: (sparse map from the coarse points, quads, (q, 4, 2) corner
    coordinates, part of each quad). Vertices keep their coarse number, so ``map`` rows 0..14135 are the old points."""
    import scipy.sparse as sp

    d = data()
    names = list(d["part_names"])
    keep = np.isin(d["part"], [names.index(n) for n in ("body", "teeth", "tongue")])
    q, uv, part, n = d["quads"][keep], d["uv"][d["uv_quads"][keep]].astype(float), d["part"][keep], len(d["points"])
    nf = len(q)
    F = sp.csr_matrix((np.full(4 * nf, 0.25), (np.repeat(np.arange(nf), 4), q.ravel())), (nf, n))
    e = np.sort(np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2), 1)
    edges, back, count = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    back = back.ravel()
    ne = len(edges)
    mid = sp.csr_matrix((np.full(2 * ne, 0.5), (np.repeat(np.arange(ne), 2), edges.ravel())), (ne, n))
    of_edge = sp.csr_matrix((1.0 / count[back], (back, np.repeat(np.arange(nf), 4))), (ne, nf))  # mean of its faces
    inner = sp.diags((count == 2).astype(float))
    E = inner @ (0.5 * mid + 0.5 * (of_edge @ F)) + sp.diags((count != 2).astype(float)) @ mid
    val = np.bincount(edges.ravel(), minlength=n).astype(float)
    rim = np.zeros(n, bool)
    rim[edges[count != 2].ravel()] = True
    inv = sp.diags(1.0 / np.maximum(val, 1.0))
    at = sp.csr_matrix((np.ones(2 * ne), (edges.ravel(), np.repeat(np.arange(ne), 2))), (n, ne))
    nface = np.maximum(np.bincount(q.ravel(), minlength=n), 1)
    af = sp.csr_matrix((1.0 / nface[q.ravel()], (q.ravel(), np.repeat(np.arange(nf), 4))), (n, nf))
    smooth = inv @ (af @ F + 2.0 * (inv @ at @ mid)) + sp.diags(np.maximum(val - 3.0, 0.0) / np.maximum(val, 1.0))
    er = edges[count != 2]
    rows, cols = np.r_[er[:, 0], er[:, 1]], np.r_[er[:, 1], er[:, 0]]
    edge_rule = sp.csr_matrix((np.full(len(rows), 0.125), (rows, cols)), (n, n)) + 0.75 * sp.eye(n)
    used = np.zeros(n, bool)
    used[q.ravel()] = True
    V = sp.diags((used & ~rim).astype(float)) @ smooth + sp.diags((used & rim).astype(float)) @ edge_rule
    V = V + sp.diags((~used).astype(float))
    ev, fv = n + back.reshape(-1, 4), n + ne + np.arange(nf)
    um, uc = 0.5 * (uv + np.roll(uv, -1, 1)), uv.mean(1)
    quads = np.stack([np.stack([q[:, k], ev[:, k], fv, ev[:, k - 1]], 1) for k in range(4)], 1).reshape(-1, 4)
    corner = np.stack([np.stack([uv[:, k], um[:, k], uc, um[:, k - 1]], 1) for k in range(4)], 1).reshape(-1, 4, 2)
    return sp.vstack([V, E, F]).tocsr(), quads, corner, np.repeat(part, 4)


def triangles(quads: np.ndarray) -> np.ndarray:
    """(q, 4) quads as (2q, 3) triangles; (q, 4, 2) corner values as (2q, 3, 2)."""
    t = quads[:, [[0, 1, 2], [0, 2, 3]]]
    return t.reshape(2 * len(quads), 3, *quads.shape[2:])


def iris_angle(radius: float) -> float:
    """Half the angle the iris takes on an eyeball of ``radius``. An iris is the same 11.8 mm across at any age, and these bodies'
    eyeballs are larger than real ones: one share of them all made the irises 15 mm wide, a cartoon's eyes."""
    from .stores import LIMBUS

    return float(np.arcsin(LIMBUS / radius))


def eyeball(centre: np.ndarray, radius: float, iris: float, rings: int = 28, sides: int = 40):
    """A round eye looking along -Y with a cornea: (points, triangles, (t, 3, 2) coordinates). In the image the pupil is
    in the middle and the front takes most of the room."""
    th = np.pi * (np.linspace(0, 1, rings + 1)[1:] ** 1.25)
    ph = 2 * np.pi * np.arange(sides) / sides
    bulge = 1.0 + CORNEA * np.clip(1.0 - (th / (1.15 * iris)) ** 2, 0.0, 1.0)
    r = (radius * bulge)[:, None]
    s = np.sin(th)[:, None]
    ring = np.stack([r * s * np.cos(ph), -r * np.cos(th)[:, None] * np.ones_like(ph), r * s * np.sin(ph)], 2)
    p = np.concatenate([[[0.0, -radius * (1 + CORNEA), 0.0]], ring.reshape(-1, 3)]) + centre
    rho = 0.5 * eye_radius(th)[:, None]
    uv = np.concatenate([[[0.5, 0.5]], np.stack([0.5 + rho * np.cos(ph), 0.5 + rho * np.sin(ph)], 2).reshape(-1, 2)])
    a = 1 + np.arange(sides)
    b = 1 + (np.arange(sides) + 1) % sides
    tris = [np.stack([np.zeros(sides, int), a, b], 1)]
    for k in range(rings - 1):
        o, i = k * sides, (k + 1) * sides
        tris += [np.stack([a + o, a + i, b + i], 1), np.stack([a + o, b + i, b + o], 1)]
    t = np.concatenate(tris)
    return p, t, uv[t]


def eye_radius(theta):
    """How far from the image's middle (0..1) the angle ``theta`` from the pupil sits."""
    return 1.0 - (1.0 - np.asarray(theta) / np.pi) ** 2.2


def _umbrella(quads: np.ndarray, n: int):
    """(sparse mean of the neighbours, the points on an open edge)."""
    import scipy.sparse as sp

    e = np.sort(np.stack([quads, np.roll(quads, -1, 1)], 2).reshape(-1, 2), 1)
    edges, count = np.unique(e, axis=0, return_counts=True)
    i, j = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    m = sp.csr_matrix((np.ones(len(i)), (i, j)), (n, n))
    deg = np.asarray(m.sum(1)).ravel()
    return sp.diags(1.0 / np.maximum(deg, 1.0)) @ m, np.unique(edges[count == 1])


def quad_normals(p: np.ndarray, quads: np.ndarray) -> np.ndarray:
    f = np.cross(p[quads[:, 2]] - p[quads[:, 0]], p[quads[:, 3]] - p[quads[:, 1]])
    n = np.zeros_like(p)
    for k in range(4):
        for c in range(3):
            n[:, c] += np.bincount(quads[:, k], f[:, c], len(p))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _along(p, joints, a: str, b: str) -> np.ndarray:
    u = joints[b] - joints[a]
    return (p - joints[a]) @ u / (u @ u)


def covered(p: np.ndarray, W: np.ndarray, names: list[str], joints: dict) -> tuple[np.ndarray, np.ndarray]:
    """(shirt, shorts): the points under the base layer. ``W`` (n, J) weights, ``joints`` name -> place at rest."""
    of = {n: i for i, n in enumerate(names)}

    def share(*starts):
        return W[:, [i for n, i in of.items() if n.startswith(starts)]].sum(1)

    arm = share("l_uparm", "r_uparm", "l_lowarm", "r_lowarm", "l_wrist", "r_wrist")
    head = share("c_neck", "c_head", "c_jaw", "l_eye", "r_eye", "c_tongue")
    down = np.where(p[:, 0] > 0, _along(p, joints, "l_uparm", "l_lowarm"), _along(p, joints, "r_uparm", "r_lowarm"))
    leg = np.where(p[:, 0] > 0, _along(p, joints, "l_upleg", "l_lowleg"), _along(p, joints, "r_upleg", "r_lowleg"))
    neck = joints["c_neck"]
    size = np.linalg.norm(joints["c_neck"] - joints["root"])
    collar = p[:, 2] < neck[2] + 0.05 * size + 0.45 * (p[:, 1] - neck[1])  # lower in front than behind
    waist = joints["root"][2] + 0.10 * size
    hand = share("l_wrist", "r_wrist", "l_lowarm", "r_lowarm", "l_thumb", "r_thumb", "l_index", "r_index", "l_middle",
                 "r_middle", "l_ring", "r_ring", "l_pinky", "r_pinky")  # fmt: skip
    shirt = collar & (head < 0.9) & (hand < 0.5) & ((down < 0.5) | (arm < 0.5)) & (p[:, 2] >= waist - 0.22 * size)
    shorts = (p[:, 2] < waist) & (leg < 0.5) & (hand + arm < 0.5)
    return shirt, shorts

@dataclass
class Dressed:
    """A person's final mesh, every point a blend of the coarse ones."""

    points: np.ndarray
    tris: np.ndarray
    weights: np.ndarray  # (n, J)
    material: np.ndarray  # (t,) index into MATERIALS
    uv: np.ndarray  # (t, 3, 2)
    face_ids: np.ndarray  # the points the face shapes move
    face: np.ndarray  # (52, len(face_ids), 3)
    eyes: list  # (ids, centre, radius) per eye
    lids: list  # per eye: points that must stay outside it


MATERIALS = ("skin", "eyes", "teeth", "tongue", "shirt", "shorts")


def _spreader(x: np.ndarray, tris: np.ndarray, fixed: np.ndarray):
    """A function (values, distance) -> values evened out over about that distance along the surface; ``fixed`` points
    hold theirs. Cotangent weights, so close and wide meshing give the same result."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu

    n = len(x)
    i, j, c = [], [], []
    area = np.zeros(n)
    for k in range(3):
        a, b, o = tris[:, k], tris[:, (k + 1) % 3], tris[:, (k + 2) % 3]
        u, v = x[a] - x[o], x[b] - x[o]
        cr = np.linalg.norm(np.cross(u, v), axis=1)
        cot = np.clip((u * v).sum(1) / np.maximum(cr, 1e-14), 1e-3, 20.0)  # never negative: no overshoot
        i += [a, b]
        j += [b, a]
        c += [0.5 * cot, 0.5 * cot]
        area += np.bincount(o, cr / 6.0, n)
    w = sp.csr_matrix((np.concatenate(c), (np.concatenate(i), np.concatenate(j))), (n, n))
    lap = sp.diags(np.asarray(w.sum(1)).ravel()) - w
    inside = np.ones(n)
    inside[fixed] = 0.0
    known: dict = {}

    def spread(a, reach):
        if reach not in known:
            known[reach] = splu((sp.diags(np.where(inside > 0, area, 1.0)) + reach**2 * sp.diags(inside) @ lap).tocsc())
        m = np.where(inside > 0, area, 1.0)
        return known[reach].solve(a * (m[:, None] if a.ndim == 2 else m))

    return spread


def garment(p, quads, normal, W, under, trunk, gap: float, over: list):
    """A piece of cloth over the skin points ``under``: (points, quads, weights). On the ``trunk`` (0..1 a point) it keeps the broad form of the body and
    none of its detail (the skin below is not kept, so nothing can poke through), has even hems, folded back. ``over``: (points, normals, gap) of what shows
    under it and must stay under it."""
    import scipy.sparse as sp
    from scipy.spatial import KDTree

    q = quads[under[quads].all(1)]
    used = np.unique(q)
    lut = np.full(len(p), -1)
    lut[used] = np.arange(len(used))
    q = lut[q]
    skin, nrm, w, n = p[used], normal[used], W[used].copy(), len(used)
    rim = _umbrella(q, n)[1]
    e = np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2)
    _u, back, count = np.unique(np.sort(e, 1) @ np.array([n, 1]), return_inverse=True, return_counts=True)
    open_edge = e[count[back.ravel()] == 1]
    # even hems: the open edge slides along itself until its steps are gone, staying on the skin
    x = skin.copy()
    ij = np.r_[open_edge, open_edge[:, ::-1]]
    along = sp.csr_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), (n, n))[rim][:, rim]
    along = sp.diags(1.0 / np.asarray(along.sum(1)).ravel()) @ along
    tree = KDTree(p)
    edge = x[rim]
    for _ in range(40):
        edge = 0.5 * edge + 0.5 * (along @ edge)
        near = tree.query(edge)[1]
        edge -= np.einsum("ij,ij->i", edge - p[near], normal[near])[:, None] * normal[near]
    out = normal[tree.query(edge)[1]]
    hem = edge + (gap - HEM) * out
    spread = _spreader(skin, triangles(q), rim)
    reach = SPAN * np.ptp(p[:, 2]) / 1.7
    x[rim] = edge + gap * out

    def shaped(reach):
        y = spread(spread(x, reach), reach)
        way = spread(spread(nrm, reach), reach)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        for _ in range(3):  # what the spreading shrank comes back, again without the detail
            short = gap - np.einsum("ij,ij->i", y - skin, way)
            short[rim] = 0.0
            y += spread(spread(short, reach), reach)[:, None] * way
        return y

    far = np.clip(spread(np.clip(3.0 * trunk[used] - 1.0, 0.0, 1.0), 0.5 * reach), 0.0, 1.0)[:, None]
    x = far * shaped(reach) + (1.0 - far) * shaped(0.2 * reach)
    trees = [(KDTree(a), a, b, g) for a, b, g in over]
    for k in range(6):
        if k % 2 == 0 and k:
            x = spread(x, 0.15 * reach)
        for t, a, b, g in trees:
            i = t.query(x)[1]
            gone = x - a[i]
            up = np.einsum("ij,ij->i", gone, b[i])
            beside = np.linalg.norm(gone - up[:, None] * b[i], axis=1)
            push = np.where((beside < NEAR) & (up > -3 * NEAR), np.maximum(g - up, 0.0), 0.0)
            push[rim] = 0.0
            x += push[:, None] * b[i]
    x = spread(x, 0.1 * reach)
    w = np.maximum(spread(w, 0.4 * reach), 0.0)
    w /= w.sum(1, keepdims=True)
    fold = np.full(n, -1)
    fold[rim] = n + np.arange(len(rim))
    band = np.stack([open_edge[:, 1], open_edge[:, 0], fold[open_edge[:, 0]], fold[open_edge[:, 1]]], 1)
    return np.concatenate([x, hem]), np.concatenate([q, band]), np.concatenate([w, w[rim]])


def base_layer(p, quads, W, names, joints):
    """(skin quads left to show, [(points, quads, weights, material)], the skin points): a T-shirt and shorts. Skin deeper under them
    than a hem's width is dropped."""
    from scipy.spatial import KDTree

    shirt, shorts = covered(p, W, names, joints)
    normal = quad_normals(p, quads)
    ring, _ = _umbrella(quads, len(p))
    deep = (shirt | shorts).astype(float)
    for _ in range(3):  # three rings of skin stay under the hems
        deep = np.where((ring @ deep) > 0.999, deep, 0.0)
    show = ~(deep > 0.5)[quads].all(1)
    trunk = W[:, [i for i, n in enumerate(names) if n.startswith(("root", "c_spine"))]].sum(1)
    hips = min(joints[f"{s}_upleg"][2] - 0.35 * (joints[f"{s}_upleg"][2] - joints[f"{s}_lowleg"][2]) for s in "lr")
    left = np.unique(quads[show])
    bare = (p[left], normal[left])
    a = garment(p, quads, normal, W, shorts, np.where(p[:, 2] > hips, 1.0, trunk), SHORTS_GAP, [(*bare, SHORTS_GAP)])
    inner = a[0][: len(a[0]) - len(_umbrella(a[1], len(a[0]))[1])]  # without its folded edges
    b = garment(p, quads, normal, W, shirt, trunk, SHIRT_GAP, [(*bare, 0.7 * SHIRT_GAP), (inner, quad_normals(*a[:2])[: len(inner)], HEM)])
    tucked = p - TUCK * (shirt | shorts)[:, None] * normal  # the skin left under the hems lies a little deeper, so none comes through
    low = left[shorts[left]]  # between the thighs the skin's own way in runs along the cloth: there it goes in from the cloth
    out = quad_normals(*a[:2])[: len(inner)]
    tree = KDTree(inner)
    for _ in range(3):
        at = tree.query(tucked[low])[1]
        over = np.einsum("ij,ij->i", tucked[low] - inner[at], out[at]) + TUCK
        tucked[low] -= np.maximum(over, 0.0)[:, None] * out[at]
    return show, [(*b, 4), (*a, 5)], tucked


def dress_up(coarse: np.ndarray, W: np.ndarray, names: list[str], joints: dict, clothed: bool) -> Dressed:
    d = data()
    S, quads, corner, part = _fine()
    pn = list(d["part_names"])
    p, w = S @ coarse, S @ W
    body = part == pn.index("body")
    show = np.ones(len(quads), bool)
    shells: list = []
    if clothed:
        show_body, shells, p = base_layer(p, quads[body], w, names, joints)
        show[np.nonzero(body)[0][~show_body]] = False
    mats = np.select([part == pn.index("teeth"), part == pn.index("tongue")], [2, 3], 0)
    tris, uv, mat = [triangles(quads[show])], [triangles(corner[show])], [np.repeat(mats[show], 2)]
    face = carry_face(coarse)
    moves = np.zeros((len(face), len(coarse), 3))
    moves[:, d["face_ids"]] = face
    fine = np.stack([S @ m for m in moves])
    pts, ws, eyes = [p], [w], []
    n = len(p)
    ball = part_points("eye")
    for side, sign in (("l", 1), ("r", -1)):
        e = coarse[ball[d["points"][ball, 0] * sign > 0]]
        k = np.linalg.lstsq(np.c_[2 * e, np.ones(len(e))], (e**2).sum(1), rcond=None)[0]
        centre, radius = k[:3], float(np.sqrt(k[3] + k[:3] @ k[:3]))
        ep, et, eu = eyeball(centre, radius, iris_angle(radius))
        ew = np.zeros((len(ep), len(names)))
        ew[:, names.index(f"{side}_eye")] = 1.0
        eyes.append((np.arange(n, n + len(ep)), centre, radius))
        pts.append(ep), ws.append(ew), tris.append(et + n), uv.append(eu), mat.append(np.full(len(et), 1))
        n += len(ep)
    for x, q, sw, material in shells:
        pts.append(x), ws.append(sw), tris.append(triangles(q) + n)
        uv.append(np.full((2 * len(q), 3, 2), 0.5)), mat.append(np.full(2 * len(q), material))
        n += len(x)
    P, T, WW = np.concatenate(pts), np.concatenate(tris), np.concatenate(ws)
    used, inv = np.unique(T, return_inverse=True)  # what no triangle shows is not kept: no bare body hides in a package
    lut = np.full(len(P), -1)
    lut[used] = np.arange(len(used))
    size = np.linalg.norm(fine, axis=2).max(0)
    ids = np.nonzero((size > 1e-6) & (lut[: len(size)] >= 0))[0]
    from .face import LID_GAP
    from .person_eyes import clear

    lids = []
    skin_pts = np.unique(quads[body])
    for _i, c, r in eyes:
        near = skin_pts[np.linalg.norm(p[skin_pts] - c, axis=1) < 1.5 * r]
        x = P[near] - c  # the open lids lie over the clear cornea, which stands further out than the eyeball
        far = np.linalg.norm(x, axis=1)
        over = clear(r, np.arccos(np.clip(-x[:, 1] / far, -1.0, 1.0))) + LID_GAP
        P[near] += x * np.where(far > r, np.maximum(over / far, 1.0) - 1.0, 0.0)[:, None]
        lids.append(lut[near[lut[near] >= 0]])
    return Dressed(P[used], inv.reshape(-1, 3), WW[used], np.concatenate(mat), np.concatenate(uv), lut[ids], fine[:, ids],
                   [(lut[i], c, r) for i, c, r in eyes], lids)  # fmt: skip


# -- colours --------------------------------------------------------------------------------------------------------
def face_masks(coarse: np.ndarray) -> dict[str, np.ndarray]:
    """0..1 a coarse point: the artists' masks, and the parts of the face the skin tools ask for."""
    d = data()
    eyes = coarse[part_points("eye")]
    mid, half = eyes.mean(0), np.abs(eyes[:, 0]).mean()  # everything is measured in half eye distances
    x, z = np.abs(coarse[:, 0] - mid[0]) / half, (coarse[:, 2] - mid[2]) / half
    front = coarse[:, 1] < mid[1] + 1.2 * half

    def blob(at_x, at_z, wide, high):
        return np.exp(-(((x - at_x) / wide) ** 2) - ((z - at_z) / high) ** 2) * front

    return {**d["mask"], "nose_tip": blob(0.0, -1.35, 0.5, 0.42), "nose_bridge": 0.7 * blob(0.0, -0.55, 0.28, 0.5),
            "cheekbones": blob(1.35, -1.35, 0.75, 0.75), "brow": blob(0.6, 1.15, 1.0, 0.45),
            "hairline": blob(0.0, 2.2, 1.5, 0.35)}  # fmt: skip


def skin_source(coarse: np.ndarray, W: np.ndarray, names: list[str], joints: dict, spec: Spec, seed: int = 0):
    """The whole fine body as ``person_skin`` takes it."""
    from .person_skin import source

    S, quads, _corner, part = _fine()
    body = triangles(quads[part == list(data()["part_names"]).index("body")])
    used, inv = np.unique(body, return_inverse=True)
    to = S.tocsr()[used]
    masks = {k: to @ m for k, m in face_masks(coarse).items()}
    return source(to @ coarse, inv.reshape(-1, 3), names, [joints[n] for n in names], to @ W, masks, spec.age, 1.0 if spec.sex == "male" else -1.0, seed), used


def _eye_image(colour: str, iris_at: float, size: int = 1024) -> np.ndarray:
    from .skin_maps import value_noise

    y, x = np.mgrid[0:size, 0:size] / size - 0.5 + 0.5 / size
    r, a = 2.0 * np.hypot(x, y), np.arctan2(y, x)
    edge = eye_radius(iris_at)
    iris = np.array(EYE_COLOURS[colour], float)
    t = np.clip(r / edge, 0, 1)
    ray = value_noise(np.stack([4.0 * np.cos(a), 4.0 * np.sin(a), 0.8 * t], -1).reshape(-1, 3), 0.12, 3).reshape(size, size)
    ring = 1.0 - 0.62 * np.clip((t - 0.80) / 0.20, 0, 1) ** 1.5
    col = iris * ((0.62 + 0.75 * ray) * ring * (1.15 - 0.25 * t))[..., None]
    pupil = np.clip((0.40 - t) / 0.03 + 0.5, 0, 1)[..., None]
    col = col * (1 - pupil) + 6.0 * pupil
    far = np.clip((r - edge) / (1 - edge), 0, 1)[..., None]
    white = np.array([232, 226, 220.0]) * (1 - far) + np.array([206, 158, 148.0]) * far
    out = np.clip((r - edge) / 0.025 + 0.5, 0, 1)[..., None]
    return np.clip(col * (1 - out) + white * out, 0, 255).astype(np.uint8)


def _cloth_image(colour, size: int = 64) -> np.ndarray:
    return np.full((size, size, 3), np.round(255 * np.clip(np.asarray(colour, float), 0, 1)), np.uint8)


def look_of(mesh: Dressed, spec: Spec, colour: np.ndarray, size: int = 2048):
    """The person's materials as a body file's would be read (``look_read.FileLook``), for ``body_look.bake``. ``colour``:
    the fine body's own (n, 3) sRGB, which the live view shows; renders get their skin from ``person_skin.wear``."""
    from ..paint.core.texels import rasterize_uv

    from .look_read import FileLook, Material

    _S, quads, corner, part = _fine()
    d = data()
    body = part == list(d["part_names"]).index("body")
    t, tuv = triangles(quads[body]), triangles(corner[body])
    tx = rasterize_uv(t, tuv, size)
    c = np.einsum("nk,nkc->nc", tx.bary, colour[t[tx.tri]])
    img = np.tile(np.median(c, 0).astype(np.uint8), (size, size, 1))
    img[tx.row, tx.col] = np.clip(c, 0, 255)
    img = _spread(img, tx.row, tx.col)

    def mat(name, colour, rough):
        orm = np.full((4, 4, 3), (255, round(255 * rough), 0), np.uint8)
        return Material(name, colour, orm, np.full((4, 4), 255, np.uint8), None, True)

    mats = [mat("skin", img, 0.5), mat("eyes", _eye_image(spec.eyes, iris_angle(mesh.eyes[0][2])), 0.08), mat("teeth", _cloth_image((0.87, 0.83, 0.75)), 0.2),
            mat("tongue", _cloth_image((0.70, 0.36, 0.35)), 0.35), mat("shirt", _cloth_image(spec.shirt), 0.9),
            mat("shorts", _cloth_image(spec.shorts), 0.9)]  # fmt: skip
    uv = mesh.uv.copy()
    uv[..., 1] = 1.0 - uv[..., 1]
    return FileLook(mesh.material, uv, mats)


def _spread(img: np.ndarray, row, col, steps: int = 6) -> np.ndarray:
    """Colours run a few texels past the edges of the painted islands, so no seam shows the background."""
    done = np.zeros(img.shape[:2], bool)
    done[row, col] = True
    out = img.copy()
    for _ in range(steps):
        for ax, by in ((0, 1), (0, -1), (1, 1), (1, -1)):
            new = np.roll(done, by, ax) & ~done
            out[new] = np.roll(out, by, ax)[new]
            done |= new
    return out


# -- the character --------------------------------------------------------------------------------------------------
def build(name: str, spec: Spec, out_root: Path, look: bool = True, log=None) -> tuple[str, dict]:
    """Make the person and publish the package: (root layer, report)."""
    import json
    import zlib
    from dataclasses import asdict

    from .core.bodyrig.weights import strongest
    from .core.package import publish

    from . import body_look, face, person_skin
    from .import_body import build_character

    spec.__post_init__()  # (it may have been changed since it was made)
    d = data()
    coarse = shape(spec)
    solid = d["part"] != list(d["part_names"]).index("lashes")
    ch, report = build_character(name, coarse, triangles(d["quads"][solid]), log=log)
    names = list(ch.skeleton.joints)
    W = np.zeros((len(coarse), len(names)))
    np.add.at(W, (np.arange(len(coarse))[:, None], ch.body.joint_indices), ch.body.joint_weights)
    joints = {n: ch.skeleton.bind[i][:3, 3].copy() for i, n in enumerate(names)}
    # teeth and tongue ride the head: the face shapes open the jaw
    head, jaw = names.index("c_head"), [i for i, n in enumerate(names) if n.startswith(("c_jaw", "c_tongue"))]
    inside = np.unique(d["quads"][np.isin(d["part"], [list(d["part_names"]).index(n) for n in ("teeth", "tongue")])])
    W[inside] = 0.0
    W[inside, head] = 1.0
    W[:, head] += W[:, jaw].sum(1)
    W[:, jaw] = 0.0
    mesh = dress_up(coarse, W, names, joints, spec.base_layer)
    ji, jw = strongest(mesh.weights)
    ch.body = type(ch.body)(points=mesh.points, face_counts=np.full(len(mesh.tris), 3), face_indices=mesh.tris.ravel(),
                            joint_indices=ji, joint_weights=jw)  # fmt: skip
    for (_i, centre, _r), side in zip(mesh.eyes, "lr", strict=True):
        ch.skeleton.bind[names.index(f"{side}_eye")][:3, 3] = centre
        joints[f"{side}_eye"] = np.array(centre, float)  # the eyelids' skin is placed by it
    ch.source = "Body and face shapes: MakeHuman team, CC0. " + ch.source.replace("Imported body mesh (its own licence applies); ", "")
    pub = publish(ch, out_root, note=f"person, {spec.age:g} years")
    face.save(pub.path, [str(n) for n in d["face_names"]], mesh, cornea=True)
    (Path(pub.path).parent / "person.json").write_text(json.dumps(asdict(spec), indent=1), encoding="utf-8")
    if look:
        seed = zlib.crc32(name.encode())  # nobody shares moles or fingerprints with someone else
        src, used = skin_source(coarse, W, names, joints, spec, seed)
        skin = person_skin.recipe(spec.tone, spec.age, seed)
        colour = np.zeros((_fine()[0].shape[0], 3))
        colour[used] = person_skin.colours(src, skin)
        report["look"] = body_look.bake(pub.path, mesh.points, mesh.tris, look_of(mesh, spec, colour), spec.skin_mm or body_look.SKIN_MM,
                                        wear=lambda st: person_skin.wear(st, src, skin, spec.age, seed))  # fmt: skip
    report["points"] = len(mesh.points)
    return str(pub.path), report


def spec_of(package: str | Path) -> Spec | None:
    """Who a package was made as, or None when it isn't one of these people."""
    import json

    f = Path(package).parent / "person.json"
    if not f.is_file():
        return None
    try:
        got = json.loads(f.read_text(encoding="utf-8"))
        fields: dict[str, Any] = {**got, "shirt": tuple(got["shirt"]), "shorts": tuple(got["shorts"])}
        other = set(fields) - set(Spec.__dataclass_fields__)
        who = None if other else Spec(**fields)
    except (TypeError, KeyError, ValueError) as e:
        raise ValueError(f"{f}: damaged ({e})") from None
    if other:
        raise ValueError(f"{f}: made by another version of Orrastra; make this person again with new_person")
    return who


def whole_body(spec: Spec) -> tuple[np.ndarray, np.ndarray]:
    """(points, triangles) of the closed body a clothed person was made from, for the flesh simulation's set-up. The package
    itself keeps only what shows; this is not saved as a mesh."""
    d = data()
    skin = d["quads"][d["part"] == list(d["part_names"]).index("body")]
    used, lut = np.unique(skin, return_inverse=True)
    return shape(spec)[used], triangles(lut.reshape(skin.shape))
