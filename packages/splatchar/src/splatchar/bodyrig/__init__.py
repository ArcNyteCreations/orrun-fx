# SPDX-License-Identifier: GPL-3.0-or-later
"""Our skeleton and skin weights for a finished body mesh that has neither (docs/plans/import-body-rig.md).

``rig_mesh(points, faces)`` finds the joints from the body's own shape and returns weights for its own points. The
mesh is only read: the wrapped template is a measuring tool and is thrown away."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .landmarks import NotABody

__all__ = ["NotABody", "RiggedMesh", "rig_mesh"]

SAMPLES = 40000
HAND = 0.13  # of the height: skin this near a hand's longest finger is sampled more densely
REACH_BODY, REACH_HAND = 0.03, 0.008  # metres on a 1.72 m body
SOFTEN = 0.02  # metres: how far armpit and groin weights are spread
SOFTEN_HAND = 0.003  # the same for the webs between the fingers, where copied weights jump from finger to finger
BALLS = ("l_uparm", "r_uparm", "l_upleg", "r_upleg")
KNUCKLES = tuple(f"{s}_{f}1" for s in "lr" for f in ("thumb", "index", "middle", "ring", "pinky"))
WORST_HAND = 0.003  # the same for each hand (good hands: under 0.7 mm; a closed one: over 30 mm)
MISSING = 0.02  # metres: a part of the template this far from the body has no counterpart in it
SQUASHED = 0.7  # size of a part against the rest of the body, both against the template (whole bodies: 0.9 to 1.15)
PARTS = {"head": ("c_head",), **{f"{side} {part}": (f"{s}_{j}",) for s, side in (("l", "left"), ("r", "right"))
         for part, j in (("upper arm", "uparm"), ("forearm", "lowarm"), ("thigh", "upleg"), ("lower leg", "lowleg"),
                         ("foot", "ball"))}}  # fmt: skip
WORST_FIT = 0.012  # metres: 90th percentile gap between body and template above which the fit is refused


@dataclass
class RiggedMesh:
    joints: list[str]
    parents: list[int]
    bind: np.ndarray  # (J, 4, 4) our joints in this body
    joint_indices: np.ndarray  # (n, 8)
    joint_weights: np.ndarray
    sizes: np.ndarray  # (J,) length of each joint's bone against the template's
    report: dict = field(default_factory=dict)
    skin: np.ndarray | None = None  # our template's skin laid on this body, for checks
    skin_faces: np.ndarray | None = None


def rig_mesh(points: np.ndarray, faces: np.ndarray, log=None) -> RiggedMesh:
    """``points`` (n, 3) metres, Z up, facing -Y, left on +X; ``faces`` (m, 3). Raises ``NotABody``."""
    from scipy.spatial import cKDTree

    from . import fit as F
    from .landmarks import find_tips
    from .mesh import Surface, components, sample, weld
    from .register import bone_sizes, place_joints, register
    from .template import template
    from .weights import soften, strongest, transfer

    p0 = np.asarray(points, np.float64)
    f0 = np.asarray(faces, np.int64).reshape(-1, 3)
    if not len(f0) or not np.isfinite(p0).all():
        raise NotABody("the mesh has no triangles or holds broken numbers")
    v, f, back = weld(p0, f0, 1e-5)
    if inside_out(v, f):
        f = f[:, ::-1]
    piece = components(f, len(v))
    # the skin is the tallest piece (hair, eyes, teeth and lashes are pieces of their own)
    tall = np.full(piece.max() + 1, -np.inf)
    low = np.full(piece.max() + 1, np.inf)
    np.maximum.at(tall, piece, v[:, 2])
    np.minimum.at(low, piece, v[:, 2])
    big = int(np.argmax(np.where(np.bincount(piece[f[:, 0]], minlength=len(tall)) > 0, tall - low, -np.inf)))
    ff = f[piece[f[:, 0]] == big]
    used = np.unique(ff)
    lut = np.full(len(v), -1)
    lut[used] = np.arange(len(used))
    mv, mf = v[used], lut[ff]
    if np.ptp(mv[:, 2]) < 0.8 * np.ptp(v[np.unique(f), 2]):
        raise NotABody("the body is in separate pieces that do not touch; join head, body, arms and legs first")
    h = float(np.ptp(mv[:, 2]))
    if not 0.4 < h < 3.0:
        raise NotABody(f"the body is {h:.3g} m tall; set its scale so it is in metres")
    t = template()
    own = _template_tips()
    tips = find_tips(mv, mf)
    near = np.zeros(len(mv), bool)
    for tip in tips.hands.values():
        near |= np.linalg.norm(mv - mv[tip[0]], axis=1) < HAND * h
    q, qn = sample(mv, mf, SAMPLES, np.where(near, 6.0, 1.0))
    at = cKDTree(mv).query(q)[1]
    qh = near[at]
    fitted = F.fit(t, mv, tips, own, q, qn, qh, tips.part[at], log=log)
    if len(fitted.notes):
        raise NotABody("; ".join(fitted.notes) + ". The hands must be open, fingers apart, not touching the body")
    dom = np.take_along_axis(t.ji, t.jw.argmax(1)[:, None], 1)[:, 0]
    hand = np.array([any(k in n for k in ("wrist", "thumb", "index", "middle", "ring", "pinky")) for n in t.names])[dom]
    k = h / 1.7262
    target = Surface(mv, mf)
    skin = register(fitted.points, t.faces, target, np.where(hand, REACH_HAND, REACH_BODY) * k)
    src = Surface(skin, t.faces)
    _, _, d, _ = src.closest(q, qn)
    p90, trunk = float(np.percentile(d, 90)), float(np.percentile(d[~qh], 90))
    if trunk > WORST_FIT * k:  # the hands are judged on their own below
        raise NotABody(f"our body does not fit this one ({1000 * trunk:.0f} mm off at the 90th percentile)")
    _whole(t, skin, target, k)
    hands = _hand_gaps(mv, mf, d, q, qh)
    bad = [side for side, gap in hands.items() if gap > WORST_HAND * k]
    if bad:
        raise NotABody(f"the {' and '.join(bad)} hand does not fit ({1000 * max(hands.values()):.0f} mm off). "
                       "The hands must be open, fingers apart, not touching the body")  # fmt: skip
    joints, turned = place_joints(t, fitted.points, fitted.joints, fitted.turned, skin)
    W, matched = transfer(src, t.dense_weights(), v, f, 0.01 * k)
    W = soften(v, f, W, _folds(t, W, BALLS), SOFTEN * k)
    W = soften(v, f, W, _folds(t, W, KNUCKLES), SOFTEN_HAND * k)
    ji, jw = strongest(W)
    bind = t.bind.copy()
    bind[:, :3, :3] = turned @ t.bind[:, :3, :3]
    bind[:, :3, 3] = joints
    report = {
        "height_m": h, "points": len(p0), "fit_median_mm": 1000 * float(np.median(d)), "fit_p90_mm": 1000 * p90,
        "hand_fit_p90_mm": 1000 * float(np.percentile(d[qh], 90)), "filled_share": float(1 - matched.mean()),
        "pieces": int(piece.max() + 1),
    }  # fmt: skip
    return RiggedMesh(list(t.names), [int(x) for x in t.parents], bind, ji[back], jw[back],
                      bone_sizes(t, joints, skin), report, skin, t.faces)  # fmt: skip


def inside_out(v: np.ndarray, f: np.ndarray) -> bool:
    """Whether the triangles are wound so that their fronts face into the body."""
    a, b, c = (v[f[:, k]] - v[f[0, 0]] for k in range(3))
    return bool(np.einsum("ij,ij->", a, np.cross(b, c)) < 0)


def _hand_gaps(mv, mf, d, q, qh) -> dict[str, float]:
    """90th percentile gap between body and fitted template over the skin near each hand, metres."""
    side = q[:, 0] > np.median(mv[np.unique(mf), 0])
    return {n: float(np.percentile(d[qh & s], 90)) if (qh & s).any() else np.inf
            for n, s in (("left", side), ("right", ~side))}  # fmt: skip


def _whole(t, skin: np.ndarray, body, k: float) -> None:
    """Refuses a body with a missing part: the fit pulls the template to whatever is there, so the part is either far
    from any skin (a leg) or squashed (the head, pressed onto the neck)."""
    from .mesh import face_normals

    dom = np.take_along_axis(t.ji, t.jw.argmax(1)[:, None], 1)[:, 0]
    _, _, gap, _ = body.closest(skin, np.zeros_like(skin))
    lost, size = [], {}
    for part, joints in PARTS.items():
        on = np.isin(dom, [i for i, n in enumerate(t.names) if n.startswith(joints)])
        faces = t.faces[on[t.faces].all(1)]
        area = [np.linalg.norm(face_normals(p, faces), axis=1).sum() for p in (skin, t.points)]
        size[part] = np.sqrt(area[0] / area[1])
        if np.median(gap[on]) > MISSING * k:
            lost.append(part)
    usual = np.median(list(size.values()))
    lost += [part for part in PARTS if part not in lost and size[part] < SQUASHED * usual]
    if lost:
        raise NotABody(f"the body has no {', '.join(lost)}")


def _folds(t, W: np.ndarray, joints) -> np.ndarray:
    """(n,) 0..1: skin that moves with one of ``joints`` or blends across it."""
    from .template import ring_weights

    R = ring_weights(W, t.below)[:, [t.index(j) for j in joints]]
    return np.clip((R.max(1) - 0.05) / 0.3, 0.0, 1.0)


_TIPS = []


def _template_tips():
    from .landmarks import find_tips
    from .template import template

    if not _TIPS:
        t = template()
        _TIPS.append(find_tips(t.points, t.faces))
    return _TIPS[0]
