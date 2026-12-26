# SPDX-License-Identifier: GPL-3.0-or-later
"""The grown hand's skin from a template: MakeHuman's hand (MPFB2, CC0; ``data/grown_hand_skin.npz``) registered to
the grown bones (docs/characters/grown/README.md, "Skin template").

The per-bone tissue field could not make one hand (webs as rods, beaded fingers, a seam at the palm: judges
2026-12-15, 3/10). Film builds the other way round: the skin is a sculpted template and the anatomy is fitted
inside it. Here the template is moved onto each member's grown bones:

1. **Palm**: a similarity map (Procrustes on the wrist, the four knuckles and the thumb's base), then a stretch
   along and across the hand so its length and breadth follow the member's bones.
2. **Forearm**: the palm's map, turned about the wrist so the forearm lies along the grown forearm (-x).
3. **Digits**: each segment of the template's digit turned onto the grown segment (the shortest turn after the
   palm's map) and stretched along it to the grown length; its girth keeps the palm's scale.
4. The template's own skin weights blend those maps (linear blend of the moved points), so joints bend smoothly.
5. **Bones stay inside**: skin within ``SKIN`` of a bone is pushed out (``GrownHand.keep_off_bones``).

The open forearm cut is closed with a flat cap (fan to its centre), so the skin is a closed surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "grown_hand_skin.npz"
PALM_JOINTS = ("wrist", "index1", "middle1", "ring1", "pinky1", "thumb1")


@dataclass
class SkinTemplate:
    v: np.ndarray  # (V, 3) template vertices, metres, MakeHuman's frame
    f: np.ndarray  # (F, 3) triangles (open at the forearm cut)
    cut: np.ndarray  # (C,) the cut's boundary loop
    joints: dict  # grown-hand joint name -> (3,) template position
    elbow: np.ndarray
    w: np.ndarray  # (V, P) part weights
    parts: list

    @classmethod
    def load(cls, path: str | Path = DATA) -> SkinTemplate:
        d = np.load(path)
        names = [str(n) for n in d["joint_names"]]
        return cls(
            d["v"].astype(np.float64),
            d["f"].astype(np.int64),
            d["cut"].astype(np.int64),
            dict(zip(names, d["joints"].astype(np.float64), strict=False)),
            d["elbow"].astype(np.float64),
            d["w"].astype(np.float64),
            [str(p) for p in d["parts"]],
        )


def _similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """4x4 similarity (rotation, uniform scale, translation) taking points a onto b (Umeyama)."""
    ca, cb = a.mean(0), b.mean(0)
    A, B = a - ca, b - cb
    U, S, Vt = np.linalg.svd(B.T @ A)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (A**2).sum()
    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = cb - s * R @ ca
    return M


def _apply(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ M[:3, :3].T + M[:3, 3]


def _turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest rotation taking unit vector a onto unit vector b."""
    v = np.cross(a, b)
    c = float(a @ b)
    if c < -1 + 1e-9:
        raise ValueError("opposite directions")
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _segment_map(a0, b0, a1, b1) -> np.ndarray:
    """4x4 map taking segment a0->b0 onto a1->b1: turned (shortest) and stretched along it only."""
    d0, d1 = b0 - a0, b1 - a1
    l0, l1 = np.linalg.norm(d0), np.linalg.norm(d1)
    u0 = d0 / l0
    S = np.eye(3) + (l1 / l0 - 1.0) * np.outer(u0, u0)
    L = _turn(u0, d1 / l1) @ S
    M = np.eye(4)
    M[:3, :3] = L
    M[:3, 3] = a1 - L @ a0
    return M


def register(
    joints: dict, tpl: SkinTemplate | None = None, breadth: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The template moved onto a grown hand's joints (name -> position, hand frame: x along the hand, origin at the
    wrist). ``breadth``: the hand breadth (m, across knuckles II-V, ANSUR's caliper) the palm is widened or narrowed
    to, and thickened in proportion (default: the template's own). Returns (vertices (V + 1, 3), closed
    triangles, cap mask (V + 1,): the cut loop and the cap's centre)."""
    tpl = tpl or SkinTemplate.load()
    v = _register(joints, tpl, 1.0)
    if breadth is not None:
        v = _register(joints, tpl, breadth / _breadth(v, joints, tpl))
    # close the cut with a fan to its centre
    c = v[tpl.cut].mean(0)
    n = len(v)
    loop = tpl.cut
    cap = np.stack([loop, np.roll(loop, -1), np.full(len(loop), n)], 1)
    f = np.vstack([tpl.f, cap[:, ::-1] if _cap_flipped(v, tpl.f, loop) else cap])
    cap_mask = np.zeros(n + 1, bool)
    cap_mask[loop] = True
    cap_mask[n] = True
    return np.vstack([v, c]), f, cap_mask


def _register(joints: dict, tpl: SkinTemplate, girth: float) -> np.ndarray:
    """The template's vertices moved onto the joints, the palm's breadth and thickness times ``girth``."""
    tj = tpl.joints
    src = np.array([tj[j] for j in PALM_JOINTS])
    dst = np.array([joints[j] for j in PALM_JOINTS])
    P = _similarity(src, dst)
    # stretch along (x) and across (y) the hand so the knuckles land where the bones put them
    q = _apply(P, src)
    sx = float(np.dot(q[1:5, 0], dst[1:5, 0]) / max(np.dot(q[1:5, 0], q[1:5, 0]), 1e-12))
    sy = float(
        np.dot(q[1:5, 1] - q[1:5, 1].mean(), dst[1:5, 1] - dst[1:5, 1].mean())
        / max(((q[1:5, 1] - q[1:5, 1].mean()) ** 2).sum(), 1e-12)
    )
    sy = float(np.clip(sy, 0.8, 1.25)) * girth
    sx = float(np.clip(sx, 0.8, 1.25))
    yc = float(dst[1:5, 1].mean())
    St = np.diag([sx, sy, np.sqrt(sx * sy / girth) * girth, 1.0])
    St[1, 3] = yc * (1.0 - sy)
    P = St @ P
    maps = {"palm": P}
    # forearm: turn about the wrist so the template's forearm runs along -x
    w = _apply(P, tj["wrist"][None])[0]
    e = _apply(P, tpl.elbow[None])[0]
    R = _turn((e - w) / np.linalg.norm(e - w), np.array([-1.0, 0.0, 0.0]))
    F = np.eye(4)
    F[:3, :3] = R
    F[:3, 3] = joints["wrist"] - R @ w
    maps["forearm"] = F @ P
    for d in ("thumb", "index", "middle", "ring", "pinky"):
        names = [f"{d}1", f"{d}2", f"{d}3", f"{d}_null"]
        for s in range(3):
            a0, b0 = _apply(P, np.array([tj[names[s]], tj[names[s + 1]]]))
            a1, b1 = joints[names[s]], joints[names[s + 1]]
            maps[f"{d}{s + 1}"] = _segment_map(a0, b0, a1, b1) @ P
    v = np.zeros_like(tpl.v)
    for k, part in enumerate(tpl.parts):
        wk = tpl.w[:, k : k + 1]
        if wk.any():
            v += wk * _apply(maps[part], tpl.v)
    return v


def _breadth(v: np.ndarray, joints: dict, tpl: SkinTemplate) -> float:
    """Hand breadth across knuckles II-V (thumb skin left out), as ``orrunfx.character.grown_hand.measure``."""
    xk = 0.5 * (joints["index1"][0] + joints["pinky1"][0])
    thumb = tpl.w[:, [tpl.parts.index(f"thumb{s}") for s in (1, 2, 3)]].sum(1) > 0.5
    sec = v[(np.abs(v[:, 0] - xk) < 0.002) & ~thumb]
    return float(np.ptp(sec[:, 1]))


def _cap_flipped(v, f, loop) -> bool:
    """Whether the fan (loop[i], loop[i+1], centre) would face against the mesh's own winding."""
    a, b = int(loop[0]), int(loop[1])
    hit = (f == a) & (np.roll(f, -1, axis=1) == b)
    return bool(hit.any())  # the mesh already has edge a->b, so the cap must run b->a


CLEAR = 0.002  # soft tissue and skin the template keeps over every bone (thinnest real cover: knuckles, nail bed)


def _edges(f: np.ndarray) -> np.ndarray:
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return np.unique(np.sort(e, 1), axis=0)


def _smooth_field(x: np.ndarray, e: np.ndarray, rounds: int) -> np.ndarray:
    """Spread a per-vertex field over the mesh (each round: half towards the mean of the neighbours)."""
    n = len(x)
    cnt = np.bincount(e.ravel(), minlength=n).astype(np.float64)[:, None]
    for _ in range(rounds):
        acc = np.zeros_like(x)
        np.add.at(acc, e[:, 0], x[e[:, 1]])
        np.add.at(acc, e[:, 1], x[e[:, 0]])
        x = 0.5 * x + 0.5 * acc / np.maximum(cnt, 1)
    return x


def clear_bones(
    hand,
    v: np.ndarray,
    f: np.ndarray,
    world=None,
    least: float = CLEAR,
    fixed=None,
    rounds: int = 40,
    spread: int = 4,
    skip=("radius", "ulna"),
    h: float = 0.0001,
) -> np.ndarray:
    """Skin moved out until no bone comes nearer than ``least``: each round, the push each vertex needs (along its
    nearest bone's distance gradient) is spread over its neighbours (``spread`` smoothing rounds, then scaled
    back so the deepest point gets its full push), so the skin swells smoothly over a bone instead of tenting."""
    x = np.asarray(v, np.float64).copy()
    e = _edges(f)
    X = hand.bone_transforms(world)
    names = [b for b in hand.bones if b not in skip]
    for _ in range(rounds):
        D = np.stack([hand.bone_distance(b, x, X[b]) for b in names], 1)
        k = D.argmin(1)
        d = D[np.arange(len(x)), k]
        need = least - d
        if need.max() <= 1e-5:
            break
        push = np.zeros_like(x)
        for i in np.unique(k[need > 0]):
            sel = np.nonzero((k == i) & (need > 0))[0]
            p = x[sel]
            b = names[i]
            g = np.stack(
                [
                    (hand.bone_distance(b, p + dv, X[b]) - hand.bone_distance(b, p - dv, X[b])) / (2 * h)
                    for dv in np.eye(3) * h
                ],
                1,
            )
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            push[sel] = g * need[sel, None]
        sm = _smooth_field(push, e, spread)
        mag = np.linalg.norm(push, axis=1)
        smag = np.linalg.norm(sm, axis=1)
        gain = np.max(mag[mag > 0] / np.maximum(smag[mag > 0], 1e-12))
        step = sm * min(gain, 2.0)
        if fixed is not None:
            step[fixed] = 0.0
        x += step
    return x


def _lap(x: np.ndarray, e: np.ndarray) -> np.ndarray:
    n = len(x)
    cnt = np.bincount(e.ravel(), minlength=n).astype(np.float64)[:, None]
    acc = np.zeros_like(x)
    np.add.at(acc, e[:, 0], x[e[:, 1]])
    np.add.at(acc, e[:, 1], x[e[:, 0]])
    return acc / np.maximum(cnt, 1) - x


def relax(v: np.ndarray, f: np.ndarray, fixed=None, smooth: int = 3, rounds: int = 12) -> np.ndarray:
    """The registered template evened out: ``smooth`` Taubin steps over the whole skin (smooths the blend of the
    part maps without shrinking it), then plain Laplacian steps over any triangle turned back against its corners
    (and two rings round it) until none is left. ``fixed`` vertices stay."""
    from .hand import _folded

    x = np.asarray(v, np.float64).copy()
    e = _edges(f)
    keep = np.zeros(len(x), bool) if fixed is None else np.asarray(fixed, bool)
    for _ in range(smooth):
        for k in (0.5, -0.53):
            d = k * _lap(x, e)
            d[keep] = 0.0
            x += d
    for _ in range(rounds):
        bad = _folded(x, f)
        if not bad.any():
            break
        on = np.zeros(len(x), bool)
        on[f[bad].ravel()] = True
        for _r in range(2):
            on[e[on[e[:, 0]], 1]] = True
            on[e[on[e[:, 1]], 0]] = True
        on &= ~keep
        for _k in range(3):
            x[on] += 0.5 * _lap(x, e)[on]
    return x
