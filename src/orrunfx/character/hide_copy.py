# SPDX-License-Identifier: GPL-3.0-or-later
"""A picture's own stones put on the same places of a body (docs/plans/stone-hide.md).

A few pins say which place of the picture is which place of the body. They give the view the picture was taken from; what is
left over between them is evened out by a smooth warp. Then each stone's outline goes along that view onto the skin."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import stones as S
from .hide import Body

GRAZING = 0.22  # skin turned further from the view than that shows its stones too squeezed to copy
LANDMARKS = ("left eye", "right eye", "nose tip", "chin", "brow", "left temple", "right temple")
NEEDED = 4


def landmarks(b: Body) -> dict[str, np.ndarray]:
    """Places on the front of a head everyone can point at in a picture. Left and right are the person's own."""
    eyes = {s: b.at(f"{s}_eye") for s in "lr"}
    mid = 0.5 * (eyes["l"] + eyes["r"])
    apart = np.linalg.norm(eyes["l"] - eyes["r"])
    head = b.points[b.share("c_head", "c_jaw", "l_eye", "r_eye") > 0.5]
    x, y, z = (head - mid).T

    def front(near, score):
        p = head[near]
        if not len(p):
            raise ValueError("this body's face can't be found: pin its places by hand")
        return p[np.argmax(score[near])]

    nose = front((np.abs(x) < 0.12 * apart) & (z < 0) & (z > -1.1 * apart), -y)
    drop = nose[2] - mid[2]
    chin = front((np.abs(x) < 0.12 * apart) & (z < 2.0 * drop) & (z > -2.6 * apart), -y - 0.8 * z)
    brow = front((np.abs(x) < 0.12 * apart) & (np.abs(z - 0.55 * apart) < 0.1 * apart), -y)
    out = {"nose tip": nose, "chin": chin, "brow": brow}
    for s, word in (("l", "left"), ("r", "right")):
        way = np.sign(eyes[s][0] - mid[0])
        q = head - eyes[s]
        near = np.hypot(q[:, 0], q[:, 2]) < 0.12 * apart
        out[f"{word} eye"] = front(near, -y)
        out[f"{word} temple"] = front((np.abs(z - 0.35 * apart) < 0.12 * apart) & (np.abs(y - (eyes[s][1] - mid[1]) - 0.35 * apart) < 0.25 * apart), way * x)
    return out


@dataclass
class View:
    """The view a picture was taken from: u = f (R x)_xy / (1 + p (R x)_z), after moving ``mid`` to the origin; pixels, y down."""

    turn: np.ndarray  # rows: right, down, away
    mid: np.ndarray
    scale: float  # pixels a metre at the middle
    near: float  # 1 / distance to the camera; 0: from afar
    at: np.ndarray  # pixels of the middle

    def __call__(self, x: np.ndarray) -> np.ndarray:
        q = (np.asarray(x, float) - self.mid) @ self.turn.T
        return self.at + self.scale * q[:, :2] / (1 + self.near * q[:, 2:])

    def rays(self, u: np.ndarray, back: float) -> tuple[np.ndarray, np.ndarray]:
        """(starts ``back`` metres before the middle, unit directions) through pixels ``u``."""
        a = (np.asarray(u, float) - self.at) / self.scale
        # points at depth z of the ray: a (1 + near z)
        start = np.concatenate([a * (1 - self.near * back), np.full((len(a), 1), -back)], 1)
        way = np.concatenate([a * self.near, np.ones((len(a), 1))], 1)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        return start @ self.turn + self.mid, way @ self.turn


def _turn(v: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(v).as_matrix()


def fit(pins: np.ndarray) -> View:
    """The view in which the body's pins come out on the picture's."""
    from scipy.optimize import least_squares

    u, x = pins[:, :2], pins[:, 2:]
    mid, at = x.mean(0), u.mean(0)
    size = np.sqrt(((x - mid) ** 2).sum(1).mean())
    wide = np.sqrt(((u - at) ** 2).sum(1).mean())
    if size < 1e-4 or wide < 1:
        raise ValueError("the pins lie on top of each other: spread them over the face")
    front = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # seen from the front (-Y), z up

    def view(v) -> View:
        return View(_turn(v[:3]) @ front, mid, float(np.exp(v[3])) * wide / size, float(np.clip(v[4], 0, 2)) * 0.5, at + v[5:7] * wide)

    def off(v):
        # few pins say little of how near the camera was: 0.7 m unless they do
        return np.concatenate([((view(v)(x) - u) / wide).ravel(), [0.02 * (v[4] - 1.4), *(0.01 * v[:3])]])

    best = None
    for yaw in (0.0, 0.7, -0.7, 1.4, -1.4):
        got = least_squares(off, [0, yaw, 0, 0.0, 1.0, 0, 0], x_scale=[1, 1, 1, 1, 1, 1, 1], max_nfev=200)
        if best is None or got.cost < best.cost - 1e-9:
            best = got
    out = view(best.x)
    miss = np.linalg.norm(out(x) - u, axis=1).max() / wide
    if miss > 0.6:
        raise ValueError("those pins don't fit one view of this body: check that each is the same place in the picture and on the body (left and right are the person's own)")
    return out


def _warp(src: np.ndarray, dst: np.ndarray):
    """A smooth map of the plane with ``src`` going to ``dst`` (thin plates), nearly exactly."""
    from scipy.interpolate import RBFInterpolator

    size = max(float(np.ptp(src, axis=0).max()), 1e-9)
    move = RBFInterpolator(src / size, dst - src, kernel="thin_plate_spline", smoothing=1e-4)
    lo, hi = src.min(0), src.max(0)

    def go(u):
        held = np.clip(u, lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))  # past the pins it stays as it is there
        return u + move(held / size)

    return go


def copied(b: Body, pattern: dict, how: dict, seed: int = 0) -> S.Stones:
    """The pattern's stones where its picture shows them on the body, and on the side it doesn't show, mirrored."""
    from scipy.spatial import KDTree

    from .hide_make import _smooth_normals
    from .skin_surface import MeshDistance

    pins = np.asarray(how["pins"], float)
    view = fit(pins)
    warp = _warp(pins[:, :2], view(pins[:, 2:]))
    at = np.array([s["at"] for s in pattern["stones"]], float)
    r = np.array([s["r"] for s in pattern["stones"]], float)
    colour = np.array([s["colour"] for s in pattern["stones"]], float)
    n = len(at)
    ring = (at[:, None] + S.AROUND[None] * r[..., None]).reshape(-1, 2)
    mesh = MeshDistance(b.points, b.tris)
    back = 0.3

    def onto(u):
        o, d = view.rays(warp(u), back)
        t, f, w = mesh.ray(o, d, 3 * back)
        ok = np.asarray(f) >= 0
        f, w = np.where(ok, f, 0), np.asarray(w, float)
        nn = _smooth_normals(b, f, w)
        p = o + np.where(ok, t, 0)[:, None] * d
        return p, nn, ok & (np.einsum("ij,ij->i", nn, d) < -GRAZING), t

    c, up, ok, depth = onto(at)
    if not how["neck"]:
        ok &= b.share("c_head", "c_jaw")[KDTree(b.points).query(c)[1]] > 0.5
        try:
            face = landmarks(b)
        except ValueError:
            pass  # (not our skeleton, or no face to find)
        else:
            ok &= c[:, 2] > face["chin"][2] - 0.1 * (face["brow"][2] - face["chin"][2])
    rim, _n, on, far = onto(ring)
    rim, on, far = rim.reshape(n, S.SIDES, 3), on.reshape(n, S.SIDES), far.reshape(n, S.SIDES)
    half = r.mean(1) / view.scale
    on &= np.abs(far - depth[:, None]) < 2.5 * half[:, None]  # not what lies behind the edge of a cheek
    ok &= on.mean(1) > 0.7
    if not ok.any():
        raise ValueError("none of the picture's stones fall on this body: check the pins")
    c, up, rim, on, colour = c[ok], up[ok], rim[ok], on[ok], colour[ok]
    fr = S.frames(up, np.broadcast_to(view.turn[1], c.shape))
    q = np.einsum("nij,nkj->nki", fr, rim - c[:, None])
    out = np.zeros((len(c), S.SIDES))
    for k in range(len(c)):
        a = np.arctan2(q[k, on[k], 1], q[k, on[k], 0])
        # over a bend the skin is longer than its shadow on the flat
        rad = np.linalg.norm(q[k, on[k]], axis=1)
        o = np.argsort(a)
        out[k] = np.interp(S.ANGLES, a[o], rad[o], period=2 * np.pi)
    rng = np.random.default_rng(seed + 77)
    if how["mirror"]:
        c, fr, out, colour = _mirrored(b, mesh, c, fr, out, colour, how["vary"], rng)
    m = len(c)
    area = S.area_of(out)
    asp, turn = S.shape_of(out)
    gap = 0.5 * pattern["gap"] * float(np.median(2 * np.sqrt(area / np.pi)))
    long = np.stack([np.cos(turn)[:, None] * fr[:, 0] + np.sin(turn)[:, None] * fr[:, 1], np.cos(turn)[:, None] * fr[:, 1] - np.sin(turn)[:, None] * fr[:, 0], fr[:, 2]], 1)
    cell, _line = S.cells(c, long, asp, 1.6 * area, 0.5 * area, gap)
    cell = S.turned(cell, turn)
    cell = np.minimum(np.maximum(cell, 1.04 * out + 0.5 * gap), _between(c, fr, out))
    return S.Stones(c, fr, np.minimum(out, 0.98 * cell), cell, how["height"] * np.sqrt(area / np.pi), np.zeros((m, 3)), colour, rng.integers(1, 1 << 31, m), np.full(m, -1))


def _between(c, fr, out) -> np.ndarray:
    """How far each cell may go: halfway from its own rim to a neighbour's, along the line between their middles."""
    from scipy.spatial import KDTree

    n = len(c)
    most = np.full((n, S.SIDES), np.inf)
    if n < 2:
        return most
    k = min(12, n - 1)
    at = KDTree(c).query(c, k + 1)[1][:, 1:]
    for j in range(k):
        o = at[:, j]
        same = np.einsum("ni,ni->n", fr[:, 2], fr[o, 2]) > 0
        d = c[o] - c
        flat = np.einsum("nij,nj->ni", fr[:, :2], d)
        long = np.linalg.norm(d, axis=1)
        way = flat / np.maximum(np.linalg.norm(flat, axis=1), 1e-12)[:, None]
        mine = _support(out, way)
        back = np.einsum("nij,nj->ni", fr[o, :2], -d)
        theirs = _support(out[o], back / np.maximum(np.linalg.norm(back, axis=1), 1e-12)[:, None])
        to = np.clip(mine + 0.5 * (long - mine - theirs), 0.15 * long, 0.85 * long)
        facing = way @ S.AROUND.T
        with np.errstate(divide="ignore", invalid="ignore"):
            most = np.minimum(most, np.where((facing > 1e-6) & same[:, None], to[:, None] / facing, np.inf))
    return most


def _support(out: np.ndarray, way: np.ndarray) -> np.ndarray:
    """How far an outline reaches in a direction."""
    return (np.einsum("ka,na->nk", S.AROUND, way) * out).max(1)


def _mirrored(b: Body, mesh, c, fr, out, colour, vary: float, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """With the stones the other side has no room of its own for."""
    from scipy.spatial import KDTree

    from .hide_make import _smooth_normals

    x0 = b.joints["c_head"][0] if "c_head" in b.joints else 0.0
    flip = np.array([-1.0, 1, 1])
    m = c * flip + [2 * x0, 0, 0]
    size = out.mean(1)
    k = min(6, len(c))
    far, at = (a.reshape(len(m), k) for a in KDTree(c).query(m, k))
    free = (far > 0.95 * (size[at] + size[:, None])).all(1)
    p, f, w = mesh.closest(m[free])
    good = np.linalg.norm(p - m[free], axis=1) < 0.012  # nobody is quite even
    who = np.nonzero(free)[0][good]
    if not len(who):
        return c, fr, out, colour
    p, nn = np.asarray(p, float)[good], _smooth_normals(b, np.asarray(f)[good], np.asarray(w, float)[good])
    f2 = S.frames(nn, fr[who, 0] * flip)
    r = out[who][:, -np.arange(S.SIDES) % S.SIDES]  # the other hand
    a = rng.uniform(0, 2 * np.pi, (len(who), 3))
    r = r * (1 + vary * sum(np.sin((j + 2) * S.ANGLES[None] + a[:, j, None]) / (j + 1.5) for j in range(3)))
    pick = colour[rng.integers(0, len(colour), len(who))]
    tint = colour[who] + vary * 2 * (pick - colour[who])
    return np.concatenate([c, p]), np.concatenate([fr, f2]), np.concatenate([out, r]), np.concatenate([colour, np.clip(tint, 0, 1)])
