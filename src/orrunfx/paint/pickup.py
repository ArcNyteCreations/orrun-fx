# SPDX-License-Identifier: GPL-3.0-or-later
"""Brushes that move the paint already there: smudge, soften and clone.

They are recorded like any other stroke (their dabs, a strength) and played back on every cook over whatever lies
under them then, so they follow edits to the shape and to the layers below. A stroke reads the picture as it is under
it (the layers below and its own layer so far) and lays what it makes over its own layer, so hiding the layer brings
the paint below back untouched.

The surface has no texel grid across bricks and facings, so all three work on the samples as points in space:

- smudge: dab by dab, the paint under a dab moves by the brush's step (as TextureCraft's pickup brush, Apache-2.0,
  does in UV space: github.com/storytold/texturecraft, crates/paint/src/pickup);
- clone: the paint under a dab is what lies at the same place about the source point;
- soften: neighbours average a few times over (heat spreading along the surface, so it never leaks through a wall).
"""

from __future__ import annotations

import numpy as np

from .quick import breathe

MANY = 1 << 18  # samples looked up at a time
OPS = ("smudge", "soften", "clone")
TOUCH = ("albedo", "roughness", "metal")  # what they move when a stroke names no channels
SPREAD = 0.35  # soften: how far paint spreads at full strength, in brush radii
WALL = -0.2  # two samples whose normals disagree more than this are two sides of a thin wall


def _query(tree, points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``tree.query`` as (n, k) arrays, some at a time: a whole object's takes seconds, and a newer change may wait."""
    d, i = np.empty((len(points), k)), np.empty((len(points), k), np.int64)
    for a in range(0, len(points), MANY):
        x, j = tree.query(points[a:a + MANY], k=k, workers=-1)
        d[a:a + MANY], i[a:a + MANY] = x.reshape(-1, k), j.reshape(-1, k)
        breathe()
    return d, i


class Near:
    """Reading paint between samples: ``at(points, normals)`` gives rows and weights of the samples near each point."""

    K = 6

    def __init__(self, positions: np.ndarray, normals: np.ndarray, spacing: float):
        from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

        self.p, self.n, self.h = positions, normals, max(float(spacing), 1e-12)
        self.tree = cKDTree(positions, balanced_tree=False, compact_nodes=False)  # built for one stroke: quick to build

    def at(self, points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = min(self.K, len(self.p))
        d, i = _query(self.tree, points, k)
        w = np.exp(-0.5 * (d / (0.5 * self.h)) ** 2 + 0.5 * (d[:, :1] / (0.5 * self.h)) ** 2)  # the nearest always counts
        side = (self.n[i] * normals[:, None]).sum(2) > WALL
        w = np.where(side | ~side.any(1, keepdims=True), w, 0.0)
        return i, w / np.maximum(w.sum(1, keepdims=True), 1e-300)


class Spread:
    """Averaging along the surface: each sample with its nearest neighbours, weighted by distance. ``steps`` passes
    spread paint about ``sigma`` metres."""

    K = 9

    def __init__(self, positions: np.ndarray, normals: np.ndarray, spacing: float, count: np.ndarray | None = None):
        """``count``: how much each one stands for (clumps of samples); None: the same."""
        from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

        k = min(self.K, len(positions))
        h = max(float(spacing), 1e-12)
        d, i = _query(cKDTree(positions), positions, k)
        w = np.exp(-0.5 * (d / (0.8 * h)) ** 2)
        w[(normals[i] * normals[:, None]).sum(2) <= WALL] = 0.0
        if count is not None:
            w *= count[i]
        w[:, 0] = np.maximum(w[:, 0], 1e-6)
        w /= w.sum(1, keepdims=True)
        self.i, self.w = i.astype(np.int32), w.astype(np.float32)
        self.var = float(np.median((w * d * d).sum(1)) / 2.0) if len(positions) else 0.0  # m^2 a pass, along each axis

    def steps(self, sigma: float) -> int:
        return max(1, int(round(sigma * sigma / self.var))) if self.var > 0 else 0

    def run(self, v: np.ndarray, steps: int) -> np.ndarray:
        for _ in range(steps):
            parts = []
            for a in range(0, max(len(v), 1), MANY):
                breathe()
                parts.append(np.einsum("nk,nkc->nc", self.w[a:a + MANY], v[self.i[a:a + MANY]]))
            v = np.concatenate(parts)
        return v


def _fall(d2: np.ndarray, r: float, hard: float) -> np.ndarray:
    """A round dab's coverage at squared distances (paint.slang ps_dabs)."""
    x = np.sqrt(d2) / max(r, 1e-9)
    hard = min(max(hard, 0.0), 0.999)
    t = np.clip((x - hard) / (1.0 - hard), 0.0, 1.0)
    return np.where(x >= 1.0, 0.0, 1.0 - t * t * (3.0 - 2.0 * t))


def reach(dabs: np.ndarray, src: np.ndarray | None, op: str) -> np.ndarray:
    """[x, y, z, reach] of all a stroke reads or writes: its dabs with the margin it reads past them, and its source."""
    r = dabs[:, 3:4]
    step = np.zeros((len(dabs), 1))
    if op == "smudge" and len(dabs) > 1:
        step[1:, 0] = np.linalg.norm(np.diff(dabs[:, :3], axis=0), axis=1)
    out = [np.concatenate([dabs[:, :3], r * (1.0 + (3.0 * SPREAD if op == "soften" else 0.25)) + step], 1)]
    if src is not None:
        out.append(np.concatenate([src[:, :3], r * 1.25], 1))
    return np.concatenate(out)


def play(samples, op: str, dabs: np.ndarray, src: np.ndarray | None, strength: float, look: dict) -> tuple[np.ndarray, dict]:
    """What one stroke makes of the paint ``look`` (channel -> (n, w)) under it: (coverage (n,), channel -> (n, w))."""
    n = len(samples)
    cov = np.zeros(n)
    names = list(look)
    widths = [look[c].shape[1] for c in names]
    P, N = samples.positions, samples.normals
    h = 2.0 * samples.median_radius
    balls = reach(dabs, src, op)
    lo, hi = (balls[:, :3] - balls[:, 3:]).min(0) - 2 * h, (balls[:, :3] + balls[:, 3:]).max(0) + 2 * h
    box = np.nonzero(((P >= lo) & (P <= hi)).all(1))[0]
    if len(box):  # just what lies in its reach, so that a cook of only some tiles sees the very same samples
        q, hit = P[box], np.zeros(len(box), bool)
        for b in balls:
            hit |= ((q - b[:3]) ** 2).sum(1) <= b[3] ** 2
        box = box[hit]
    if not len(box) or not len(dabs):
        return cov, look
    p, nn = P[box], N[box]
    C = np.concatenate([look[c][box] for c in names], 1).astype(np.float64)
    c = np.zeros(len(box))
    if op == "soften":
        sp = Spread(p, nn, h)
        for d in dabs:
            c = np.maximum(c, _fall(((p - d[:3]) ** 2).sum(1), d[3], d[4]) * d[5])
        if c.any():
            C = sp.run(C, min(sp.steps(SPREAD * strength * float(np.median(dabs[:, 3]))), 400)) if strength > 0 else C
    else:
        near = Near(p, nn, h)
        first = C.copy() if op == "clone" else None
        for k, d in enumerate(dabs):
            if op == "smudge" and k == 0:
                continue  # the brush is put down: it moves nothing yet
            at = np.array(near.tree.query_ball_point(d[:3], d[3]), np.int64)
            if not len(at):
                continue
            a = _fall(((p[at] - d[:3]) ** 2).sum(1), d[3], d[4]) * d[5] * strength
            if first is not None and src is not None:
                a = np.maximum(a - c[at], 0.0) / np.maximum(1.0 - c[at], 1e-12)  # one coat: the most any dab gives
                i, w = near.at(p[at] + (src[k, :3] - d[:3]), nn[at])
                got = (first[i] * w[:, :, None]).sum(1)
            else:
                i, w = near.at(p[at] - (d[:3] - dabs[k - 1, :3]), nn[at])
                got = (C[i] * w[:, :, None]).sum(1)
            C[at] += a[:, None] * (got - C[at])
            c[at] = np.maximum(c[at], a) if op == "smudge" else c[at] + a * (1.0 - c[at])
        if op == "smudge":  # C already holds the mix: what the stroke touched is laid down whole
            c = (c > 0).astype(np.float64)
        elif first is not None:
            c = (c > 0).astype(np.float64)
    cov[box] = c
    out, k = {}, 0
    for name, wd in zip(names, widths, strict=True):
        v = np.array(look[name], np.float64, copy=True)
        v[box] = C[:, k:k + wd]
        out[name] = v
        k += wd
    return cov, out


def meet(look: dict, made: list) -> tuple[np.ndarray, dict]:
    """One result for the copies a stroke's symmetry makes, all played on the same paint ``look``: where two of them
    meet, a mean weighted by how much each changes, so a stroke along the mirror line is not laid down twice."""
    if len(made) == 1:
        return made[0]
    cov = np.max([c for c, _ in made], 0)
    out = {}
    for ch, was in look.items():
        # what each would show over the paint, as a step from it; a soften's cover fades out, so it counts too
        cover = np.where(cov > 0, cov, 1.0)[:, None]
        steps = [(v[ch] - was) * (c[:, None] / cover) for c, v in made]
        w = [np.linalg.norm(s, axis=1, keepdims=True) for s in steps]
        total = np.sum(w, 0)
        out[ch] = was + sum(s * k for s, k in zip(steps, w, strict=True)) / np.where(total > 0, total, 1.0)
    return cov, out


def lay(painted: dict, alpha: dict, below: dict, cov: np.ndarray, new: dict) -> None:
    """Put ``new`` over a layer's own paint by ``cov`` so that the picture there becomes ``mix(picture, new, cov)``."""
    for c, v in new.items():
        a = alpha.get(c)
        if a is None:
            a, old = np.zeros(len(cov)), np.zeros_like(v)
        else:
            old = np.asarray(painted[c], np.float64).reshape(len(cov), -1)
        na = a + cov * (1.0 - a)
        got = (old * (a * (1.0 - cov))[:, None] + v * cov[:, None]) / np.where(na > 0, na, 1.0)[:, None]
        painted[c] = got if v.shape[1] == 3 else got[:, 0]
        alpha[c] = na


def looks(painted: dict, alpha: dict, below: dict, chans) -> dict:
    """The picture as a layer sees it: the paint below with the layer's own paint so far over it."""
    out = {}
    for c in chans:
        b = np.asarray(below[c], np.float64)
        b = b.reshape(len(b), -1)
        if c in alpha:
            b = b + alpha[c][:, None] * (np.asarray(painted[c], np.float64).reshape(len(b), -1) - b)
        out[c] = b
    return out
