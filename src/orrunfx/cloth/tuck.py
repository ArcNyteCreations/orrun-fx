# SPDX-License-Identifier: GPL-3.0-or-later
"""The drawn skin under a fitted outfit gives way to it, as flesh does under a sleeve.

Where a pose closes on cloth (an armpit, a hand on a hip) the solver lets the flesh give so the cloth has room
(solvers/skin_folds.py). Drawn as the skeleton alone puts it, that skin would come through the cloth. So each point that the
outfit covers is drawn just beneath the cloth over it, wherever the cloth lies at that moment: a cape that lifts or a coat that
opens shows the skin as it is."""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp

UNDER = 0.004  # [m] the drawn skin stays this far beneath the cloth's middle: its half thickness, and what smoothing it moves
DEEP = 0.04  # [m] skin is drawn back by this much at most: more brings it out through the cloth on the far side of a crease,
SHARE = 0.6  # and at most this share of the body's thickness there
EVEN, ROUNDS = 6, 2
GRAZES = 0.012  # [m] skin that would give more than this is looked at twice
REACH = 0.4  # [m] cloth this far out over the skin still covers it


@wp.kernel
def _first(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), start: wp.array(dtype=wp.float32), far: wp.float32,
           out: wp.array(dtype=wp.float32)):  # fmt: skip
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, x[i] - n[i] * start[i], n[i], start[i] + far)
    out[i] = -1.0
    if q.result:  # ty: ignore[missing-attribute]
        out[i] = q.t  # ty: ignore[missing-attribute]


def _hits(x: np.ndarray, n: np.ndarray, start: np.ndarray, far: float, cloth: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Along each point's normal, from ``start`` beneath it to ``far`` above it: how far to the first cloth (-1: none)."""
    at: Any = wp.array(cloth.astype(np.float32), dtype=wp.vec3, device="cpu")
    mesh = wp.Mesh(points=at, indices=wp.array(tris.astype(np.int32).ravel(), dtype=wp.int32, device="cpu"))
    out = wp.zeros(len(x), dtype=wp.float32, device="cpu")
    wp.launch(_first, dim=len(x), device="cpu", outputs=[out],
              inputs=[mesh.id, wp.array(x.astype(np.float32), dtype=wp.vec3, device="cpu"), wp.array(n.astype(np.float32), dtype=wp.vec3, device="cpu"),
                      wp.array(start.astype(np.float32), dtype=wp.float32, device="cpu"), far])  # fmt: skip
    return out.numpy().astype(float)


@wp.kernel
def _through(both: wp.uint64, x: wp.array(dtype=wp.vec3), d: wp.vec3, skin: wp.int32, within: wp.float32,
             out: wp.array(dtype=wp.int32)):  # fmt: skip
    i = wp.tid()
    q = wp.mesh_query_ray(both, x[i], d, 10.0)
    out[i] = -1
    if q.result and q.face < skin:  # ty: ignore[missing-attribute]
        # cloth inside the body: the ray meets it before it comes out of the skin again (an arm held in front of a cloak is no fault)
        behind = wp.mesh_query_ray(both, x[i] + d * (q.t + 1.0e-4), d, within)  # ty: ignore[missing-attribute]
        if behind.result and behind.face >= skin:  # ty: ignore[missing-attribute]
            out[i] = q.face  # ty: ignore[missing-attribute]


def comes_through(skin: np.ndarray, tris: np.ndarray, cloth: np.ndarray, cloth_tris: np.ndarray, x: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The skin triangle that each ray from ``x`` along ``d`` sees lying in front of cloth it should be under (-1: none)."""

    def mesh(p, t):
        return wp.Mesh(points=wp.array(p.astype(np.float32), dtype=wp.vec3, device="cpu"),
                       indices=wp.array(t.astype(np.int32).ravel(), dtype=wp.int32, device="cpu"))  # fmt: skip

    both = mesh(np.concatenate([skin, cloth]), np.concatenate([tris, cloth_tris + len(skin)]))
    out = wp.zeros(len(x), dtype=wp.int32, device="cpu")
    wp.launch(_through, dim=len(x), device="cpu", outputs=[out],
              inputs=[both.id, wp.array(x.astype(np.float32), dtype=wp.vec3, device="cpu"), wp.vec3(*map(float, d)), len(tris), DEEP + 0.02])  # fmt: skip
    return out.numpy()


def _beneath(rest: np.ndarray, x: np.ndarray, n: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``d`` without what no cloth over the point asks for: a sleeve that lies in the far side of a wrist is deep beneath the skin of
    this side, and yet right under that skin there, which gives way to it."""
    deep = np.flatnonzero(d > GRAZES)
    if not len(deep):
        return d
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    at = x[deep] - n[deep] * (d[deep] - UNDER)[:, None]
    far, i = cKDTree(x).query(at, k=12)
    own = np.linalg.norm(rest[i] - rest[deep][:, None], axis=2) < 1.5 * DEEP  # the same limb, not what the pose closed on it across a crease
    far = np.where(own | ((n[i] * n[deep][:, None]).sum(2) > -0.5), far, np.inf)
    out = d.copy()
    out[deep[far.min(1) < 0.5 * (d[deep] - UNDER)]] = 0.0
    return out


class Tuck:
    """What one person's outfit covers, worked out once from how it hangs at rest."""

    def __init__(self, rest: np.ndarray, tris: np.ndarray, cloth: np.ndarray, cloth_tris: np.ndarray):
        from ..solvers import skin_folds as S

        self.rest, self.tris = np.asarray(rest, float), np.asarray(tris, int)
        n = S._normals(rest, self.tris)
        self.under = np.flatnonzero(_hits(rest, n, np.zeros(len(rest)), REACH, cloth, cloth_tris) >= 0.0)
        seen = S.outermost(rest, self.tris)
        thick = S._cast(S._through, rest, n, seen)
        self.over = S.layers(rest, self.tris, S.LAYER)  # base clothes and the skin in them go together
        for a, b in (self.over.T, self.over[:, ::-1].T):
            np.maximum.at(thick, a, thick[b].copy())
        for _ in range(3):  # rolled edges and skin inside base clothes see no thickness of their own
            np.maximum.at(thick, self.tris.ravel(), np.repeat(thick[self.tris].max(1), 3))
        self.most = np.minimum(SHARE * thick, DEEP)
        self.ease = S.easing(rest, self.tris, self.over)
        self.near = S._neighbours(len(rest), self.tris, self.over)
        self.count = np.maximum(np.diff(self.near.indptr), 1)[:, None]

    def __call__(self, x: np.ndarray, cloth: np.ndarray, cloth_tris: np.ndarray) -> np.ndarray:
        """The skin ``x`` (V, 3) with what the cloth lies in drawn back beneath it."""
        from ..solvers.skin_folds import _normals

        if not len(self.under) or not len(cloth_tris):
            return x
        out, given, k = np.array(x, float), np.zeros(len(x)), self.under
        n = _normals(out, self.tris)
        for _ in range(EVEN):  # inwards as the skin lies: the rolled edge of a base layer faces up or down
            n = n + self.near @ n / self.count
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        for _ in range(ROUNDS):  # moved, a point has other cloth over it
            d, room = np.zeros(len(x)), np.maximum(self.most - given, 0.0)
            t = _hits(out[k], n[k], room[k], UNDER, cloth, cloth_tris)
            d[k] = np.where(t >= 0.0, room[k] + UNDER - t, 0.0)
            d = _beneath(self.rest, out, n, d)
            if float(np.max(d)) < 2e-4:
                break
            d = np.minimum(self.ease(d), room + UNDER)
            out -= n * d[:, None]
            given += d
        return out.astype(x.dtype) if given.any() else x


def of_outfit(scene, name: str) -> Tuck | None:
    """The tuck for what a character wears, or None: no outfit, or one not fitted yet."""
    from . import worn

    got, r = worn.worn(scene, name), worn.record_of(scene, name)
    c = None if r is None else worn.person(scene, r)
    if got is None or c is None:
        return None
    return Tuck(*worn.at_rest(c), got[0], got[1])


def drawn(sim, name: str, x: np.ndarray) -> np.ndarray:
    """A character's skin as it is drawn now: ``x`` itself unless they wear a fitted outfit. World metres."""
    from . import worn

    scene, cloth = getattr(sim, "scene", None), sim.solvers.get("cloth")  # (a baked frame has no scene: its skin was kept as drawn)
    r = None if scene is None else worn.record_of(scene, name)
    if scene is None or cloth is None or r is None or not r["fit"]:
        return x
    held = sim.__dict__.setdefault("_tucks", {})
    key = (name, r["fit"]["key"])
    if key not in held:
        held[key] = of_outfit(scene, name)
    tuck = held[key]
    if tuck is None or len(tuck.most) != len(x):
        return x
    pts, tris, n = [], [], 0
    for g in scene.garments:
        if g.name in r["pieces"] and g.name in cloth.objects:
            p = np.asarray(cloth.positions(g.name), float)
            pts.append(p)
            tris.append(np.asarray(cloth.triangles(g.name), int) + n)
            n += len(p)
    if not pts:
        return x
    now, last = np.concatenate(pts), held.get(name)  # a view is drawn again far oftener than the cloth moves
    if last is None or last[0].dtype != x.dtype or not np.array_equal(last[0], x) or not np.array_equal(last[1], now):
        last = held[name] = (x.copy(), now, tuck(x, now, np.concatenate(tris)))
    return last[2]
