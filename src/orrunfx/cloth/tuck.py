# SPDX-License-Identifier: GPL-3.0-or-later
"""The drawn skin under a fitted outfit gives way to it, as flesh does under a sleeve.

Where a pose closes on cloth (an armpit, a hand on a hip) the solver lets the flesh give so the cloth has room
(solvers/skin_folds.py). Drawn as the skeleton alone puts it, that skin would come through the cloth. So each point that the
outfit covers is drawn just beneath the cloth over it, wherever the cloth lies at that moment: a cape that lifts or a coat that
opens shows the skin as it is."""

from __future__ import annotations

import numpy as np

UNDER = 0.004  # [m] the drawn skin stays this far beneath the cloth's middle: its half thickness, and what smoothing it moves
DEEP = 0.04  # [m] skin is drawn back by this much at most: more brings it out through the cloth on the far side of a crease,
SHARE = 0.6  # and at most this share of the body's thickness there
EVEN, ROUNDS = 6, 2
GRAZES = 0.012  # [m] skin that would give more than this is looked at twice
ASLANT = 3.0  # cloth met beneath a point is over it if it lies no nearer to other skin than this part of the way
INSIDE = 0.05  # skin from which no more than this share of all directions leads out of the body lies inside it
REACH = 0.4  # [m] cloth this far out over the skin still covers it


def comes_through(skin: np.ndarray, tris: np.ndarray, cloth: np.ndarray, cloth_tris: np.ndarray, x: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The skin triangle that each ray from ``x`` along ``d`` sees lying in front of cloth it should be under (-1: none)."""
    from .tuck_rays import comes_through as seen

    return seen(skin, tris, cloth, cloth_tris, x, d, DEEP + 0.02)


def depth(points: np.ndarray, body: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """How deep each point lies inside the closed body (negative: how far outside)."""
    from .tuck_rays import depth as deep

    return deep(points, body, tris)


def _beneath(x: np.ndarray, tris: np.ndarray, n: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``d`` without what no cloth over the point asks for. Straight beneath a cheek there is a scarf too, under the jaw, and beneath
    one side of a wrist the sleeve on its other side: such cloth lies outside the body, or just under other skin, which gives way to it."""
    deep = np.flatnonzero(d > GRAZES)
    if not len(deep):
        return d
    far = d[deep] - UNDER
    out = d.copy()
    out[deep[far > ASLANT * depth(x[deep] - n[deep] * far[:, None], x, tris) + 0.5 * GRAZES]] = 0.0
    return out


class Tuck:
    """What one person's outfit covers, worked out once from how it hangs at rest."""

    def __init__(self, rest: np.ndarray, tris: np.ndarray, cloth: np.ndarray, cloth_tris: np.ndarray):
        from ..solvers import skin_folds as S
        from .tuck_rays import hits, ways_out

        self.rest, self.tris = np.asarray(rest, float), np.asarray(tris, int)
        n = S._normals(rest, self.tris)
        self.under = np.flatnonzero(hits(rest, n, np.zeros(len(rest)), REACH, cloth, cloth_tris) >= 0.0)
        # not the lining of the mouth: cloth under the chin lies beneath it too, and it would take the lips and cheeks along
        self.under = self.under[ways_out(rest[self.under], n[self.under], rest, self.tris) > INSIDE]
        seen = S.outermost(rest, self.tris)
        self.seen = seen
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
        from .tuck_rays import hits

        if not len(self.under) or not len(cloth_tris):
            return x
        out, given, k = np.array(x, float), np.zeros(len(x)), self.under
        n = _normals(out, self.tris)
        for _ in range(EVEN):  # inwards as the skin lies: the rolled edge of a base layer faces up or down
            n = n + self.near @ n / self.count
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        for _ in range(ROUNDS):  # moved, a point has other cloth over it
            d, room = np.zeros(len(x)), np.maximum(self.most - given, 0.0)
            t = hits(out[k], n[k], room[k], UNDER, cloth, cloth_tris)
            d[k] = np.where(t >= 0.0, room[k] + UNDER - t, 0.0)
            d = _beneath(out, self.seen, n, d)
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
