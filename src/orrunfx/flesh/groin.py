# SPDX-License-Identifier: GPL-3.0-or-later
"""Male genitals, when a body's mesh has them: where the skin stands out in front of the thighs below the pubic bone, and
which tissue is theirs. They are passive soft tissue that hangs from the pelvis. Found from the shape alone; a smooth body has
none, and nothing is added to it."""

from __future__ import annotations

import numpy as np

from .breast import Chest, _smooth
from .geom import sample

STANDS = (0.015, 0.025)  # [m] how far the midline stands in front of the thighs beside it: none of it counts, all of it does
WIDE = 0.055  # [m] half width of the region
BELOW = 0.16  # [m] how far under the pubic bone it is looked for


class Groin:
    """``shapes``: fitted bones; ``skin`` (n, 3), ``faces``: the character's own, facing -Y. ``sure`` 0..1: does it have them."""

    def __init__(self, shapes: dict, skin, faces):
        hips = np.concatenate([np.asarray(shapes[f"{s} hip bone"][0], float) for s in ("Left", "Right")])
        pubis = hips[np.abs(hips[:, 0]) < 0.02]
        self.sure = 0.0
        if not len(pubis):
            return
        (self.front, self.low), self.top = np.quantile(pubis[:, 1:], 0.02, axis=0), float(np.quantile(pubis[:, 2], 0.98))
        q, y = Chest._front(sample((np.asarray(skin, float), np.asarray(faces)), 400000), 0.10, self.low - BELOW, self.top)
        x, stands = np.abs(q[:, 0]), []
        for z in np.unique(q[:, 1][q[:, 1] < 0.5 * (self.low + self.top)]):
            row = q[:, 1] == z
            mid, side = y[row & (x < 0.02)], y[row & (x > 0.05) & (x < 0.09)]
            if len(mid) and len(side):
                stands.append(side.min() - mid.min())
        if stands:
            self.sure = float(_smooth((max(stands) - STANDS[0]) / (STANDS[1] - STANDS[0])))

    def near(self, p, links) -> np.ndarray:
        """0..1: how much each point is theirs. ``links`` (m, 2): which points hang together, by which a thigh that only lies
        close by is told apart."""
        p = np.asarray(p, float)
        if not self.sure:
            return np.zeros(len(p))
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        x, down = np.abs(p[:, 0]), np.maximum(self.low - p[:, 2], 0)
        wall = self.front - 0.005 + 0.6 * down  # the body behind them: the pubic bone, then back toward the seat
        w = _smooth((WIDE - x) / 0.015) * _smooth((self.top - p[:, 2]) / 0.02) * _smooth((wall - p[:, 1]) / 0.012) * (down < BELOW)
        free = (w > 0) & (down > 0.01)  # below the bone: what hangs, and the thighs beside it
        e = np.asarray(links)
        e = e[free[e].all(1)]
        of = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(p), len(p))), directed=False)[1]
        mid = np.unique(of[free & (x < 0.01)])
        return self.sure * np.where(free & ~np.isin(of, mid), 0.0, w)

    def tissue(self, t: dict) -> dict:
        """``t`` (tissue.build's arrays, with "breast") with a third column in "breast", and their nodes carried by the pelvis
        alone: the skin's own weights would have the thighs drag them along."""
        from .shapes import PARTS

        tet = t["tet"]
        w = self.near(t["x"], np.concatenate([tet[:, [0, 1]], tet[:, [0, 2]], tet[:, [0, 3]]]))
        share = w[tet].mean(1) * (np.asarray(t["muscle"]) < 0) * (1 - np.minimum(t["breast"].sum(1), 1))
        out = {"breast": np.c_[t["breast"], share].astype(np.float32)}
        if share.any():
            pelvis = np.eye(len(PARTS))[PARTS.index("pelvis")]
            out["carry"] = ((1 - w)[:, None] * t["carry"] + w[:, None] * pelvis).astype(t["carry"].dtype)
        return out
