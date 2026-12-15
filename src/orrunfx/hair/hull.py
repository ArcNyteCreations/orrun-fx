# SPDX-License-Identifier: GPL-3.0-or-later
"""The hair's volume as a closed mesh with fixed topology, one set of points per frame (docs/HAIR.md, H7c-2).

For cloth solvers that cannot take forces mid-frame (ZOZO runs whole frames and needs its colliders when its
session is built), hair pushes back in two passes over the shot: pass 1 runs the cloth with the hair one way;
the hair's hull is baked for every frame here; pass 2 reruns the cloth with that hull as one more animated
collider.

The hull is a star-shaped shell about ``centre`` (the head): an icosphere whose every vertex sits, along its
direction, just outside the farthest fibre point within ``cone`` degrees of it, and never inside the body's own
radius there. So it is closed, keeps its triangles every frame, has no zero-area triangles, and wraps grooms
that are star-shaped about the centre (heads, manes, bodies of fur); a strand that curls back behind itself is
wrapped by its outermost turn.
"""

from __future__ import annotations

import numpy as np

from .gate import icosphere


class HairHull:
    """The shell's fixed topology (an icosphere of ``subdiv``) and its points for one set of fibre points.

    ``cone``: degrees around each vertex direction whose fibre points it must clear; ``pad``: kept outside the
    outermost fibre points (their radius plus the cloth's gap); ``smooth``: passes of neighbour averaging on the
    radii (never pulled inside a fibre: the max with the raw radius is kept)."""

    def __init__(self, subdiv: int = 3, cone: float = 12.0, pad: float = 2e-3, smooth: int = 2):
        V, F = icosphere(1.0, subdiv)
        self.V = np.asarray(V, np.float64)
        self.triangles = np.asarray(F, np.int32)
        nbr = [set() for _ in range(len(self.V))]
        for a, b, c in self.triangles:
            nbr[a] |= {b, c}
            nbr[b] |= {a, c}
            nbr[c] |= {a, b}
        k = max(len(n) for n in nbr)
        self._nbr = np.array([sorted(n) + [-1] * (k - len(n)) for n in nbr], np.int64)
        self._nbr_ok = self._nbr >= 0
        self._nbr_count = self._nbr_ok.sum(1)
        self._cos = float(np.cos(np.radians(cone)))
        self.pad = float(pad)
        self.smooth = int(smooth)

    def points(self, P, centre, body_radius: float) -> np.ndarray:
        """(V, 3) float32: the shell around fibre points ``P`` (..., 3), star-shaped about ``centre`` and never
        inside ``body_radius`` from it (the scalp under thin hair)."""
        centre = np.asarray(centre, np.float64)
        P = np.asarray(P, np.float64).reshape(-1, 3) - centre
        r = np.linalg.norm(P, axis=1)
        keep = r > 1e-9
        d = P[keep] / r[keep, None]
        rr = r[keep]
        R = np.full(len(self.V), float(body_radius))
        for s in range(0, len(d), 4096):  # bounded memory: V x chunk
            dots = self.V @ d[s:s + 4096].T
            reach = np.where(dots >= self._cos, rr[None, s:s + 4096] * dots, 0.0)  # projected onto the direction
            R = np.maximum(R, reach.max(1, initial=0.0))
        R = R + self.pad
        raw = R.copy()
        for _ in range(self.smooth):
            R = np.maximum(raw, np.where(self._nbr_ok, R[self._nbr], 0.0).sum(1) / self._nbr_count)
        return (centre + self.V * R[:, None]).astype(np.float32)


def hull_centre(roots, body=None, body_pos=None, body_rot=None) -> tuple[np.ndarray, float]:
    """(centre, body radius) of a groom's shell: the body's distance-field box centre (moved with the body when
    ``body_pos``/``body_rot`` xyzw are given) or the roots' mean, and 98% of the nearest root's distance."""
    roots = np.asarray(roots, np.float64).reshape(-1, 3)
    if body is not None:
        centre = np.asarray(body.origin, np.float64) + body.voxel * (np.asarray(body.values.shape) - 1) / 2.0
        if body_pos is not None and body_rot is not None:
            x, y, z, w = (float(c) for c in body_rot)
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            centre = np.asarray(body_pos, np.float64) + R @ centre
    else:
        centre = roots.mean(0)
    return centre, 0.98 * float(np.linalg.norm(roots - centre, axis=1).min())


def roots_centre(roots) -> tuple[np.ndarray, float]:
    """(centre, floor radius) of a live shell from the roots alone: the sphere that fits them best (a scalp's,
    a furred body's), or their mean when they lie too flat to fit one. The body's own box centre is no guide: a
    whole character's skin wired in as the body puts it in the chest, and the shell would wrap the torso."""
    R = np.asarray(roots, np.float64).reshape(-1, 3)
    mean = R.mean(0)
    span = float(np.linalg.norm(R.max(0) - R.min(0)))
    centre = mean
    if len(R) >= 4 and span > 0.0:
        A = np.c_[2.0 * (R - mean), np.ones(len(R))]
        b = ((R - mean) ** 2).sum(1)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        c = mean + sol[:3]
        if np.isfinite(c).all() and np.linalg.norm(c - mean) < span:
            centre = c
    return centre, 0.98 * float(np.linalg.norm(R - centre, axis=1).min())


def hair_hull(frames, centre, body_radius: float, subdiv: int = 3, cone: float = 12.0, pad: float = 2e-3,
              smooth: int = 2):
    """(triangles (F, 3) int32, [(t, points (V, 3) float32), ...]) for ``frames`` = [(t, fibre points (..., 3))].

    ``body_radius``: the shell never goes inside this distance from ``centre`` (the scalp under thin hair);
    ``pad``: kept outside the outermost fibre points (their radius plus the cloth's gap); ``smooth``: passes of
    neighbour averaging on the radii (never pulled inside a fibre: the max with the raw radius is kept).
    """
    h = HairHull(subdiv, cone, pad, smooth)
    return h.triangles, [(float(t), h.points(P, centre, body_radius)) for t, P in frames]
