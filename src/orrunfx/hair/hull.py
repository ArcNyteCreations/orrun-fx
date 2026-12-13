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


def hair_hull(frames, centre, body_radius: float, subdiv: int = 3, cone: float = 12.0, pad: float = 2e-3,
              smooth: int = 2):
    """(triangles (F, 3) int32, [(t, points (V, 3) float32), ...]) for ``frames`` = [(t, fibre points (..., 3))].

    ``body_radius``: the shell never goes inside this distance from ``centre`` (the scalp under thin hair);
    ``pad``: kept outside the outermost fibre points (their radius plus the cloth's gap); ``smooth``: passes of
    neighbour averaging on the radii (never pulled inside a fibre: the max with the raw radius is kept).
    """
    centre = np.asarray(centre, np.float64)
    V, F = icosphere(1.0, subdiv)
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int32)
    nbr = [set() for _ in range(len(V))]
    for a, b, c in F:
        nbr[a] |= {b, c}
        nbr[b] |= {a, c}
        nbr[c] |= {a, b}
    cos_c = np.cos(np.radians(cone))
    out = []
    for t, P in frames:
        P = np.asarray(P, np.float64).reshape(-1, 3) - centre
        r = np.linalg.norm(P, axis=1)
        keep = r > 1e-9
        d = P[keep] / r[keep, None]
        rr = r[keep]
        R = np.full(len(V), float(body_radius))
        for s in range(0, len(d), 4096):  # bounded memory: V x chunk
            dots = V @ d[s:s + 4096].T
            reach = np.where(dots >= cos_c, rr[None, s:s + 4096] * dots, 0.0)  # projected onto the direction
            R = np.maximum(R, reach.max(1, initial=0.0))
        R = R + pad
        raw = R.copy()
        for _ in range(smooth):
            R = np.maximum(raw, np.array([np.mean(R[list(n)]) for n in nbr]))
        out.append((float(t), (centre + V * R[:, None]).astype(np.float32)))
    return F, out
