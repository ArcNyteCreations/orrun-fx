"""Natural curl of grown fibres: how tightly a hair coils, from straight (0) to tight coils (1).

People's hair runs from straight to tightly coiled in even steps, eight types by the size of its curve (Loussouarn et
al. 2007, doi 10.1111/j.1365-4632.2007.03453.x). The sizes here are judged, not that paper's limits. A curled hair keeps
its own length, so it reaches less far, and hairs of one clump coil together. It is added to finished paths and gives
them the points a coil needs; put it after a simulation, not before.
"""

from __future__ import annotations

import numpy as np

from .grow import _frames, _unit, hash01
from .strands import Strands

WIDE, TIGHT = 0.08, 0.004  # m across one coil at the least and the most curl
STEEP = np.radians(55.0)  # how far a fully curled hair leans from its path
POINTS_A_TURN = 10
MAX_TOTAL = 40_000_000  # as Groom Fibres
A_TIME = 1_000_000  # points made at once
MAX_POINTS = 512  # a fibre; a longer one gets wider coils


def diameter(amount) -> np.ndarray:
    """Metres across a coil."""
    return WIDE * (TIGHT / WIDE) ** np.clip(amount, 0.0, 1.0)


def curl(st: Strands, amount, seed: int = 0) -> Strands:
    """``st`` coiled by ``amount``, one value or one a fibre."""
    s = len(st)
    amount = np.broadcast_to(np.clip(np.asarray(amount, np.float64), 0.0, 1.0), (s,))
    if not s or not (amount > 0).any():
        return st
    k = int(st.counts.max())
    start = np.asarray(st.offsets[:-1], np.int64)
    pad = start[:, None] + np.minimum(np.arange(k)[None], st.counts[:, None] - 1)  # short fibres repeat their tip
    p = st.points[pad].astype(np.float64)
    nrm = _unit(st.normal[pad].astype(np.float64))
    _t, b1, b2 = _frames(p, nrm[:, 0])
    # past a short fibre's tip there is no direction: hold the last frame
    tip = np.minimum(np.arange(k)[None], np.maximum(st.counts[:, None] - 2, 0))
    b1, b2 = (np.take_along_axis(b, tip[..., None], 1) for b in (b1, b2))
    far = np.concatenate([np.zeros((s, 1)), np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), 1)], 1)
    length = far[:, -1]

    lean = STEEP * np.minimum(1.5 * amount, 1.0)
    reach = length * np.cos(lean)  # along the path
    turns = length * np.sin(lean) / (np.pi * diameter(amount))
    turns = np.minimum(turns, (MAX_POINTS - 1) / POINTS_A_TURN)
    r = np.where(turns > 0, length * np.sin(lean) / (2 * np.pi * np.maximum(turns, 1e-9)), 0.0)
    n = np.where(amount > 0, np.maximum(np.ceil(turns * POINTS_A_TURN).astype(np.int64) + 1, st.counts), st.counts)

    if int(n.sum()) > MAX_TOTAL:
        raise ValueError(f"{s:,} fibres curled this tightly need {int(n.sum()):,} points, over {MAX_TOTAL:,}; use fewer or shorter "
                         "fibres, or less curl")  # fmt: skip
    lead = st.prim_extra.get("clump")
    ids = np.asarray(st.ids if lead is None else st.ids[np.clip(np.asarray(lead, np.int64), 0, s - 1)])
    phase = 2 * np.pi * (hash01(ids, seed * 7 + 11) + 0.12 * (hash01(st.ids, seed * 7 + 12) - 0.5))
    span = length.max() + 1.0
    up_at = {name: np.asarray(v)[pad] for name, v in st.point_extra.items()}
    width = st.width[pad]

    def some(lo: int, hi: int) -> tuple:
        """Fibres ``lo`` to ``hi``, coiled: (points, width, normal, the extras)."""
        m = n[lo:hi]
        of = np.repeat(np.arange(lo, hi), m)
        local = np.arange(len(of)) - np.repeat(np.cumsum(m) - m, m)
        u = local / np.maximum(n[of] - 1, 1)
        same = amount[of] <= 0
        at = u * reach[of]
        # where each new point falls on the old path; every fibre gets its own stretch of one long axis
        seg = np.searchsorted((far[lo:hi] + span * np.arange(hi - lo)[:, None]).ravel(), at + span * (of - lo), side="right") - 1 - (of - lo) * k
        seg = np.clip(seg, 0, np.maximum(st.counts[of] - 2, 0))
        a, b = far[of, seg], far[of, seg + 1]
        w = ((at - a) / np.maximum(b - a, 1e-12)).clip(0, 1)
        seg[same] = np.minimum(local[same], np.maximum(st.counts[of[same]] - 2, 0))
        w[same] = (local[same] - seg[same]).astype(np.float64)

        def on(v: np.ndarray) -> np.ndarray:
            x = w.reshape(-1, *([1] * (v.ndim - 2)))
            return v[of, seg] * (1 - x) + v[of, seg + 1] * x

        ang = phase[of] + 2 * np.pi * turns[of] * u
        grown = r[of] * np.clip(at / np.maximum(2 * r[of], 1e-9), 0, 1)  # the root stays on the skin
        up = _unit(on(nrm))
        # out by its own radius as well, so that a coil never dips below the path it goes around
        q = on(p) + grown[:, None] * (np.cos(ang)[:, None] * on(b1) + np.sin(ang)[:, None] * on(b2) + up)
        extra = {}
        for name, v in up_at.items():
            x = on(v)
            extra[name] = np.rint(x).astype(v.dtype) if v.dtype.kind in "iu" else x.astype(v.dtype)
        return q.astype(np.float32), on(width).astype(np.float32), up.astype(np.float32), extra

    # a few fibres at a time: the steps between hold many times what comes out
    cuts = np.unique(np.r_[0, np.searchsorted(np.cumsum(n), np.arange(A_TIME, int(n.sum()), A_TIME)), s])
    got = [some(int(lo), int(hi)) for lo, hi in zip(cuts, cuts[1:], strict=False)]
    q, wide, up = (np.concatenate([x[i] for x in got]) for i in range(3))
    extra = {name: np.concatenate([x[3][name] for x in got]) for name in up_at}
    return Strands(points=q, counts=n.astype(np.int32), width=wide,
                   normal=up, kind=st.kind, root_tri=st.root_tri, root_uvw=st.root_uvw, ids=st.ids,
                   prim_extra=dict(st.prim_extra), point_extra=extra)  # fmt: skip
