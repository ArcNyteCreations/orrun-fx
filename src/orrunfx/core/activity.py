# SPDX-License-Identifier: GPL-3.0-or-later
"""Activity regions: simulations spend time only where someone can see them, or where they can still reach
what is seen (docs/SPARSE_SOLVERS.md, "View- and influence-driven activation").

Each frame, after the solvers' own sleep decisions, ``Activity.update`` asks every solver that has
``regions()`` for its busy regions (a rigid island, a gas domain's smoke, ...): boxes with a speed. With open
views (cameras as view-projection matrices) each region gets a relevance:

- IN_VIEW: its box, grown by how far it moves in ``lookahead`` seconds, meets a view's frustum;
- INFLUENCING: it can reach an in-view region (or one that can) within ``lookahead``: boxes closer than both
  speeds times ``lookahead``, plus a ``margin``. Found by growing the in-view set (breadth first);
- DORMANT: neither.

Solvers then get ``set_relevance(levels)`` in the same order and freeze their dormant regions (not stepped,
state kept, and they continue where they stopped once relevant again). With no views, or in repeatable runs
(film frames must never depend on where someone looked), everything is relevant: results are exactly those
of a run without this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunks import DORMANT, IN_VIEW, INFLUENCING, frustum_planes

__all__ = ["DORMANT", "INFLUENCING", "IN_VIEW", "Activity", "Regions", "relevance"]


@dataclass
class Regions:
    """A solver's busy regions: world boxes (k, 3) and how fast anything in each moves (m/s)."""

    lo: np.ndarray
    hi: np.ndarray
    speed: np.ndarray

    @classmethod
    def empty(cls) -> Regions:
        return cls(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))

    def __len__(self) -> int:
        return len(self.speed)


def _in_frustum(lo: np.ndarray, hi: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """Boxes (k, 3) touching the frustum: no plane has the box's far corner behind it."""
    n = planes[:, :3].astype(np.float64)
    far = np.where(n[None] >= 0.0, hi[:, None, :], lo[:, None, :])  # (k, 6, 3)
    return ((far * n[None]).sum(-1) + planes[None, :, 3] >= 0.0).all(1)


def _box_gap(lo: np.ndarray, hi: np.ndarray, i: int) -> np.ndarray:
    """Distance from box i to every box (0 where they overlap)."""
    d = np.maximum(0.0, np.maximum(lo[i] - hi, lo - hi[i]))
    return np.linalg.norm(d, axis=1)


def relevance(lo, hi, speed, view_projs, lookahead: float = 1.0, margin: float = 0.5) -> np.ndarray:
    """Relevance (uint8 per region) of boxes moving at ``speed``, for the given views."""
    lo, hi = np.asarray(lo, np.float64).reshape(-1, 3), np.asarray(hi, np.float64).reshape(-1, 3)
    speed = np.asarray(speed, np.float64).reshape(-1)
    k = len(speed)
    out = np.full(k, DORMANT, np.uint8)
    if not k or not len(view_projs):
        return out
    reach = speed * lookahead
    glo, ghi = lo - reach[:, None], hi + reach[:, None]
    seen = np.zeros(k, bool)
    for vp in view_projs:
        seen |= _in_frustum(glo, ghi, frustum_planes(vp))
    out[seen] = IN_VIEW
    todo = list(np.flatnonzero(seen))
    while todo:
        i = todo.pop()
        near = _box_gap(lo, hi, i) <= reach[i] + reach + margin
        new = near & (out == DORMANT)
        out[new] = INFLUENCING
        todo.extend(np.flatnonzero(new).tolist())
    return out


class Activity:
    """Region relevance for one simulation; see the module notes."""

    def __init__(self, solvers: dict, lookahead: float = 1.0, margin: float = 0.5, enabled: bool = True):
        self.solvers = solvers
        self.lookahead = float(lookahead)
        self.margin = float(margin)
        self.enabled = bool(enabled)  # False in repeatable runs: views never change results
        self.views: list[np.ndarray] = []
        self.always: set[str] = set()  # solvers never frozen (what a shot depends on)
        self.last: dict[str, np.ndarray] = {}

    @property
    def on(self) -> bool:
        return self.enabled and bool(self.views)

    def set_views(self, view_projs, lookahead: float | None = None, always=()) -> bool:
        """Open views as 4x4 view-projection matrices (OpenGL clip space). An empty list turns relevance
        off (everything runs). Returns whether views take effect (not in repeatable runs)."""
        self.views = [np.asarray(v, np.float64).reshape(4, 4) for v in view_projs]
        if lookahead is not None:
            self.lookahead = float(lookahead)
        self.always = set(always)
        if not self.on:
            self._all_relevant()
        return self.on

    def _all_relevant(self) -> None:
        for name, s in self.solvers.items():
            if hasattr(s, "set_relevance") and self.last.get(name) is not None:
                s.set_relevance(None)
        self.last = {}

    def update(self) -> None:
        """Once a frame, between frames (host): new relevance for every region, handed to the solvers."""
        if not self.on:
            return
        parts = []
        for name, s in self.solvers.items():
            if name in self.always or not hasattr(s, "regions"):
                continue
            r = s.regions()
            if len(r):
                parts.append((name, r))
        if not parts:
            return
        lo = np.concatenate([r.lo for _, r in parts])
        hi = np.concatenate([r.hi for _, r in parts])
        sp = np.concatenate([r.speed for _, r in parts])
        rel = relevance(lo, hi, sp, self.views, self.lookahead, self.margin)
        k = 0
        for name, r in parts:
            levels = rel[k : k + len(r)]
            k += len(r)
            self.solvers[name].set_relevance(levels)
            self.last[name] = levels

    def stats(self) -> dict:
        out = {"views": len(self.views), "on": self.on}
        for name, levels in self.last.items():
            out[name] = {"regions": len(levels), "dormant": int((levels == DORMANT).sum()),
                         "in_view": int((levels == IN_VIEW).sum())}
        return out
