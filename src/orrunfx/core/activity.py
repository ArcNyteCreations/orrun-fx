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

Solvers then get ``set_relevance(levels, policy)`` in the same order. What a dormant region does is the
solver's off-screen policy (``Activity.policies``, docs/SPARSE_SOLVERS.md):

- ``freeze`` (default): not stepped, state kept; it continues where it stopped once relevant again;
- ``catch_up``: frozen the same way, but the time it missed is recorded and, once relevant, simulated forward
  at the solver's own step size, at most ``catch_up_frames`` missed frames per shown frame (between frames);
- ``proxy``: stepped by a cheap stand-in (gas: one big step every few frames on the same grid);
- ``always``: never frozen (what a shot depends on).

A solver lists what it can do in ``offscreen_policies``; anything else falls back to ``freeze``. With no views,
or in repeatable runs (film frames must never depend on where someone looked), everything is relevant: results
are exactly those of a run without this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DORMANT", "INFLUENCING", "IN_VIEW", "POLICIES", "Activity", "Regions", "relevance"]

POLICIES = ("freeze", "catch_up", "proxy", "always")
DORMANT, INFLUENCING, IN_VIEW = 0, 1, 2


def frustum_planes(view_proj: np.ndarray) -> np.ndarray:
    """The 6 inward planes (a, b, c, d: inside when a x + b y + c z + d >= 0) of a 4x4 view-projection
    matrix (column vectors, OpenGL clip space), normalised."""
    m = np.asarray(view_proj, dtype=np.float64)
    out = np.array([m[3] + m[0], m[3] - m[0], m[3] + m[1], m[3] - m[1], m[3] + m[2], m[3] - m[2]])
    return (out / np.linalg.norm(out[:, :3], axis=1, keepdims=True)).astype(np.float32)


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

    def __init__(self, solvers: dict, lookahead: float = 1.0, margin: float = 0.5, enabled: bool = True,
                 catch_up_frames: int = 4):
        self.solvers = solvers
        self.lookahead = float(lookahead)
        self.margin = float(margin)
        self.enabled = bool(enabled)  # False in repeatable runs: views never change results
        self.catch_up_frames = int(catch_up_frames)  # missed frames simulated per shown frame
        self.views: list[np.ndarray] = []
        self.policies: dict[str, str] = {}  # per solver; missing = freeze
        self._always: set[str] = set()  # this set of views' hero solvers (policy always)
        self.last: dict[str, np.ndarray] = {}

    @property
    def on(self) -> bool:
        return self.enabled and bool(self.views)

    @property
    def always(self) -> set[str]:
        return {n for n in self.solvers if self.policy(n) == "always"}

    def policy(self, name: str) -> str:
        """The policy a solver's dormant regions follow: the one asked for if the solver can do it, else freeze."""
        p = "always" if name in self._always else self.policies.get(name, "freeze")
        if p in ("freeze", "always"):
            return p
        return p if p in getattr(self.solvers[name], "offscreen_policies", ()) else "freeze"

    def set_views(self, view_projs, lookahead: float | None = None, always=(), policies=None) -> bool:
        """Open views as 4x4 view-projection matrices (OpenGL clip space). An empty list turns relevance
        off (everything runs). ``policies`` maps solver names to an off-screen policy (``POLICIES``); ``always``
        names solvers never frozen. Returns whether views take effect (not in repeatable runs)."""
        self.views = [np.asarray(v, np.float64).reshape(4, 4) for v in view_projs]
        if lookahead is not None:
            self.lookahead = float(lookahead)
        for name, p in (policies or {}).items():
            if p not in POLICIES:
                raise ValueError(f"unknown off-screen policy {p!r} (one of {', '.join(POLICIES)})")
            self.policies[name] = p
        self._always = set(always)
        if not self.on:
            self._all_relevant()
        return self.on

    def _all_relevant(self) -> None:
        for name, s in self.solvers.items():
            if hasattr(s, "set_relevance") and self.last.get(name) is not None:
                s.set_relevance(None, self.policy(name))
        self.last = {}

    def _catch_up(self, frame_dt: float) -> None:
        budget = self.catch_up_frames * frame_dt
        for s in self.solvers.values():
            if getattr(s, "missed", 0.0) > 0.0 and hasattr(s, "catch_up"):
                s.catch_up(budget)

    def update(self, frame_dt: float = 1.0 / 24.0) -> None:
        """Once a frame, between frames (host): new relevance for every region, handed to the solvers, then
        catch-up for solvers that are relevant again."""
        if not self.on:
            if self.last:
                self._all_relevant()
            self._catch_up(frame_dt)
            return
        parts = []
        for name, s in self.solvers.items():
            if not hasattr(s, "regions"):
                continue
            if self.policy(name) == "always":
                if self.last.pop(name, None) is not None:
                    s.set_relevance(None, "always")
                continue
            r = s.regions()
            if len(r):
                parts.append((name, r))
        if parts:
            lo = np.concatenate([r.lo for _, r in parts])
            hi = np.concatenate([r.hi for _, r in parts])
            sp = np.concatenate([r.speed for _, r in parts])
            rel = relevance(lo, hi, sp, self.views, self.lookahead, self.margin)
            k = 0
            for name, r in parts:
                levels = rel[k : k + len(r)]
                k += len(r)
                self.solvers[name].set_relevance(levels, self.policy(name))
                self.last[name] = levels
        self._catch_up(frame_dt)

    def stats(self) -> dict:
        out = {"views": len(self.views), "on": self.on}
        for name, levels in self.last.items():
            out[name] = {"regions": len(levels), "dormant": int((levels == DORMANT).sum()),
                         "in_view": int((levels == IN_VIEW).sum()), "policy": self.policy(name)}
        for name, s in self.solvers.items():
            if getattr(s, "missed", 0.0) > 0.0:
                out.setdefault(name, {})["catching_up"] = round(float(s.missed), 4)
        return out
