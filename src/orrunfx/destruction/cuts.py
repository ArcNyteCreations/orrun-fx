# SPDX-License-Identifier: GPL-3.0-or-later
"""Pieces that break again while the shot runs (Breakable.breaks; docs/DESTRUCTION.md).

The rigid solver finds which piece is hit too hard and where; ``cut_piece`` breaks that piece into cells centred on the
hit, in the material's own pattern (Mueller, Chentanez and Kim 2013 put a pattern at the impact the same way). A cut is
kept as a ``Cut``, a few numbers: whoever draws, bakes or sounds the pieces makes the same ones from it (``Tree``)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import fracture as F


@dataclass(frozen=True)
class Cut:
    """One piece broken again. ``at``: where, in the solid's rest position; ``first``: the body its first part became, the
    others follow it. ``time``: when [s]. ``glue``: what is left of the strength of its glue (Breaker._cut)."""

    breakable: int  # among the rigid solver's
    body: int
    first: int
    parts: int  # asked for; ``count`` came out
    count: int
    at: tuple[float, float, float]
    seed: int
    time: float
    glue: float = 1.0

    def row(self) -> list[float]:
        return [self.breakable, self.body, self.first, self.parts, self.count, *self.at, self.seed, self.time, self.glue]


COLUMNS = 11


def to_array(cuts: list[Cut]) -> np.ndarray:
    return np.array([c.row() for c in cuts], np.float64).reshape(-1, COLUMNS)


def from_array(a) -> list[Cut]:
    return [Cut(int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]), (float(r[5]), float(r[6]), float(r[7])), int(r[8]),
                float(r[9]), float(r[10])) for r in np.asarray(a, np.float64).reshape(-1, COLUMNS)]


def cut_piece(p: F.Piece, style: str, base: F.FractureSettings, at, parts: int, seed: int) -> F.Fracture:
    """``p`` broken into about ``parts`` round ``at`` (rest position). Faces it had keep being outside or inside."""
    v = p.vertices + p.centre
    size = float(p.volume) ** (1 / 3)
    s = replace(base, pieces=int(parts), seed=int(seed), impact=tuple(float(x) for x in at), impact_focus=1.6, detail=0.0,
                detail_size=0.0, padding=min(base.padding, 0.01 * size), min_volume=0.004 * float(p.volume))
    fr = F.fracture(v, p.faces, style, s)
    if np.asarray(p.interior).any():
        _keep_inside(p, fr)
    return fr


def _planes(v, f) -> tuple[np.ndarray, np.ndarray]:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return n, np.einsum("ij,ij->i", n, v[f[:, 0]])


def _keep_inside(p: F.Piece, fr: F.Fracture) -> None:
    """A part's face that was a face of ``p`` is inside or outside as that one was: found by its plane, then its place."""
    from scipy.spatial import KDTree

    old_v = p.vertices + p.centre
    n, d = _planes(old_v, p.faces)
    size = float(p.volume) ** (1 / 3)
    mid = old_v[p.faces].mean(1)
    d = d - n @ p.centre  # near zero at the piece, so one scale does
    # the plane decides; the place only between faces of one plane
    tree = KDTree(np.concatenate([n, d[:, None] / size, 0.02 * (mid - p.centre) / size], 1))
    inside = np.asarray(p.interior, bool)
    for q in fr.pieces:
        mine = np.flatnonzero(~np.asarray(q.interior, bool))
        if not len(mine):
            continue
        v = q.vertices + q.centre
        m, e = _planes(v, q.faces[mine])
        e = e - m @ p.centre
        c = v[q.faces[mine]].mean(1)
        _, k = tree.query(np.concatenate([m, e[:, None] / size, 0.02 * (c - p.centre) / size], 1))
        q.interior[mine[inside[k]]] = True


def shares(parts: list[F.Piece], centre, normal, area: float, slack: float) -> tuple[np.ndarray, np.ndarray]:
    """How a bond of the piece that broke is split: the area each part has on the bonded face, (P,), and that area's
    centre, (P, 3). ``slack``: how rough the face may be [m]."""
    a, cen = np.zeros(len(parts)), np.zeros((len(parts), 3))
    reach = 1.35 * np.sqrt(max(area, 1e-12) / np.pi) + slack
    for i, q in enumerate(parts):
        v = q.vertices + q.centre
        n, _ = _planes(v, q.faces)
        mid = v[q.faces].mean(1)
        off = mid - centre
        h = off @ normal
        on = (n @ normal > 0.6) & (np.abs(h) < slack) & (np.linalg.norm(off - np.outer(h, normal), axis=1) < reach)
        if on.any():
            t = v[q.faces[on]]
            w = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
            a[i], cen[i] = w.sum(), (mid[on] * w[:, None]).sum(0) / max(w.sum(), 1e-30)
    if a.sum() <= 0:  # nothing lies on it (a hollow, a sliver): the nearest part holds on
        i = int(np.argmin([np.linalg.norm(q.centre - centre) for q in parts]))
        a[i], cen[i] = area, centre
    return a * (area / a.sum()), cen


class Tree:
    """The pieces of a scene's breakables after any number of cuts, made as they are asked for and kept."""

    def __init__(self, breakables: list, first_body: int):
        from .build import break_up, material_of, settings_of

        self.solids, self.start = [], []
        body = first_body
        for br in breakables:
            fr = break_up(br)
            self.solids.append((br, fr, material_of(br).style, settings_of(br)))
            self.start.append(body)
            body += len(fr.pieces)
        self.piece: dict[int, F.Piece] = {self.start[k] + p.index: p for k, s in enumerate(self.solids) for p in s[1].pieces}
        self.owner = {self.start[k] + p.index: k for k, s in enumerate(self.solids) for p in s[1].pieces}
        self._cut: dict[Cut, F.Fracture] = {}

    def make(self, c: Cut, whole: F.Piece) -> F.Fracture:
        """The fracture of one cut of ``whole`` (its pieces are the bodies from ``c.first`` on)."""
        key = replace(c, count=0)
        fr = self._cut.get(key)
        if fr is None:
            _, _, style, base = self.solids[c.breakable]
            fr = self._cut[key] = cut_piece(whole, style, base, c.at, c.parts, c.seed)
        return fr

    def alive(self, cuts: list[Cut], ever: bool = False) -> list[dict[int, tuple[F.Fracture, F.Piece]]]:
        """Per breakable: body -> (fracture it came from, piece), for every piece there is after ``cuts`` (in the order
        they happened). ``ever``: also those that broke up."""
        out = [{b: (s[1], self.piece[b]) for b in self.owner if self.owner[b] == k} for k, s in enumerate(self.solids)]
        for c in cuts:
            mine = out[c.breakable]
            fr = self.make(c, mine[c.body][1])
            if not ever:
                del mine[c.body]
            for p in fr.pieces:
                mine[c.first + p.index] = (fr, p)
        return out

    def wholes(self, bodies: np.ndarray, had: list[Cut], cuts: list[Cut]) -> np.ndarray:
        """``bodies`` of a moment with the cuts ``had``, with the pieces that only ``cuts`` had cut whole again: each goes
        with the middle of its parts, turned as the biggest of them (motion blur before a break)."""
        out = np.array(bodies, float)
        every = self.alive(had, ever=True)
        for c in reversed(had[len(cuts):]):
            mine = every[c.breakable]
            kids = list(range(c.first, c.first + c.count))
            size = np.array([mine[b][1].volume for b in kids])
            q = out[kids[int(np.argmax(size))], 3:]
            d = np.array([mine[b][1].centre for b in kids]) - mine[c.body][1].centre
            t = 2.0 * np.cross(q[:3], d)
            at = out[kids, :3] - (d + q[3] * t + np.cross(q[:3], t))
            out[c.body, :3], out[c.body, 3:] = (size[:, None] * at).sum(0) / size.sum(), q
        return out

    def poses(self, bodies: np.ndarray, had: list[Cut], cuts: list[Cut]) -> np.ndarray:
        """``bodies`` of a moment with the cuts ``had``, with parts that came by later ``cuts`` put where they then were
        in their pieces (motion blur across a break)."""
        out = np.array(bodies, float)
        every = self.alive(cuts, ever=True)
        for c in cuts[len(had):]:
            mine = every[c.breakable]
            whole, at = mine[c.body][1], out[c.body]
            for b in range(c.first, c.first + c.count):
                d = mine[b][1].centre - whole.centre
                t = 2.0 * np.cross(at[3:6], d)
                out[b, :3], out[b, 3:] = at[:3] + d + at[6] * t + np.cross(at[3:6], t), at[3:]
        return out


_TREES: dict[tuple, Tree] = {}


def tree_of(scene) -> Any:
    """(Tree, or None without any.) The scene's rigid breakables with their pieces, kept from call to call while they stay as they are."""
    from .build import break_up

    brk = [b for b in getattr(scene, "breakables", ()) if b.solver == "rigid"]
    if not brk:
        return None
    first = sum(1 for b in scene.rigid_boxes if b.solver == "rigid")
    key = (first, *[(id(break_up(b)), b.seed) for b in brk])  # (the tree holds the fractures, so their ids stay theirs)
    if key not in _TREES:
        while len(_TREES) >= 4:
            _TREES.pop(next(iter(_TREES)))
        _TREES[key] = Tree(brk, first)
    return _TREES[key]


def rubble(rigid) -> tuple[dict, np.ndarray, np.ndarray] | None:
    """Everything small a rigid solver's cracks threw out: (chunks as ``Snapshot.chunks``, dust points, their ages), or
    None when it throws nothing."""
    pools = [d for d in (getattr(rigid, "debris", None), getattr(rigid, "shards", None)) if d is not None]
    if not pools:
        return None
    parts, base = [], 0
    for d in pools:
        x, r, v = d.chunks()
        n = len(x)
        q, kind = d.turns() if hasattr(d, "turns") else (np.tile(np.array([0, 0, 0, 1], np.float32), (n, 1)), np.zeros(n, np.int32))
        ids = d.ids() if hasattr(d, "ids") else np.arange(n)
        parts.append({"x": x, "r": r, "v": v, "q": q, "kind": kind, "id": ids + base})
        base += 1 << 24
    dust = [d.dust() for d in pools]
    return ({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, np.concatenate([d[0] for d in dust]),
            np.concatenate([d[1] for d in dust]))


def cuts_of(rigid) -> np.ndarray | None:
    """The pieces of a rigid solver that broke again so far, as numbers (``to_array``); None: none did."""
    br = getattr(rigid, "breaker", None)
    return to_array(br.cuts) if br is not None and br.cuts else None
