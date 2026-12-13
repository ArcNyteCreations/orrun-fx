# SPDX-License-Identifier: GPL-3.0-or-later
"""Grading: one pattern cut in several sizes (Marvelous Designer's grading).

A graded garment lists its sizes (``Garment.sizes``, base first) and the one it is cut in now (``Garment.size``).
Each panel keeps, per size, every outline point's offset from the base size (``Panel.grade``). The panel's
outline is always the active size, so meshing, sewing and the solvers never see sizes at all; switching size
rewrites the outlines (and moves curve handles with their edge's ends).

Editing at the base size moves every size along (offsets are kept); editing at another size changes only that
size's offsets. ``after_edit`` folds a pattern edit made at a non-base size back into that size's offsets.
"""

from __future__ import annotations

import numpy as np

from . import pattern as PT


class GradingError(ValueError):
    pass


def graded(g) -> bool:
    return bool(getattr(g, "sizes", None))


def _offsets(panel, size: str, base: str, n: int) -> np.ndarray:
    if size == base:
        return np.zeros((n, 2))
    rows = (panel.grade or {}).get(size)
    if rows is None or len(rows) != n:
        return np.zeros((n, 2))
    return np.asarray(rows, float).reshape(n, 2)


def _shift_panel(panel, delta: np.ndarray) -> None:
    """Move each outline point by ``delta`` (n, 2); curve handles go with their edge's end (c1 start, c2 end)."""
    n = len(panel.outline)
    pts = np.asarray(panel.outline, float) + delta
    panel.outline = [(float(u), float(v)) for u, v in pts]
    if panel.curves:
        panel.curves = [(int(e), float(c1u + delta[e][0]), float(c1v + delta[e][1]),
                         float(c2u + delta[(e + 1) % n][0]), float(c2v + delta[(e + 1) % n][1]))
                        for e, c1u, c1v, c2u, c2v in panel.curves]  # fmt: skip


def add_size(g, name: str, scale=None, copy: str | None = None, base: str = "M") -> list[str]:
    """A new size: a copy of ``copy`` (default the active size) scaled by ``scale`` [su, sv] about each panel's
    centre. The first size added to an ungraded garment also makes its present cut the base size ``base``."""
    name = str(name).strip()
    if not name or ":" in name:
        raise GradingError("a size needs a name (no ':'), e.g. S, M, L or 38")
    if not graded(g):
        if name == base:
            raise GradingError(f"{name!r} is the base size the garment is cut in now; name the new size differently")
        g.sizes, g.size = [base], base
    if name in g.sizes:
        raise GradingError(f"the garment already has size {name!r}")
    copy = copy or g.size
    if copy not in g.sizes:
        raise GradingError(f"no size {copy!r}; the sizes are {g.sizes}")
    su, sv = (1.0, 1.0) if scale is None else (float(scale[0]), float(scale[1]))
    if not (0.5 <= su <= 2.0 and 0.5 <= sv <= 2.0):
        raise GradingError("scale is [su, sv], each from 0.5 to 2")
    base_name = g.sizes[0]
    for p in g.panels:
        n = len(p.outline)
        cur = _offsets(p, g.size, base_name, n)
        base_pts = np.asarray(p.outline, float) - cur
        src = base_pts + _offsets(p, copy, base_name, n)
        poly = PT.outline_polygon([tuple(q) for q in src], None)
        c = (poly.min(0) + poly.max(0)) / 2
        target = c + (src - c) * [su, sv]
        p.grade = {**(p.grade or {}), name: [(float(u), float(v)) for u, v in target - base_pts]}
    g.sizes = [*g.sizes, name]
    return []


def set_size(g, name: str) -> list[str]:
    """Cut every panel in size ``name``."""
    if not graded(g):
        raise GradingError("the garment has no sizes yet; add one with add_size")
    if name not in g.sizes:
        raise GradingError(f"no size {name!r}; the sizes are {g.sizes}")
    base = g.sizes[0]
    for p in g.panels:
        n = len(p.outline)
        _shift_panel(p, _offsets(p, name, base, n) - _offsets(p, g.size, base, n))
    g.size = name
    return []


def remove_size(g, name: str) -> list[str]:
    if not graded(g) or name not in g.sizes:
        raise GradingError(f"no size {name!r}")
    if name == g.sizes[0]:
        raise GradingError("the base size cannot be removed (the others are offsets from it)")
    warns = []
    if g.size == name:
        set_size(g, g.sizes[0])
        warns.append(f"switched to the base size {g.sizes[0]!r}")
    g.sizes = [s for s in g.sizes if s != name]
    for p in g.panels:
        if p.grade:
            p.grade = {k: v for k, v in p.grade.items() if k != name} or None
    if len(g.sizes) == 1:  # only the base left: ungraded again
        g.sizes, g.size = [], ""
    return warns


def after_edit(old, new) -> None:
    """Keep sizes in step after a pattern edit (``old``/``new``: the garment before and after).

    At a non-base size, a point that moved changes only that size's offset (the base stays). A point added or
    removed is added to or removed from every size (a new point's offsets: the mean of its neighbours')."""
    if not graded(new) or list(old.sizes) != list(new.sizes) or old.size != new.size:
        return  # ungraded, or the edit was itself a size change
    base, size = new.sizes[0], new.size
    before = {p.name: p for p in old.panels}
    for p in new.panels:
        q = before.get(p.name)
        n = len(p.outline)
        if q is None:  # a new panel: every size starts as the base cut
            continue
        m = len(q.outline)
        if p.grade and n != m:
            p.grade = {k: _restructure(q.outline, p.outline, v) for k, v in p.grade.items()}
        elif size != base and n == m:
            moved = np.asarray(p.outline, float) - np.asarray(q.outline, float)
            if np.abs(moved).max(initial=0.0) > 0:
                cur = _offsets(p, size, base, n)
                p.grade = {**(p.grade or {}), size: [(float(u), float(v)) for u, v in cur + moved]}


def _restructure(old_outline, new_outline, rows) -> list[tuple[float, float]]:
    """Offsets for an outline that gained or lost points: kept points keep theirs (matched by position),
    new ones take the mean of their neighbours'."""
    old = np.asarray(old_outline, float)
    off = np.asarray(rows, float).reshape(-1, 2)
    out: list = []
    for q in np.asarray(new_outline, float):
        d = np.linalg.norm(old - q, axis=1)
        k = int(np.argmin(d))
        out.append(off[k] if d[k] < 1e-9 else None)
    n = len(out)
    for i in range(n):
        if out[i] is None:
            a = next((out[(i - j) % n] for j in range(1, n) if out[(i - j) % n] is not None), np.zeros(2))
            b = next((out[(i + j) % n] for j in range(1, n) if out[(i + j) % n] is not None), np.zeros(2))
            out[i] = (np.asarray(a) + np.asarray(b)) / 2
    return [(float(u), float(v)) for u, v in out]


def describe(g) -> dict:
    return {"sizes": list(getattr(g, "sizes", None) or []), "size": getattr(g, "size", ""),
            "base": (g.sizes[0] if graded(g) else "")}


LETTERS = ("XXS", "XS", "S", "M", "L", "XL", "XXL", "3XL", "4XL")


def next_size(g, up: bool) -> str:
    """A name for the next size up or down from the active one (letter sizes; numbered when they run out)."""
    sizes = list(getattr(g, "sizes", None) or [])
    cur = getattr(g, "size", "") or "M"
    if cur in LETTERS:
        i = LETTERS.index(cur)
        for j in (range(i + 1, len(LETTERS)) if up else range(i - 1, -1, -1)):
            if LETTERS[j] not in sizes:
                return LETTERS[j]
    k = 2
    while f"{cur}{'+' if up else '-'}{k - 1}" in sizes:
        k += 1
    return f"{cur}{'+' if up else '-'}{k - 1}"
