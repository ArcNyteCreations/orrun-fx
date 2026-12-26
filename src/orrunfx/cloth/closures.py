# SPDX-License-Identifier: GPL-3.0-or-later
"""Buttons and zippers that open and close during a shot.

A closure (``Garment.closures``) names what holds two edges of a garment together: buttons (fasteners that go through both
plies) or a zipper (a seam between the two edges). Left alone it is simply shut, and costs nothing. Given a time to open or
to close, its buttons or its seam are put aside and a row of snaps (``Scene.snaps``) does their work, one after the other from
one end, so the pull of a hand or a slider runs down the front. :func:`as_shut` gives the garment back as it was sewn: that
is what an outfit is fitted with, so changing the times never asks for a new fitting.
"""

from __future__ import annotations

import copy

import numpy as np

from ..scene.scene import Garment, Scene, Snap

KINDS = ("buttons", "zipper")
FROM = ("top", "bottom")
HOLD = 6000.0  # [N/m] of one button or one stretch of zipper


def find(scene: Scene, garment: str, name: str = "") -> tuple[Garment, dict]:
    g = next((g for g in scene.garments if g.name == garment), None)
    if g is None:
        raise ValueError(f"no garment named {garment!r}; garments: {[g.name for g in scene.garments]}")
    c = next((c for c in g.closures if not name or c["name"] == name), None)
    if c is None:
        have = [c["name"] for c in g.closures]
        raise ValueError(f"{garment!r} has no closure {name!r}; it has {have}" if have else f"{garment!r} has no buttons or zipper to open")
    return g, c


def _shut(g: Garment, c: dict) -> None:
    """Put a closure's buttons or seam back."""
    held = c.pop("held", None)
    if not held:
        return
    for f in g.fasteners:
        if f.name in held.get("fasteners", {}) and f.to is None:
            f.to = tuple(held["fasteners"][f.name])
    if "seam" in held:
        from ..scene.scene import Seam

        g.seams.insert(held["at"], Seam(**copy.deepcopy(held["seam"])))


def as_shut(g: Garment) -> Garment:
    """The garment as it is sewn, every closure held by its own buttons or seam."""
    if not any(c.get("held") for c in g.closures):
        return g
    g = copy.deepcopy(g)
    for c in g.closures:
        _shut(g, c)
    return g


def after_edit(g: Garment, snaps: list[Snap]) -> tuple[list[Snap], list[str]]:
    """Bring a garment's closures in line with its edited pattern: what lost its buttons or its seam is no closure any more, and
    timed ones are laid again on the buttons and teeth there are now. Returns the scene's snaps and what to tell."""
    panels = {p.name for p in g.panels}
    kept, warns = [], []
    shut = as_shut(g)
    for c in g.closures:
        if c["kind"] == "buttons":
            c["fasteners"] = [f.name for f in shut.fasteners if f.name in c["fasteners"] and f.to and f.to[0] in panels]
            there = bool(c["fasteners"])
        else:
            there = any((e.a, e.a_edge, e.b, e.b_edge) == (c["a"], c["a_edge"], c["b"], c["b_edge"]) for e in shut.seams
                        if e.a in panels and e.b in panels)
        if there:
            kept.append(c)
            continue
        warns.append(f"the {c['kind']} {c['name']!r} is gone: nothing is left of it on the garment")
        gone = set(c.get("snaps", ()))
        snaps = [n for n in snaps if n.name not in gone]
    g.closures = kept
    if any(c.get("held") for c in kept):
        s = Scene()
        s.garments, s.snaps = [g], snaps
        for c in kept:
            if c.get("held"):
                set_times(s, g.name, c["name"], c.get("opens"), c.get("closes"), c.get("first", "top"))
        snaps = s.snaps
    return snaps, warns


def interfaced(g: Garment, gm) -> np.ndarray:
    """Which points (N,) of the built garment lie in the strips that interfacing stiffens: ``g.interfacing`` wide, on both sides of each
    closure's line, from the neck to the hem."""
    out = np.zeros(len(gm.vertex_panel), bool)
    index = {p.name: i for i, p in enumerate(g.panels)}
    lines: dict[str, list] = {}
    for c in g.closures:
        if c["kind"] == "buttons":
            through = (c.get("held") or {}).get("fasteners", {})  # where a timed button goes through
            for f in g.fasteners:
                if f.name in c["fasteners"]:
                    lines.setdefault(f.panel, []).append((f.u, f.v))
                    to = f.to or through.get(f.name)
                    if to:
                        lines.setdefault(to[0], []).append((to[1], to[2]))
        else:
            for side in ("a", "b"):
                lines.setdefault(c[side], []).extend(map(tuple, gm.rest[gm.panel_edges[index[c[side]]][c[f"{side}_edge"]]]))
    for name, at in lines.items():
        p = np.asarray(at, float)
        if name not in index or len(p) < 2:
            continue
        way = p[np.argmax(p[:, 1])] - p[np.argmin(p[:, 1])]
        way /= max(float(np.linalg.norm(way)), 1e-9)
        off = np.asarray(gm.rest) - p.mean(axis=0)
        out |= (np.asarray(gm.vertex_panel) == index[name]) & (np.abs(off[:, 0] * way[1] - off[:, 1] * way[0]) < g.interfacing)
    return out


def snap_names(g: Garment) -> set[str]:
    return {n for c in g.closures for n in c.get("snaps", ())}


def _points(g: Garment, c: dict) -> list[tuple[str, str]]:
    """The pairs of points the closure's snaps join, from the top down."""
    if c["kind"] == "buttons":
        fs = sorted((f for f in g.fasteners if f.name in c["fasteners"] and f.to), key=lambda f: -f.v)
        return [(f"{f.panel}@{f.u},{f.v}", f"{f.to[0]}@{f.to[1]},{f.to[2]}") for f in fs if f.to]
    from .pattern import build_garment

    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    index = {p.name: i for i, p in enumerate(g.panels)}
    rows = []
    for side in ("a", "b"):
        ids = gm.panel_edges[index[c[side]]][c[f"{side}_edge"]]
        v = gm.rest[ids, 1]
        order = sorted(range(len(ids)), key=lambda k: -v[k])
        rows.append([f"{c[side]}:{c[f'{side}_edge']}:{k}" for k in order])
    return list(zip(*rows, strict=True))


def _span(what: str, t) -> tuple[float, float] | None:
    if t is None:
        return None
    ok = isinstance(t, list | tuple) and len(t) == 2 and all(isinstance(v, int | float) and not isinstance(v, bool) for v in t)
    if not ok or not 0 <= t[0] <= t[1]:
        raise ValueError(f"{what} is [start, end] in seconds, the end not before the start, got {t!r}")
    return float(t[0]), float(t[1])


def set_times(scene: Scene, garment: str, name: str = "", opens=None, closes=None, start: str = "top") -> dict:
    """Open a closure over ``opens`` = [start, end] seconds and/or close it over ``closes``; neither: shut all shot long.
    ``start``: the end that opens first (closing runs the other way)."""
    g, c = find(scene, garment, name)
    o, s = _span("opens", opens), _span("closes", closes)
    if start not in FROM:
        raise ValueError(f"from is one of {list(FROM)}, got {start!r}")
    if o and s and not (o[1] <= s[0] or s[1] <= o[0]):
        raise ValueError("a closure can't open and close at the same time: let one end before the other starts")
    old = set(c.get("snaps", ()))
    scene.snaps = [n for n in scene.snaps if n.name not in old]
    c.pop("snaps", None)
    _shut(g, c)
    c.update(opens=list(o) if o else None, closes=list(s) if s else None, first=start)
    if not o and not s:
        return c
    pairs = _points(g, c)
    if start == "bottom":
        pairs = pairs[::-1]
    held: dict = {}
    if c["kind"] == "buttons":
        held["fasteners"] = {f.name: list(f.to) for f in g.fasteners if f.name in c["fasteners"] and f.to}
        for f in g.fasteners:
            if f.name in held["fasteners"]:
                f.to = None
    else:
        from dataclasses import asdict

        i = next(i for i, e in enumerate(g.seams) if (e.a, e.a_edge, e.b, e.b_edge) == (c["a"], c["a_edge"], c["b"], c["b_edge"]))
        held.update(at=i, seam=asdict(g.seams.pop(i)))
    n = max(len(pairs) - 1, 1)
    taken = {x.name for x in scene.snaps}
    names = []

    def add(k: int, tag: str, engage: float, release: float | None) -> None:
        nm = f"{g.name}_{c['name']}{tag}{k + 1}"
        while nm in taken:
            nm += "_"
        taken.add(nm)
        names.append(nm)
        scene.snaps.append(Snap(nm, g.name, pairs[k][0], g.name, pairs[k][1], engage_time=round(engage, 4),
                                release_time=None if release is None else round(release, 4), stiffness=HOLD))  # fmt: skip

    for k in range(len(pairs)):
        off = None if o is None else max(o[0] + (o[1] - o[0]) * k / n, 1e-3)
        on = None if s is None else s[0] + (s[1] - s[0]) * (len(pairs) - 1 - k) / n
        if s is None:
            add(k, "", 0.0, off)
        elif o is None:
            add(k, "", on or 0.0, None)
        elif s[1] <= o[0]:  # open at first, shut, open again
            add(k, "", on or 0.0, off)
        else:  # shut at first, open, shut again
            add(k, "", 0.0, off)
            add(k, "_again", on or 0.0, None)
    c["held"], c["snaps"] = held, names
    return c
