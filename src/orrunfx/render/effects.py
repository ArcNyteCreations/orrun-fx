# SPDX-License-Identifier: GPL-3.0-or-later
"""The effects of a geometry (``core/effects.py``) as things in an orrunrender Scene."""

from __future__ import annotations

import numpy as np

from ..core import effects as E


def add_effects(b, name: str, geo) -> None:
    """What ``geo`` holds besides surfaces and hair, into ``b``'s scene (``render/orrun.py`` ``_Builder``)."""
    p = E.parts(geo)
    b.notes += p.notes
    if not p:
        return
    fps = float(getattr(getattr(b.shot.scene, "settings", None), "fps", 24.0) or 24.0)
    sc = b.sc
    for r, add in ((p.points, sc.add_points), (p.curves, sc.add_curves)):
        if r is None:
            continue
        kw = dict(colour=np.clip(r.colour, 0.0, 1.0) ** 2.2, emission=r.glow, velocity=r.v / fps, name=name)
        if r.counts is None:
            add(r.P, r.radius, **kw)
        else:
            add(r.P, r.counts, r.radius, **kw)
        b._grow(r.P)
    for s in p.sheets:
        d = s.settings
        kw = {k: d[k] for k in ("brightness", "opacity", "pattern", "scale", "amount", "sharpness", "change", "rim",
                                "rim_width", "contact", "distortion", "lens", "seed") if k in d}
        for k in ("colour", "colour2", "offset"):
            if k in d:
                kw[k] = tuple(d[k])
        sc.add_energy(s.P, s.tris, level=s.level, rest=s.rest, normals=s.normals, tint=s.tint, hits=d.get("hits") or None, name=name, **kw)
        b._grow(s.P)
    _holes(b, name, p)
    _portals(b, p)
    if p.stars is not None:
        from orrunrender.hole import Stars

        if sc.stars is not None:
            b.notes.append("one star sky a scene: the last one is drawn")
        sc.stars = Stars(**{k: v for k, v in p.stars.items() if k in ("density", "brightness", "size", "band", "colour", "seed")})
    if p.gas:
        vol = E.gas_volume(geo)
        if vol is not None:
            b.volume(vol, nodes=vol.get("nodes", ""))
            t = np.asarray(vol["tiles"], np.float64) * 8.0 * vol["voxel_size"] + np.asarray(vol["translation"])
            b._grow([t.min(0), t.max(0) + 8.0 * vol["voxel_size"]])


def _holes(b, name: str, p) -> None:
    from orrunrender.hole import BlackHole

    for d, ring in p.holes:
        if b.sc.hole is not None:
            b.notes.append("one black hole a scene bends light: the others are left out")
            return
        c, _, n, r = E.ring_frame(ring)
        kw = {k: v for k, v in d.items() if k in ("reach", "disk", "inner", "outer", "thickness", "brightness", "opacity",
                                                  "temperature", "falloff", "streaks", "detail", "turn", "shift", "seed")}
        b.sc.hole = BlackHole(position=tuple(c), radius=r, normal=tuple(n), tint=tuple(d.get("tint", (1.0, 1.0, 1.0))),
                              name=name, **kw)
        w = r * (b.sc.hole.outer if b.sc.hole.disk else 3.0)
        b._grow([c - w, c + w])


def _portals(b, p) -> None:
    from orrunrender.portal import MAX_PORTALS, Portal

    for d, here, there in p.portals:
        if len(b.sc.portals) >= MAX_PORTALS:
            b.notes.append(f"at most {MAX_PORTALS} portals a scene: the others are left out")
            return
        m = []
        for ring in (here, there):
            c, x, n, r = E.ring_frame(ring)
            m.append(np.column_stack([r * x, r * np.cross(n, x), r * n, c]))
        b.sc.portals.append(Portal(m[0], m[1], bool(d.get("both_ways", True))))
        b._grow(here)
