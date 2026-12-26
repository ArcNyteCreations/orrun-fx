# SPDX-License-Identifier: GPL-3.0-or-later
"""How plate takes light in a final render: one look for each finish (``armor.FINISHES``), whatever the metal.

The metal is a point attribute (``tint``: linear colour and roughness), so all plates of one finish share a material. Marks
are laid out in the piece as it was made (``rest``, metres), so they stay on the metal as the plates move."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..core import looks as L
from ..core import values as V
from ..core.values import attr, f, vec


@lru_cache(maxsize=8)
def text(finish: str) -> str:
    from ..core.look_nodes import N, bumped

    from .armor import FINISHES

    _more, hammer, wear = FINISHES[finish]
    p, tint = attr("rest", 3, "vector"), attr("tint", 4, default=(0.6, 0.6, 0.6, 0.2))

    def noise(q, detail=3.0, rough=0.5):
        return V.noise(vec(q.x, q.y, q.z, 0.0), 3, detail=detail, rough=rough)

    def between(a, b, x):
        return f("smoothstep", a, b, x)

    base, rough = vec(tint.x, tint.y, tint.z), tint.w
    # no plate is quite even: wiping, handling and old polish
    cloudy = noise(p * 22.0, 4.0, 0.6)
    rough = rough * (0.80 + 0.40 * cloudy)
    height = noise(p * 9.0, 1.0) * 0.0005  # metres: a beaten plate is never quite flat
    if hammer:
        q = p * 105.0 + (noise(p * 60.0, 1.0) - 0.5) * 0.7
        cell = V.native("voronoi", 4, (3, 0, 0, 0, 0), vec(q.x, q.y, q.z, 0.0), V.const(1.0), V.const(0.0), V.const(0.5), V.const(2.0), V.const(0.0),
                        V.const(0.5), V.const(0.85)).x  # fmt: skip
        height = height + cell * cell * (0.0011 * hammer)
    if wear:
        # scratches run every way: thin lines where a stretched noise passes its middle
        lines = V.const(0.0)
        for k, (a, b) in enumerate((((190.0, 9.0, 14.0), 0.0), ((12.0, 160.0, 21.0), 5.3), ((30.0, 11.0, 210.0), 9.1))):
            n = noise(p * vec(*a) + b, 1.0)
            here = between(0.52, 0.66, noise(p * 13.0 + 3.0 * k, 2.0))
            lines = f("max", lines, (1.0 - between(0.0, 0.022, f("abs", n - 0.5))) * here)
        pits = between(0.66, 0.78, noise(p * 260.0, 2.0)) * between(0.45, 0.70, noise(p * 17.0 + 11.0, 3.0))
        spots = between(0.64, 0.74, noise(p * 85.0 + 31.0, 3.0)) * between(0.42, 0.62, noise(p * 7.0 + 17.0, 3.0))
        dark = between(0.50, 0.72, noise(p * 9.0 + 4.0, 5.0, 0.62))
        height = height - (lines * 0.00006 + pits * 0.00012 + spots * 0.00020) * wear
        rough = f("min", rough + (0.10 * lines + 0.25 * pits + 0.25 * spots + 0.16 * dark + 0.12 * noise(p * 5.0 + 21.0, 6.0, 0.68)) * wear, 0.85)
        grime = between(0.42, 0.66, noise(p * 5.0 + 21.0, 6.0, 0.68))
        base = base * (1.0 - (0.42 * dark + 0.45 * pits + 0.55 * spots + 0.25 * grime) * wear) + vec(0.05, 0.022, 0.008) * (pits * dark * wear)
    n = bumped(height, V.const(1.0), V.const(1.0), N())
    one = L.Lobe(V.const((1.0, 1.0, 1.0)), {"base": V.to(base, 3), "metallic": V.const(1.0), "roughness": V.to(rough, 1), "n": n})
    return L.dump(L.Shader([one]), name=f"{finish} plate")


def attrs(rest: np.ndarray, normals: np.ndarray, colour, rough: float) -> dict[str, np.ndarray]:
    """What ``text``'s look reads, and the smooth normals (a look made of nodes shades each triangle flat without). ``colour``: linear."""
    return {"N": np.asarray(normals, np.float32), "rest": np.asarray(rest, np.float32), "tint": np.broadcast_to(np.array([*colour, rough], np.float32), (len(rest), 4)).copy()}
