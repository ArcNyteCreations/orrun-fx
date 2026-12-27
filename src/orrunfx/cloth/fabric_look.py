# SPDX-License-Identifier: GPL-3.0-or-later
"""How woven cloth takes light in a final render: threads, slubs and uneven yarn, one look for each fabric in ``WOVEN``.

The colour is a point attribute (``tint``: linear colour and roughness), so all pieces of one fabric share a material. The weave is laid
out in the pieces as they were cut (``uv``, metres), so it follows the grain and stays on the cloth as it moves."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..core import looks as L
from ..core import values as V
from ..core.values import attr, f, vec


@dataclass(frozen=True)
class Weave:
    thread: float  # metres from one thread to the next
    relief: float  # metres the threads stand proud
    twill: bool  # each row steps one thread over: slanting ribs
    slub: float  # metres the thick places in the yarn stand proud
    fuzz: float  # metres of loose fibre felted over the threads
    uneven: float  # how much the yarn's colour varies
    bloom: float  # light caught by the loose fibre at grazing angles, in the yarn's own colour


# wool for cloaks: heavy, and felted until the weave only half shows
WOVEN = {
    "wool": Weave(thread=0.0026, relief=0.00030, twill=True, slub=0.00045, fuzz=0.00060, uneven=0.40, bloom=0.30),
}
DARKEST = 0.022  # what the blackest dyed cloth still gives back of the light: a colour picked darker has no folds left to see


@lru_cache(maxsize=8)
def text(fabric: str) -> str:
    from ..core.look_nodes import N, bumped

    w = WOVEN[fabric]
    uv, tint = attr("uv", 2, "vector"), attr("tint", 4, default=(0.5, 0.5, 0.5, 0.9))
    x, y = uv.x, uv.y

    def noise(a, b, detail=2.0, seed=0.0):
        return V.noise(vec(a, b, V.const(seed), V.const(0.0)), 3, detail=detail, rough=0.55)

    # no thread runs quite straight
    x = x + (noise(x * 55.0, y * 55.0, 1.0, 3.0) - 0.5) * (1.6 * w.thread)
    y = y + (noise(x * 55.0, y * 55.0, 1.0, 7.0) - 0.5) * (1.6 * w.thread)
    a, b = x * (np.pi / w.thread), y * (np.pi / w.thread)
    if w.twill:
        rib = f("sin", a + b)
        over = rib * rib * (0.75 + 0.25 * f("sin", (a - b) * 2.0))
    else:
        over = 0.5 + 0.5 * f("sin", a) * f("sin", b)
    along, across = noise(x * 60.0, y * 300.0, 2.0, 11.0), noise(x * 300.0, y * 60.0, 2.0, 17.0)  # long thick places in weft and warp
    lumps, felt = noise(x * 95.0, y * 95.0, 3.0, 23.0), noise(x * 700.0, y * 700.0, 3.0, 29.0)
    height = over * w.relief + (along + across + lumps - 1.5) * w.slub + (felt - 0.5) * w.fuzz
    yarn = (along + across - 1.0) * 0.45 + (lumps - 0.5) * 0.7 + (felt - 0.5) * 0.7 + (noise(x * 9.0, y * 9.0, 3.0, 31.0) - 0.5) * 0.8
    tone = f("clamp", 1.0 + yarn * (2.0 * w.uneven), 0.35, 1.9) * (0.62 + 0.55 * over)  # dark between the threads
    dyed = [f("max", c, DARKEST) for c in (tint.x, tint.y, tint.z)]
    base = vec(*dyed) * tone
    n = bumped(height, V.const(1.0), V.const(1.0), N())
    one = L.Lobe(V.const((1.0, 1.0, 1.0)), {"base": V.to(base, 3), "roughness": V.to(tint.w, 1), "spec_level": V.const(0.12), "n": n,
                                            "sheen_w": V.const(w.bloom), "sheen_rough": V.const(0.55), "sheen": V.to(f("clamp", base * 2.0, 0.0, 1.0), 3)})  # fmt: skip
    return L.dump(L.Shader([one]), name=f"Woven {fabric}")


def attrs(uv: np.ndarray, normals: np.ndarray, colour, rough: float) -> dict[str, np.ndarray]:
    """What ``text``'s look reads, and the smooth normals (a look made of nodes shades each triangle flat without). ``colour``: linear."""
    return {"N": np.asarray(normals, np.float32), "uv": np.asarray(uv, np.float32)[:, :2],
            "tint": np.broadcast_to(np.array([*colour, rough], np.float32), (len(uv), 4)).copy()}  # fmt: skip
