# SPDX-License-Identifier: GPL-3.0-or-later
"""Several rocks of one kind lying on level ground: a few different ones, each used many times at its own size and
turn. The result is an assembly of brick stores."""

from __future__ import annotations

import math

import numpy as np

from .shape import RockSpec, with_


def placed(spec: RockSpec, count: int, spread: float, vary: float, seed: int, variants: int):
    """(variant, scale, turn in degrees, x, y) of each rock: thrown at random, bigger ones first, without overlap
    while there is room."""
    rng = np.random.default_rng(seed * 2654435 + 17)
    size = np.sort(np.exp(rng.uniform(-1, 1, count) * math.log(1 + vary)))[::-1]
    r = 0.42 * math.hypot(spec.size[0], spec.size[1]) * size
    xy = np.zeros((count, 2))
    for i in range(count):
        best, room = np.zeros(2), -np.inf
        for _ in range(40):
            a, d = rng.uniform(0, 2 * math.pi), spread * math.sqrt(rng.random())
            q = np.array([d * math.cos(a), d * math.sin(a)])
            free = float((np.linalg.norm(xy[:i] - q, axis=1) - r[:i] - r[i]).min()) if i else 0.0
            if free > room:
                best, room = q, free
            if room >= 0:
                break
        xy[i] = best
    return [(int(rng.integers(variants)), float(size[i]), float(rng.uniform(0, 360)), *xy[i]) for i in range(count)]


def assemble(stores: list, spec: RockSpec, rows, cell: float, name: str, tall: list[float]):
    """``tall``: the height of each of the ``stores``, whose middles lie at their origins."""
    from ..unified.bricks import BrickStore

    root = BrickStore(np.zeros(3), float(cell), [], lipschitz=1.0, dense_top=False, name=name)
    for v, st in enumerate(stores):
        M = []
        for k, s, turn, x, y in rows:
            if k != v:
                continue
            a = math.radians(turn)
            m = np.eye(3, 4)
            m[:, :3] = s * np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            m[:, 3] = (x, y, 0.5 * (s * tall[v] - spec.size[2]))  # they stand on the level of the first one's foot
            M.append(m)
        if M:
            root.instance(st, np.stack(M))
    root.lipschitz = max((r.lipschitz for r in root.refs), default=1.0)
    return root


def variant(spec: RockSpec, k: int, vary=(0.0, 0.0, 0.0)) -> RockSpec:
    """The ``k``-th different rock: another seed, slightly other proportions, and each side ``vary`` larger or smaller."""
    if k == 0 and max(vary) <= 0:
        return spec
    r = np.random.default_rng(spec.seed * 31 + k)
    f = r.uniform(0.85, 1.18, 3) if k else np.ones(3)
    f = f * np.exp(r.uniform(-1, 1, 3) * np.log1p(np.asarray(vary, np.float64)))
    return with_(spec, seed=spec.seed + 1009 * k, size=tuple(float(a * b) for a, b in zip(spec.size, f, strict=True)))
