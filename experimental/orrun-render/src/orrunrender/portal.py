# SPDX-License-Identifier: GPL-3.0-or-later
"""See-through portals: two placed discs, and a ray that enters one goes on from the other (film mode, portal.slang).

A disc is a 3x4 matrix that places the unit circle of its own XY plane, facing +Z, with one scale for all axes. What
comes towards the front of one leaves through the front of the other, as if both were one doorway: moved, turned and
scaled with it, so what is seen through it has true parallax. A portal has no look of its own: what glows or sparkles
round it is separate things in the scene."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_PORTALS = 32  # every ray is tried against each of them


def place(centre=(0.0, 0.0, 0.0), direction=(0.0, -1.0, 0.0), radius: float = 1.0, turn: float = 0.0,
          up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """The 3x4 matrix of a disc at ``centre`` whose front looks along ``direction``, turned by ``turn`` degrees."""
    n = np.asarray(direction, np.float64)
    if not np.isfinite(n).all() or np.linalg.norm(n) < 1e-9 or not radius > 0.0:
        raise ValueError("a portal needs a direction and a radius above 0")
    n = n / np.linalg.norm(n)
    u = np.asarray(up, np.float64)
    if np.linalg.norm(np.cross(u, n)) < 1e-6 * max(float(np.linalg.norm(u)), 1e-12):
        u = np.array([0.0, 1.0, 0.0])
    x = np.cross(u, n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    a = np.deg2rad(turn)
    x, y = np.cos(a) * x + np.sin(a) * y, np.cos(a) * y - np.sin(a) * x
    return np.column_stack([radius * x, radius * y, radius * n, np.asarray(centre, np.float64)])


@dataclass
class Portal:
    """``here`` shows what is at ``there``, and with ``both_ways`` the other way round too."""

    here: np.ndarray
    there: np.ndarray
    both_ways: bool = True

    def __post_init__(self):
        for k in ("here", "there"):
            m = np.asarray(getattr(self, k), np.float64)
            if m.shape == (4, 4):
                m = m[:3]
            if m.shape != (3, 4) or not np.isfinite(m).all():
                raise ValueError("a portal's place is a 3x4 matrix")
            s = np.linalg.norm(m[:, :3], axis=0)
            if s.min() <= 0.0 or np.linalg.det(m[:, :3]) <= 0.0 or np.abs(m[:, :3].T @ m[:, :3] - np.eye(3) * s[0] ** 2).max() > 1e-3 * s[0] ** 2:
                raise ValueError("a portal can be moved, turned and scaled evenly, not stretched or mirrored")
            setattr(self, k, m)

    def through(self, back: bool = False) -> np.ndarray:
        """The 3x4 matrix that carries what enters ``here`` out of ``there`` (``back``: the other way)."""
        a, b = (self.there, self.here) if back else (self.here, self.there)
        inv = np.linalg.inv(a[:, :3])
        r = b[:, :3] @ np.diag([-1.0, 1.0, -1.0]) @ inv  # in at the front of one, out at the front of the other
        return np.column_stack([r, b[:, 3] - r @ a[:, 3]])


def rows(portals: list[Portal]) -> np.ndarray:
    """R.g_portal: the number of ways through, then 5 rows each: the matrix, centre and radius, front and scale."""
    out: list = []
    for p in portals:
        for back in (False, True) if p.both_ways else (False,):
            a, t = (p.there if back else p.here), p.through(back)
            r = float(np.linalg.norm(a[:, 0]))
            out += [*t, [*a[:, 3], r], [*(a[:, 2] / r), float(np.linalg.norm(t[:, 0]))]]
    return np.array([[len(out) / 5, 0.0, 0.0, 0.0], *out], np.float32)
