# SPDX-License-Identifier: GPL-3.0-or-later
"""The smooth union of round-cone rows at many points, from the compiled core (``cone_fold``).

Extracting a creature's skin needs a few hundred thousand points against a thousand-odd rows. Rows are folded in row order
with the polynomial smooth minimum, as in ``body.py``. A row further than the running distance plus its blend radius is
skipped: the smooth minimum's weight is then exactly zero, so the result does not change.
"""

from __future__ import annotations

import numpy as np

from ....core import native


class RowField:
    """``sdf(points)`` and ``project(points)`` over fixed rows."""

    def __init__(self, a, b, ra, rb, k):
        self._rows = (np.asarray(a, np.float64).reshape(-1, 3), np.asarray(b, np.float64).reshape(-1, 3),
                      np.stack([np.asarray(ra, np.float64), np.asarray(rb, np.float64)], 1), np.maximum(np.asarray(k, np.float64), 1e-7))  # fmt: skip

    def eval(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return native.core("cone_fold").cone_fold(np.ascontiguousarray(points, np.float64).reshape(-1, 3), *self._rows)

    def sdf(self, points: np.ndarray) -> np.ndarray:
        return self.eval(points)[0]

    def project(self, points: np.ndarray, steps: int = 2) -> np.ndarray:
        p = np.asarray(points, np.float64).reshape(-1, 3).copy()
        for _ in range(steps):
            d, g = self.eval(p)
            p -= d[:, None] * g
        return p

    @classmethod
    def outer(cls, posed_body) -> RowField:
        """The skin of a ``body.PosedBody``: rows grown by their fat, blended by the skin radius."""
        pr = posed_body.primitives()
        return cls(pr["a"], pr["b"], pr["ra"], pr["rb"], pr["k"])
