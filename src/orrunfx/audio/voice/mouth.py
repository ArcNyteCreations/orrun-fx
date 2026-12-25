# SPDX-License-Identifier: GPL-3.0-or-later
"""How big a head's face shapes are, and what each does to its lips, so that one head can wear another's speech.

Every head's shapes have their own size: a full ``jawOpen`` is 28 mm on one head and 45 mm on another. ``measure`` takes a
head's rest points and shapes and gives those sizes in distances between its eyes, plus how far each shape lifts the middle
of the upper and of the lower lip. ``FaceTrack.worn`` (lipsync.py) uses two of these to pass speech from head to head.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPOTS = (-0.12, 0.0, 0.12)  # where the lips are measured, from the middle, in eye distances
NEAR = 0.07  # eye distances: lip points no farther apart than this at rest face each other


@dataclass
class Mouth:
    """``sizes``: how far each shape moves its farthest point. ``lifts`` (2, shapes): how far each lifts the upper and the lower
    lip, or None where the lips were not found. Both in eye distances. ``spots``: the (upper, lower) points measured."""

    names: tuple[str, ...]
    sizes: np.ndarray
    lifts: np.ndarray | None
    spots: np.ndarray

    def even(self, name: str) -> float:
        """A shape's size with left and right counted as one, so that a face stays as even as it was."""
        both = {name.replace("Left", "Right"), name.replace("Right", "Left")}
        got = [float(self.sizes[self.names.index(n)]) for n in both if n in self.names]
        return float(np.mean(got)) if got else 0.0


def lift(moves: np.ndarray, spots: np.ndarray) -> np.ndarray:
    """(..., 2) how far the upper and the lower lip go up in ``moves`` (..., points, 3), Z up."""
    return np.stack([moves[..., spots[:, k], 2].mean(-1) for k in (0, 1)], -1)


def measure(names, rest: np.ndarray, shapes: np.ndarray, eyes: np.ndarray) -> Mouth:
    """``rest`` (points, 3) and ``shapes`` (names, points, 3) with Z up and the face towards -Y; ``eyes`` (2, 3) their centres."""
    names = tuple(names)
    apart = float(np.linalg.norm(eyes[0] - eyes[1]))
    sizes = np.linalg.norm(shapes, axis=2).max(1) / apart
    spots = _lips(names, (rest - eyes.mean(0)) / apart, shapes)
    return Mouth(names, sizes, None if spots is None else lift(shapes, spots).T / apart, np.zeros((0, 2), int) if spots is None else spots)


def _lips(names: tuple[str, ...], at: np.ndarray, shapes: np.ndarray) -> np.ndarray | None:
    """(spots, 2) points of the upper and the lower lip that face each other. The lips are what their own shapes move: that keeps
    out the teeth and the tongue, which go with the jaw alone."""
    from scipy.spatial import cKDTree

    need = ("jawOpen", "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLowerDownLeft", "mouthLowerDownRight")
    if not set(need) <= set(names):
        return None
    jaw, *lips = (shapes[names.index(n), :, 2] for n in need)
    raised, lowered = lips[0] + lips[1], -lips[2] - lips[3]
    middle = np.abs(at[:, 0]) < 0.3
    up = np.flatnonzero(middle & (raised > 0.3 * raised.max()) & (-jaw < 0.2 * -jaw.min()))
    low = np.flatnonzero(middle & (lowered > 0.3 * lowered.max()) & (-jaw > 0.35 * -jaw.min()))
    if not len(up) or not len(low):
        return None
    far, other = cKDTree(at[up]).query(at[low])
    out = []
    for x in SPOTS:
        here = np.flatnonzero((far < NEAR) & (np.abs(at[low, 0] - x) < 0.05))
        if not len(here):
            return None
        k = here[np.argmin(at[low[here], 1])]  # the pair farthest in front: the edge that shows
        out.append((up[other[k]], low[k]))
    return np.array(out)
