# SPDX-License-Identifier: GPL-3.0-or-later
"""The eyes of a person made by age (``person``) in a render: the creator's eyeball with its own iris and clear cornea
(``skin_eyes``), as large as this body's sockets need, with the iris the size it is on people. Imported bodies keep
the eyes their file came with."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Linear colour of the white of the eye. The creator's (0.86, 0.82, 0.77) is as bright as paper; a real one is a light grey,
# L* about 78 and a little yellow.
WHITE = (0.56, 0.52, 0.47)
PUPIL_MM = 4.4  # under a cloudy sky; a child's are wider than a grown-up's
LIFT = 0.95  # an iris painted as it looks on a face, shade of the lids and all, against its own colour


def iris_colour(eyes: str) -> tuple[float, float, float]:
    from .person import EYE_COLOURS

    c = np.array(EYE_COLOURS[eyes]) / 255.0
    r, g, b = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) * LIFT
    return float(r), float(g), float(b)


def clear(radius: float, away: np.ndarray) -> np.ndarray:
    """How far from the middle of the eyeball its surface is, at angles ``away`` from the pupil: further over the cornea."""
    from .stores import CORNEA_R, LIMBUS

    front = np.sqrt(radius**2 - LIMBUS**2)
    h = front - np.sqrt(CORNEA_R**2 - LIMBUS**2)
    a = np.minimum(away, np.arcsin(LIMBUS / radius))
    return np.where(a < away, radius, h * np.cos(a) + np.sqrt(CORNEA_R**2 - (h * np.sin(a)) ** 2))


def places(package: str | Path, posed: np.ndarray):
    """(the eyeball's store, its cornea's (points, triangles, normals), [3x4 eye to world], the eyeball's radius) with the body at ``posed``, or None
    for a character that keeps the eyes its file came with."""
    from . import face, person, skin_eyes

    try:
        spec = person.spec_of(package)
    except ValueError:
        return None
    f = face.find(package)
    if spec is None or f is None or not f.cornea or len(posed) != f.points:
        return None
    out = []
    for ids, centre, _lids, _least in f.eyes:
        rest, now = f.rest[ids], np.asarray(posed, np.float64)[f.ids[ids]]
        a, b = rest.mean(0), now.mean(0)
        u, _s, vt = np.linalg.svd((rest - a).T @ (now - b))
        turn = (u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt).T  # rest to now
        frame = turn @ np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]).T  # eye frame: z out of the pupil, y up
        out.append(np.c_[frame, turn @ (centre - a) + b])
    radius = f.radius
    ball = skin_eyes.ball({"colour": iris_colour(spec.eyes), "white": WHITE, "pupil_mm": PUPIL_MM}, radius)
    return ball, skin_eyes.cornea(radius), out, radius
