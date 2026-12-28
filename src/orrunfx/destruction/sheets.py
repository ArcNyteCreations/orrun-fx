# SPDX-License-Identifier: GPL-3.0-or-later
"""Metal for thin sheets: what each kind weighs, how stiff it is, where it yields and tears, and the plain plate's mesh."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SheetMaterial:
    name: str
    density: float  # kg/m^3
    youngs: float  # Pa
    poisson: float
    yield_stress: float  # Pa
    tear_strain: float  # stretch at which a weld or the sheet itself gives
    sound: str
    ultimate: float = 0.0  # Pa, stress at tear_strain (linear strain hardening from yield to here)


SHEETS = {
    "sheet_steel": SheetMaterial("sheet_steel", 7850.0, 200e9, 0.29, 250e6, 0.25, "steel", 400e6),
    "aluminium": SheetMaterial("aluminium", 2700.0, 69e9, 0.33, 95e6, 0.15, "aluminium", 110e6),
    "titanium": SheetMaterial("titanium", 4500.0, 110e9, 0.34, 830e6, 0.20, "titanium", 900e6),
    # solid parts modeled with fields that are thin enough to bend (docs/FIELD_MODELING.md, F3c)
    "steel": SheetMaterial("steel", 7850.0, 200e9, 0.29, 350e6, 0.20, "steel", 600e6),
    "spring_steel": SheetMaterial("spring_steel", 7850.0, 205e9, 0.29, 1200e6, 0.08, "steel", 1500e6),
}


def sheet_material(name: str) -> SheetMaterial:
    try:
        return SHEETS[name]
    except KeyError:
        raise ValueError(f"metal sheet material must be one of {list(SHEETS)}") from None


def plate_mesh(width: float, height: float, resolution: float) -> tuple[np.ndarray, np.ndarray]:
    """A flat plate in its own x-y plane, centred, as triangles about ``resolution`` across (alternating
    diagonals, so it has no built-in fold direction)."""
    nx = max(2, int(math.ceil(width / resolution)))
    ny = max(2, int(math.ceil(height / resolution)))
    xs = np.linspace(-width / 2, width / 2, nx + 1)
    ys = np.linspace(-height / 2, height / 2, ny + 1)
    v = np.array([[x, y, 0.0] for y in ys for x in xs])
    f = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i, (j + 1) * (nx + 1) + i + 1
            if (i + j) % 2 == 0:
                f += [(a, b, d), (a, d, c)]
            else:
                f += [(a, b, c), (b, d, c)]
    return v, np.array(f, np.int64)
