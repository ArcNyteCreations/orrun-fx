"""FR6 volumes: Principled Volume (Cycles' model) over sparse 8^3 leaf grids, by delta / ratio tracking.

Each check has a closed form: Beer-Lambert through a cube, per-channel absorption colour, a white furnace,
blackbody emission (luminance and colour as Cycles), single scattering of a sun with the HG phase."""

import numpy as np
import pytest

from orrunrender.volume import Grid, Volume


def cube(val, n=2, vs=0.0625):
    """n^3 leaves of constant ``val``, a cube of side n * 8 * vs centred on the origin."""
    tiles = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    side = n * 8 * vs
    return Grid(tiles, np.full((len(tiles), 8, 8, 8), val, np.float32), vs, (-side / 2 + vs / 2,) * 3)


def test_grids_must_share_the_lattice():
    d = cube(1.0)
    with pytest.raises(ValueError):
        Volume(d, flame=Grid(d.tiles, d.blocks, d.voxel_size * 2, d.translation))


