# SPDX-License-Identifier: GPL-3.0-or-later
"""Moving air for fibres: the gas solver's velocity sampled at every fibre point (docs/HAIR.md, H7b).

Read only: the gas solver's own sampler (``gas.grid.velocity``: staggered faces plus the domain's wind,
still air outside the busy tiles) is called on its ``GasField``; nothing in the gas code changes.
"""

from __future__ import annotations

import warp as wp

from ..gas.grid import GridView
from ..gas.grid import velocity as gas_velocity


@wp.kernel
def _sample(g: GridView, u: wp.array(dtype=float), v: wp.array(dtype=float), w: wp.array(dtype=float),
            x: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    out[p] = gas_velocity(g, u, v, w, x[p])


def sample_wind(field, x: wp.array, out: wp.array) -> None:
    """Write the air velocity at each point of ``x`` into ``out`` (same length, same device)."""
    wp.launch(_sample, x.shape[0], [field.view, field.u, field.v, field.w, x, out], device=x.device)
