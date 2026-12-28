# SPDX-License-Identifier: GPL-3.0-or-later
"""A tile grid with its fields in numpy, to test the tile bookkeeping (gas/tiles.py) without a graphics device."""

import numpy as np

from orrunfx.gas.tiles import TILE_VOXELS, HostTiles


class TileGrid(HostTiles):
    def __init__(self, lo, hi, dx, **kw):
        self.fields = {}
        super().__init__(lo, hi, dx, **kw)

    def add_field(self, name, dtype=np.float32):
        self.fields[name] = np.zeros(self.capacity * TILE_VOXELS, dtype)

    def _grow_fields(self, old, capacity):
        for name, f in self.fields.items():
            self.fields[name] = np.concatenate([f, np.zeros((capacity - old) * TILE_VOXELS, f.dtype)])

    def _zero_slots(self, slots):
        for f in self.fields.values():
            f.reshape(-1, TILE_VOXELS)[slots] = 0

    def _upload(self, changed=True):
        pass

    def field_numpy(self, name):
        return self.fields[name]

    def set_dense(self, name, data):
        self.fields[name][:] = self.dense_blocks(name, data).reshape(-1)
