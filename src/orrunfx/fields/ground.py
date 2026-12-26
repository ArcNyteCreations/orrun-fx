# SPDX-License-Identifier: GPL-3.0-or-later
"""The surface of terrain and rocks: scanned layers (rock, soil, moss, snow ...) mixed by weights that live in the
bricks (docs/plans/rocks-and-ground.md). The textures and the shader's numpy twin are in ``orrunfx.look.ground``.

A store with a ground surface carries ``store.ground`` (a :class:`Surface`: its layers and the cell their height was
built into the shape at) and the voxel channel ``ground``: six layer weights, a tint (0.5 = none) and how much
the textures are laid on from above.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

CHANNEL = "ground"
WIDTH = 8
TINT, UP = 6, 7
# the scanned materials a layer can be (orrunfx.look.ground.MATERIALS, which is not loaded with the nodes)
MATERIALS = ("grey rock", "granite", "scree", "dirt", "grass", "sand", "snow", "sandstone", "basalt", "limestone", "slate",
             "marble", "tuff", "moss", "lichen", "fresh snow", "packed snow", "old snow")
# the outline a texture's height gets where the surface leans: laid on from above up to this lean, from the sides past it
UP_LO, UP_HI = 0.55, 0.85


@dataclass(frozen=True)
class Surface:
    layers: tuple  # orrunfx.look.ground.Layer
    cell: float = 0.0  # 0: the textures' height is not in the shape (their relief shows as shading only)

    def meta(self) -> dict:
        from ..look.ground import layers_json

        return json.loads(layers_json(self.layers, self.cell))

    @classmethod
    def from_meta(cls, d: dict) -> Surface:
        from ..look.ground import layers_from_json

        return cls(*layers_from_json(json.dumps(d)))


def layers_of(materials, tints=None, scale: float = 1.0, height: float = 1.0, midlevel: float = 0.5, fine: float = 1.0) -> tuple:
    """The palette's layers. ``height`` 0: the textures' height is not built into the shape, so it is all shading, at its
    real size. ``midlevel`` (0..1): the height in a texture that stays on the shape's own surface."""
    from ..look.ground import Layer

    tints = tints or [(1.0, 1.0, 1.0)] * len(materials)
    return tuple(Layer(m, tuple(t), float(scale), float(height) or 1.0, 0.5 - float(midlevel), float(fine)) for m, t in zip(materials, tints, strict=True))


# how each rock breaks on a whole face: (the crag laid over it, x that scan's own size); what is not solid rock has none
CRAG_OF = {"grey rock": ("blocks", 1.0), "granite": ("blocks", 1.5), "basalt": ("blocks", 1.0), "marble": ("blocks", 1.2),
           "sandstone": ("beds", 1.2), "limestone": ("beds", 1.0), "slate": ("beds", 0.8), "tuff": ("beds", 1.2)}


def cragged(layer, much: float, size: float = 1.0):
    """The rock layer with whole cliff faces laid over it: cracks and broken blocks metres wide."""
    from dataclasses import replace

    if much <= 0 or layer.material not in CRAG_OF:
        return layer
    crag, own = CRAG_OF[layer.material]
    return replace(layer, crag=crag, crags=float(much), crag_size=own * float(size))


def scanned() -> bool:
    """Whether the photo-scanned surfaces are on this computer (component ``ground-textures``)."""
    import os
    from pathlib import Path

    d = os.environ.get("ORRUNFX_GROUND_DIR")
    return bool(d) and any(Path(d).glob("*_disp_2k.jpg"))


def textures() -> str:
    """Which textures give the ground its height now: part of what a built model is known by, since the bricks hold it.
    The scans that are there count too: a newer set of them goes into the same folder."""
    import os
    from pathlib import Path

    d = os.environ.get("ORRUNFX_GROUND_DIR", "")
    return f"{d} {' '.join(sorted(p.stem for p in Path(d).glob('*_disp_2k.jpg')))}" if scanned() else ""


def channel():
    from ..unified.bricks import VoxelChannel

    return VoxelChannel(CHANNEL, "u8", width=WIDTH, rate=2)


def up_of(nz) -> np.ndarray:
    """How much the textures come from above on a surface whose normal's height is ``nz``."""
    t = np.clip((np.asarray(nz, np.float64) - UP_LO) / (UP_HI - UP_LO), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def packed(weights, tint, up) -> np.ndarray:
    """(..., 8) uint8 of the channel from (..., k <= 6) weights, the tint and ``up``."""
    w = np.asarray(weights, np.float32)
    out = np.zeros((*w.shape[:-1], WIDTH), np.float32)
    out[..., : w.shape[-1]] = w / np.maximum(w.sum(-1, keepdims=True), 1e-6)
    out[..., TINT] = tint
    out[..., UP] = up
    return np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8)


def set_surface(store, surface: Surface, values) -> None:
    """Give ``store`` the surface: ``values(p (m, 3)) -> (m, 8)`` uint8 (:func:`packed`) at the channel's samples."""
    ch = channel()
    store.voxel_channels[CHANNEL] = ch
    for lv, L in enumerate(store.levels):
        p = store.sample_points(ch, lv).reshape(-1, 3)
        L.voxels[CHANNEL] = np.asarray(values(p), np.uint8).reshape(len(L), ch.side**3, WIDTH)
    store.ground = surface
