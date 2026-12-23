"""Ground and rock surfaces for the renderer. The numpy reference that ``slang/ground.slang`` is checked against (the
layers, their textures, weights, height blend and displacement) lives in ``orrunfx.look.ground``, because the brick
builders add the same textures' height to the shape and must work without this package; it is re-exported here.
"""

from __future__ import annotations

from orrunfx.look.ground import (  # noqa: F401  (re-exported)
    GEO_CELLS,
    LAYER_DT,
    LAYERS,
    MATERIALS,
    SIDE,
    STORE_DT,
    Ground,
    Layer,
    Maps,
    corner_weights,
    displacement,
    folder,
    layers_from_json,
    layers_json,
    maps,
    pack,
    pick_res,
    shade,
    texture_mips,
    weights_at,
)
