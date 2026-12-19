"""White furnace (target 1) on Slang film mode: a white object under a uniform white sky disappears; a grey
convex one shows exactly albedo times the sky. The Principled lobes (metal, glass, coat, sheen) keep their energy."""

import pytest

from orrunrender.bench.run import FURNACE_MAX_ERR, furnace_case


@pytest.mark.parametrize("kind,albedo", [("mesh", 0.8), ("mesh", 1.0), ("metal", 1.0), ("glass", 1.0), ("coat", 1.0),
                                         ("sheen", 1.0), ("aniso_metal", 1.0), ("aniso_glass", 1.0), ("eon", 1.0),
                                         ("film_metal", 1.0), ("coat_dark", 1.0)])
def test_furnace(kind, albedo):
    r = furnace_case(kind, albedo, 24, 256, None)
    # anisotropic glass reads Cycles' isotropic energy tables at the rms alpha: ~0.5% bright at anisotropy 0.6
    assert r["error"] <= (0.008 if kind == "aniso_glass" else FURNACE_MAX_ERR), r
