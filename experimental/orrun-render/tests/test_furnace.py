"""White furnace (target 1) on Slang film mode: a white object under a uniform white sky disappears; a grey
convex one shows exactly albedo times the sky. The Principled lobes (metal, glass, coat, sheen) keep their energy."""

import pytest

from orrunrender.bench.run import FURNACE_MAX_ERR, furnace_case


@pytest.mark.parametrize("kind,albedo", [("mesh", 0.8), ("mesh", 1.0), ("metal", 1.0), ("glass", 1.0), ("coat", 1.0),
                                         ("sheen", 1.0)])
def test_furnace(kind, albedo):
    r = furnace_case(kind, albedo, 24, 256, None)
    assert r["error"] <= FURNACE_MAX_ERR, r
