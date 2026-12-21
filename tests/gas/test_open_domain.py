# SPDX-License-Identifier: GPL-3.0-or-later
"""Gas without a box (docs/plans/sims-cache-boxless.md gates G1-G4): smoke spreads past the nominal box at open
sides, two plumes a kilometre apart cost what each costs alone, what culling puts to sleep is counted, and the tile
budget stops the spread without a crash. G0 (an open domain whose smoke stays inside the old box gives the old
boxed result bit for bit, both engines) is run against main with ``python -m orrunfx.gas.index_gate``."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pytest

from orrunfx.gas import open_gate
from orrunfx.gas.settings import SPHERE, Channel, GasSettings, Source
from orrunfx.gas.tiles import LO_Z

vk = pytest.importorskip("orrunfx.gas.vk")


@pytest.fixture(autouse=True)
def _device_or_skip():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def _solver(**kw) -> vk.VkGasSolver:
    st = GasSettings(**{"lo": (-0.32, -0.32, 0.0), "hi": (0.32, 0.32, 0.64), "dx": 0.04, "closed": LO_Z,
                        "scalar_advection": "conservative", "vorticity": 0.0, **kw})
    return vk.VkGasSolver(st, [Channel("density"), Channel("temperature", threshold=0.5)])


def test_g1_a_two_tile_margin_matches_a_wider_one():
    """G1 (CI form): the puff rises past the box top; pad 2 against pad 4 within the gate's limits (the full gate,
    pad 8 as reference, is ``python -m orrunfx.gas.open_gate``; its numbers are in the PR)."""
    two, four = open_gate.run_puff(2, steps=30), open_gate.run_puff(4, steps=30)
    assert two["top"] > 0.64  # it left the nominal box through the open top
    assert open_gate.compare(two, four) == []


def test_g2_what_culling_drops_is_counted():
    """G2: no sources, a puff left to thin out: tiles under the threshold fall asleep, and the mass on the grid plus
    the counted loss stays the starting mass to 1e-4."""
    st = GasSettings(lo=(-0.32, -0.32, 0.0), hi=(0.32, 0.32, 0.64), dx=0.04, closed=LO_Z, vorticity=0.0,
                     scalar_advection="conservative", pad=1)
    s = vk.VkGasSolver(st, [Channel("density", threshold=0.05), Channel("temperature", threshold=50.0)])
    try:
        s.sources = [replace(open_gate.PUFF)]
        s.step(1 / 24)
        s.sources = []
        m0 = s.total("density")
        for _ in range(50):
            s.step(1 / 24)
        assert s.lost.get("density", 0.0) > 0.0  # culling did drop something
        assert s.total("density") + s.lost["density"] == pytest.approx(m0, rel=1e-4)
    finally:
        s.close()


def _plume_at(x: float, steps: int = 6) -> tuple[int, float, list]:
    s = _solver()
    try:
        s.sources = [replace(open_gate.PUFF, transform=(x, 0.0, 0.15, 0, 0, 0, 1))]
        for _ in range(steps):
            s.step(1 / 24)
        return s.grid.n_active, s.total("density"), s.grid.active_tiles()
    finally:
        s.close()


def test_g3_two_plumes_a_kilometre_apart_cost_what_each_costs_alone():
    """G3: tiles live where the smoke is, not in a box: plumes at x = 0 and x = 1 km awake exactly the tiles the two
    awake alone, and carry the same smoke."""
    a, b = _plume_at(0.0), _plume_at(1000.0)
    s = _solver()
    try:
        s.sources = [replace(open_gate.PUFF), replace(open_gate.PUFF, transform=(1000.0, 0.0, 0.15, 0, 0, 0, 1))]
        for _ in range(6):
            s.step(1 / 24)
        assert s.grid.n_active == a[0] + b[0]
        assert s.total("density") == pytest.approx(a[1] + b[1], rel=1e-5)
        tiles = {tuple(t) for t in s.grid.active_tiles()}
        assert tiles == {tuple(t) for t in a[2]} | {tuple(t) for t in b[2]}
    finally:
        s.close()


def test_g4_the_tile_budget_stops_the_spread_without_a_crash(caplog):
    """G4: a source wider than the budget: one warning, never more awake tiles than the budget, and steps go on."""
    s = _solver(max_tiles=20)
    try:
        s.sources = [Source(shape=SPHERE, transform=(0, 0, 0.3, 0, 0, 0, 1), size=(0.3,) * 3,
                            values={"density": 1.0, "temperature": 300.0})]
        with caplog.at_level(logging.WARNING, logger="orrunfx.gas.vk"):
            for _ in range(4):
                s.step(1 / 24)
                assert s.grid.n_active <= 20
        assert s.budget_hit
        assert sum("max_tiles" in r.getMessage() for r in caplog.records) == 1
        assert np.isfinite(s.total("density"))
    finally:
        s.close()


def test_the_viewport_leaf_table_stays_bounded_for_smoke_spread_far_apart():
    """Open smoke can leave tiles a kilometre apart: the viewport's dense leaf table keeps a bounded window."""
    from orrunfx.app.vk.gas_volume import leaf_table, leaf_window

    near = np.array([[x, y, 0] for x in range(4) for y in range(4)])
    far = np.array([[200_000, 0, 0]])
    tiles = np.concatenate([near, far])
    keep = leaf_window(tiles, cap=4096)
    assert set(keep.tolist()) == set(range(len(near)))  # the far tile is left out of the viewport only
    leaf, _, dim = leaf_table(tiles[keep])
    assert leaf.size == int(np.prod(dim)) <= 4096
    assert len(leaf_window(near, cap=4096)) == len(near)  # a compact plume keeps every tile
