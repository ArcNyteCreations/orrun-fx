# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth on a character whose skin follows its skeleton: the cloth meets the skin on its way through each frame."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")
pytest.importorskip("newton")
pytest.importorskip("pxr")

from orrunfx_stub_arm import stub_arm_package  # noqa: E402

from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.core.simulation import Simulation  # noqa: E402
from orrunfx.scene.scene import Character, PoseKey, Scene, Strap  # noqa: E402

LEVEL = {"upperarm01.L": (0.0, -45.0, 0.0)}  # the stub arm held out level along +x
RAISED = {"upperarm01.L": (0.0, -60.0, 0.0)}


@pytest.fixture(scope="module", autouse=True)
def device():
    from orrunfx.solvers.cloth_unified import available

    ok, why = available()
    if not ok:
        pytest.skip(why)


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return stub_arm_package(tmp_path_factory.mktemp("arm"))


def arm_scene(package, mode="one_way", keys=None):
    s = Scene()
    s.settings.device = "cpu"
    s.settings.cloth_backend = "unified"
    s.characters.append(Character("arm", package, keys=keys or [PoseKey(0.0, LEVEL)]))
    s.straps.append(Strap("towel", (0.35, -0.12, 1.48), (0.35, 0.12, 1.48), width=0.1, material="cotton",
                          across=(1, 0, 0), resolution=0.02))
    s.coupling.append({"source": "character", "target": "cloth", "mode": mode})
    return s


@pytest.mark.parametrize(("mode", "keys"), [
    ("one_way", [PoseKey(0.0, LEVEL), PoseKey(0.4, RAISED)]),
    ("lagged", [PoseKey(0.0, LEVEL), PoseKey(0.4, RAISED)]),
    ("lagged", None),
])
def test_a_towel_rides_the_arm(package, mode, keys):
    sim = Simulation(arm_scene(package, mode, keys))
    try:
        sim.step(12)
        p = sim.solvers["cloth"].positions("towel")
        skin = sim.solvers["character"].skin_mesh("arm")[0]
        near = np.abs(skin[:, 0] - np.median(p[:, 0])) < 0.05
        top = skin[near, 2].max()
        assert top - 0.003 < p[:, 2].max() < top + 0.02  # it lies on the arm: neither left inside it nor in the air
    finally:
        sim.close()


def test_the_cloth_sees_the_same_skin_as_everyone(package):
    """Running the skin a frame ahead for the cloth leaves the frames themselves as they are without cloth."""
    keys = [PoseKey(0.0, LEVEL), PoseKey(0.4, RAISED)]
    with_cloth, bare = arm_scene(package, keys=keys), arm_scene(package, keys=keys)
    bare.straps, bare.coupling = [], []
    skins = []
    for s in (with_cloth, bare):
        sim = Simulation(s)
        try:
            sim.step(7)
            skins.append(sim.solvers["character"].skin_mesh("arm")[0].copy())
        finally:
            sim.close()
    np.testing.assert_array_equal(*skins)


def test_only_cloth_presses_on_characters():
    e = Engine()
    assert {"source": "character", "target": "cloth", "mode": "lagged"} in e.set_coupling("character", "cloth", "lagged")
    with pytest.raises(CommandError, match="one_way"):
        e.set_coupling("character", "liquid", "lagged")
