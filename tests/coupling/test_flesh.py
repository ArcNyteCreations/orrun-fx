# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate F1 (docs/plans/sims-together.md): cloth presses on a character's flesh and the flesh gives way."""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytest.importorskip("splatchar")
pytest.importorskip("slangpy")
pytest.importorskip("newton")
pytest.importorskip("pxr")

from orrunfx_stub_arm import stub_arm_package  # noqa: E402

from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.core.simulation import Simulation  # noqa: E402
from orrunfx.coupling.body import PRESSURE_CAP, BodyContact, vertex_areas_normals  # noqa: E402
from orrunfx.coupling.flesh import FAT_MODULUS  # noqa: E402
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


def arm_scene(package, mode="lagged", keys=None, density=None, z=1.48, backend="unified"):
    s = Scene()
    s.settings.device = "cpu"
    s.settings.cloth_backend = backend
    s.characters.append(Character("arm", package, keys=keys or [PoseKey(0.0, LEVEL)]))
    s.straps.append(Strap("towel", (0.35, -0.12, z), (0.35, 0.12, z), width=0.1, material="cotton",
                          across=(1, 0, 0), resolution=0.02, **({} if density is None else {"density": density})))
    s.coupling.append({"source": "character", "target": "cloth", "mode": mode})
    return s


def flesh_of(package):
    s = Scene()
    s.settings.device = "cpu"
    s.characters.append(Character("arm", package, keys=[PoseKey(0.0, LEVEL)]))
    ch = Simulation(s).solvers["character"]
    return ch, ch.press_skins()[0]


@pytest.mark.parametrize("sheet", [False, True])
def test_flesh_run_by_substeps_is_the_flesh_run_by_frames(package, sheet, monkeypatch):
    from orrunfx.solvers import character as C

    if sheet:  # a meshless skin: its particles carry the body mesh the cloth meets
        load = C.load_character

        def with_sheet(c):
            from splatchar.muscles import triangles
            from splatchar.sheet import seed_sheet

            ch = copy.copy(load(c))  # the loader keeps its own for later scenes
            ch.sheet = seed_sheet(ch.body.points, triangles(ch.body), 0.01, ch.body.joint_indices, ch.body.joint_weights)
            return ch

        monkeypatch.setattr(C, "load_character", with_sheet)
    keys = [PoseKey(0.0, LEVEL), PoseKey(0.2, RAISED)]
    out, step = [], 0.0
    for live in (False, True):
        s = Scene()
        s.settings.device = "cpu"
        s.characters.append(Character("arm", package, keys=keys))
        ch = Simulation(s).solvers["character"]
        if live:
            fl = ch.press_skins()[0]
        for f in range(1, 7):
            for k in range(1, fl.substeps + 1 if live else 2):
                before = fl.x if live else None
                ch.advance_to((f - 1 + (k / fl.substeps if live else 1)) / 24)
                step = max(step, float(np.abs(fl.x - before).max()) if live else 0.0)
        out.append(ch.skin_mesh("arm")[0])
    assert np.abs(out[0] - out[1]).max() < (1e-6 if sheet else 1e-12)
    assert 0 < step < 0.004  # the hand sweeps about 2 m/s: 5 mm a substep would be a jump at a frame's edge
    f = np.random.default_rng(0).normal(size=fl.x.shape)
    assert np.allclose(fl._to_particles(f).sum(0), f.sum(0))  # no force lost between the mesh and its particles


def test_a_steady_pressure_sinks_the_skin_by_its_fat(package):
    ch, fl = flesh_of(package)
    x0 = fl.x.copy()
    area, nrm = vertex_areas_normals(x0, fl.triangles)[0], fl.solver.normals()
    spot = (x0[:, 0] > 0.25) & (x0[:, 0] < 0.6) & fl.free
    p = 1000.0
    for _ in range(24 * fl.substeps):
        fl.apply_contact(BodyContact("arm", None, -nrm * (p * area * spot)[:, None], spot, fl.h))
        fl.step()
    inner = (x0[:, 0] > 0.35) & (x0[:, 0] < 0.5) & fl.free
    sunk = -((fl.x - x0) * nrm).sum(1)[inner]
    assert np.median(sunk / fl.fat[inner]) == pytest.approx(p / FAT_MODULUS, rel=0.1)


def test_pressure_is_capped_and_counted(package):
    ch, fl = flesh_of(package)
    area, nrm = vertex_areas_normals(fl.x, fl.triangles)
    f = np.zeros_like(nrm)
    i = int(np.argmax(area))
    f[i] = -nrm[i] * 3 * PRESSURE_CAP * area[i]
    fl.apply_contact(BodyContact("arm", None, f, None, fl.h))
    fl.step()
    assert fl.capped == 1
    assert np.linalg.norm(fl.force) == pytest.approx(PRESSURE_CAP * area[i], rel=1e-6)
    assert fl.lost == pytest.approx(2 * PRESSURE_CAP * area[i], rel=1e-6)


def test_f1_the_flesh_gets_what_the_cloth_gives(package):
    sim = Simulation(arm_scene(package))
    try:
        cloth, fl = sim.solvers["cloth"], sim.solvers["character"].pressed["arm"]
        cloth.core.set_drag(0.0)  # only gravity and the arm act on the towel
        m = cloth.core.m.mass.astype(float)
        p0 = (m[:, None] * cloth.core.velocities()).sum(0)
        frames = 12
        sim.step(frames)
        given = (m[:, None] * cloth.core.velocities()).sum(0) - p0 - m.sum() * np.array([0, 0, -9.81]) * frames / 24
        got = fl.impulse + fl.pending.sum(0)  # what is still on its way to the skin counts too
        assert np.linalg.norm(given) > 0.2 * m.sum() * 9.81 * frames / 24  # it did land
        assert np.abs(got + given).max() < 0.01 * np.linalg.norm(given)
        assert fl.capped == 0 and np.isfinite(fl.x).all()
    finally:
        sim.close()


def test_a_towel_rides_a_moving_arm(package):
    """A moving character needed ZOZO before; and one way, the skin feels nothing."""
    keys = [PoseKey(0.0, LEVEL), PoseKey(0.4, RAISED)]
    skins = {}
    for mode in ("one_way", "lagged"):
        sim = Simulation(arm_scene(package, mode, keys))
        try:
            sim.step(12)
            fl = sim.solvers["character"].pressed["arm"]
            p = sim.solvers["cloth"].positions("towel")
            skin = sim.solvers["character"].skin_mesh("arm")[0]
            skins[mode] = skin
            near = np.abs(skin[:, 0] - np.median(p[:, 0])) < 0.05
            assert p[:, 2].max() > skin[near, 2].max() - 0.003  # on top of the lifted arm, not left inside it
            assert (np.linalg.norm(fl.impulse) > 0) == (mode == "lagged")
        finally:
            sim.close()
    assert np.abs(skins["one_way"] - skins["lagged"]).max() > 1e-6


def test_pressing_needs_the_unified_cloth(package):
    with pytest.raises(ValueError, match="unified"):
        Simulation(arm_scene(package, backend="vbd"))
    e = Engine()
    assert {"source": "character", "target": "cloth", "mode": "lagged"} in e.set_coupling("character", "cloth", "lagged")
    with pytest.raises(CommandError, match="one_way"):
        e.set_coupling("character", "liquid", "lagged")
