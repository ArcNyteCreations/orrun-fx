# SPDX-License-Identifier: GPL-3.0-or-later
"""Force objects on every simulation (docs/plans/force-objects.md, gates 1 to 11 and 13 to 18)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.coupling import forces as F
from orrunfx.scene.scene import (
    Attachment,
    ForceObject,
    Garment,
    GasDomain,
    GasSource,
    LiquidBody,
    MpmBody,
    Panel,
    RigidBox,
    Scene,
    Tank,
)

G = 9.81
RNG = np.random.default_rng(3)


def scene(*forces, gravity=True, **lists) -> Scene:
    s = Scene()
    s.forces = list(forces)
    if not gravity:
        s.settings.gravity = (0.0, 0.0, 0.0)
    for k, v in lists.items():
        setattr(s, k, v)
    return s


def wind(speed=6.0, along="x", **kw) -> ForceObject:
    turn = {"x": (0.0, 90.0, 0.0), "z": (0.0, 0.0, 0.0)}[along]  # a force points along its own z
    return ForceObject(kw.pop("name", "wind"), type="wind", rotation=turn, speed=speed, **{"shape": "everywhere", "gusts": 0.0, **kw})


def run(s: Scene, frames: int, **kw) -> Simulation:
    sim = Simulation(s, **kw)
    for _ in range(frames):
        sim.step()
    return sim


def force_mix() -> list[ForceObject]:
    return [wind(5.0, gusts=0.4), wind(8.0, name="fan", shape="beam", radius=0.3, reach=2.0, spread=9.0, gusts=0.2, position=(-0.5, 0.1, 0.2)),
            ForceObject("twister", type="vortex", speed=4.0, radius=0.3, reach=1.5, height=1.2, inflow=1.0, lift=2.0, gusts=0.3, stir=3.0),
            ForceObject("mag", type="magnet", position=(0.2, 0.2, 0.1), rotation=(30.0, 10.0, 0.0), strength=1.2, radius=0.06, height=0.1, reach=1.0),
            wind(3.0, name="ball", shape="ball", radius=0.6, weights="heap -0.5"),
            ForceObject("swirls", type="turbulence", speed=2.0, gust_size=0.4, churn=1.0, world_gusts=True, far=0.9, position=(0.3, 0, 0)),
            ForceObject("out", type="push", push=20.0, radius=0.1, falloff=2.0, near=0.2, far=1.5, gusts=0.3, gust_size=0.5, damping=1.0),
            ForceObject("cone", type="push", push=-9.0, acts_from="direction", zone="cone", side="front", across_near=10.0, across_far=60.0,
                        across_falloff=0.5, falloff=1.0, rotation=(20.0, 40.0, 0.0)),
            ForceObject("tube", type="drag", damping=3.0, drag=2.0, zone="tube", side="back", across_near=0.2, across_far=0.8, across_falloff=1.0, far=0.7),
            ForceObject("shell", type="spring", stiffness=30.0, rest=0.3, damping=0.5, acts_from="line", weights="heap 2, * 0.7"),
            ForceObject("sheet", type="spring", stiffness=12.0, acts_from="plane"),
            ForceObject("round", type="bend", bend=4.0, rotation=(50.0, 0.0, 0.0), far=2.0)]


# -- 1, 3, 5: the formulas ---------------------------------------------------------------------------------------------
def test_the_gpu_and_numpy_agree(vulkan):
    from orrunfx.coupling.forces_gpu import PointForces
    from orrunfx.simkit.device import sim_device
    from orrunfx.simkit.prims import buffer
    from orrunfx.simkit.readback import fetch

    heap = MpmBody("heap")
    field = F.ForceField(force_mix(), things=[heap])
    field.advance(0.37)
    dev = sim_device()
    x = RNG.uniform(-1.0, 1.0, (4000, 3)).astype(np.float32)
    x[0] = 0.0  # on the axes
    pts = PointForces(dev, field, F.FEELS["sand"])
    for row in (F.PLAIN, field.row(heap)):
        for got, want in zip(pts.air(x, row), field.air(x, F.FEELS["sand"], row), strict=True):
            assert np.abs(got - want).max() < 1e-4 * np.abs(want).max()
    v = RNG.uniform(-3.0, 3.0, x.shape).astype(np.float32)
    for row in (F.PLAIN, F.IRON_ROW, field.row(heap)):
        moving = buffer(dev, 0, v)
        pts.run("fp_kick", len(x), x=buffer(dev, 0, x), v=moving, dt=0.02, row=row)
        got = fetch(dev, moving).view(np.float32).reshape(-1, 3)
        want = F.kick(v, field.act(x, v, F.FEELS["sand"], row), 0.02)
        assert np.abs(got - want).max() < 1e-4 * np.abs(want).max()


def test_the_vortex_peaks_at_its_radius():
    field = F.ForceField([ForceObject("v", type="vortex", speed=7.0, radius=0.4, reach=0.0, height=0.0, inflow=0.0, lift=0.0, gusts=0.0)])
    s = np.linspace(0.01, 2.0, 4000)
    u = field.air(np.stack([s, 0 * s, 0 * s], 1), 1)[0]
    assert abs(u[:, 1].max() / 7.0 - 1.0) < 0.01 and abs(s[u[:, 1].argmax()] / 0.4 - 1.0) < 0.01
    assert u[:, 1].min() > 0.0  # counter-clockwise seen from above


def test_gusts_have_no_sources():
    x, h = RNG.uniform(-3, 3, (500, 3)), 1e-4
    grad = np.stack([(F.gusts(x + h * e) - F.gusts(x - h * e)) / (2 * h) for e in np.eye(3)], 1)
    assert np.abs(np.trace(grad, axis1=1, axis2=2)).max() < 1e-3 * np.abs(grad).max()
    far = F.gusts(RNG.uniform(-300, 300, (40000, 3)))
    assert abs(np.sqrt((far**2).mean()) - 1.0) < 0.05


def test_a_magnet_pulls_as_its_poles_say():
    """Far off, a bar magnet is two point poles: a = (M / rho) d|B|/dx on its axis, with M = 3 B / mu0 (unsaturated)."""
    Br, r, L = 1.2, 0.02, 0.05
    field = F.ForceField([ForceObject("m", type="magnet", strength=Br, radius=r, height=L, reach=0.0, boost=1.0)])
    q = 0.25 * Br * r**2
    B = lambda z: q / (z - L / 2) ** 2 - q / (z + L / 2) ** 2  # noqa: E731
    for z in (0.25, 0.4, 0.8):  # five of its lengths and more
        want = 3.0 * B(z) / F.MU0 / F.IRON * (B(z + 1e-5) - B(z - 1e-5)) / 2e-5
        got = field.pull(np.array([[0.0, 0.0, z]]), 1)[0]
        assert abs(got[2] / want - 1.0) < 0.02 and abs(got[0]) < 1e-9


def test_keyframes_and_what_it_rides_on():
    f = wind(2.0, attach_to="car", position=(1.0, 0, 0), anim={"speed": [[0, 0.0], [24, 10.0]]})
    field = F.ForceField([f], fps=24.0)
    half = math.sqrt(0.5)
    field.advance(0.5, {"car": (np.array([0, 5.0, 0]), (0, 0, half, half))})  # turned a quarter round z
    u = field.air(np.zeros((1, 3)), 1)[0][0]
    assert np.allclose(field.recs[0, 4:7], (0, 6.0, 0), atol=1e-9)
    assert abs(u[1] - field.recs[0, 12]) < 1e-6 and 3.0 < u[1] < 7.0


# -- 2: forces that do nothing change nothing --------------------------------------------------------------------------
def test_forces_that_are_off_change_nothing(vulkan):
    def boxes():
        return [RigidBox("b", (0, 0, 0.4), (0.1, 0.1, 0.1))]

    a = run(scene(rigid_boxes=boxes()), 6)
    b = run(scene(wind(on=False), rigid_boxes=boxes()), 6)
    assert "force" not in b.solvers
    assert np.array_equal(a.solvers["rigid"].body_transforms(), b.solvers["rigid"].body_transforms())


# -- 4, 5: rigid bodies --------------------------------------------------------------------------------------------------
def test_a_box_in_the_wind_speeds_up_by_its_drag(vulkan):
    """dv/dt = k (U - v)^2 has v = U - U / (1 + k U t)."""
    half, rho, U, t = 0.1, 20.0, 15.0, 1.0
    s = scene(wind(U), gravity=False, rigid_boxes=[RigidBox("b", (0, 0, 1.0), (half,) * 3, density=rho)])
    sim = Simulation(s)
    x = []
    for _ in range(25):
        sim.step()
        x.append(sim.solvers["rigid"].body_transforms()[0, 0])
    k = 0.5 * F.AIR_DENSITY * F.BOX_DRAG / (rho * 2 * half)
    want = U - U / (1.0 + k * U * t)
    assert abs((x[24] - x[22]) * 12.0 / want - 1.0) < 0.03


def test_a_magnet_lifts_iron_and_leaves_wood(vulkan):
    mag = ForceObject("m", type="magnet", position=(0.0, 0.0, 0.5), strength=1.3, radius=0.15, height=0.2, reach=2.0)
    two = [RigidBox("iron", (0.0, 0, 0.2), (0.04,) * 3, density=7870.0), RigidBox("wood", (0.12, 0, 0.2), (0.04,) * 3, density=600.0)]
    pull = F.ForceField([mag]).pull(np.array([[0, 0, 0.2]]), 1)[0, 2]
    assert pull > 1.5 * G
    q = run(scene(mag, rigid_boxes=two), 4).solvers["rigid"].body_transforms()
    assert q[0, 2] > 0.21 and q[1, 2] < 0.17


def test_steel_pulled_together_by_a_strong_magnet_stays_there(vulkan):
    """Close to a pole the pull turns round within millimetres: held still for a handover it threw pieces out at 10 m/s."""
    mag = ForceObject("m", type="magnet", position=(0.0, 0.0, 0.35), strength=1.3, radius=0.12, height=0.12, reach=2.0, boost=10.0)
    steel = [RigidBox(f"s{i}", (0.16 * x, 0.16 * y, 0.045), (0.04,) * 3, density=7850.0)
             for i, (x, y) in enumerate([(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)])]
    sim = run(scene(mag, rigid_boxes=steel), 16)
    for _ in range(3):
        far = np.linalg.norm(sim.solvers["rigid"].body_transforms()[:, :3] - [0.0, 0.0, 0.35], axis=1)
        assert far.max() < 0.12
        sim.step()


# -- 6: cloth ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("backend", ["unified", "vbd"])
def test_hanging_cloth_leans_as_drag_against_weight_says(backend, vulkan):
    """A strip held along its top hangs at the angle where the wind square to it balances its weight:
    c U cos(a) = m g sin(a), c the solver's drag and m the cloth's mass, each per area."""
    U, w, h = 1.0, 0.12, 0.4
    p = Panel("p", [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)], rotation=(90.0, 0.0, 90.0), position=(0.0, 0.0, 1.0))
    s = scene(wind(U), garments=[Garment("strip", [p], resolution=0.04)], attachments=[Attachment("strip", "p:2")])
    s.settings.cloth_backend = backend
    sim = Simulation(s)
    c, xs = sim.solvers["cloth"], []
    for i in range(96):
        sim.step()
        if i >= 48:
            xs.append(np.asarray(c.positions("strip"), float))
    x = np.mean(xs, 0)
    top, low = x[x[:, 2] > x[:, 2].max() - 1e-3].mean(0), x[np.argsort(x[:, 2])[:4]].mean(0)
    area_mass = float(c.model.particle_mass.numpy().sum()) / (w * h)
    want = c.air_drag * U / (area_mass * G)
    got = (low - top)[0] / (top - low)[2]
    assert abs(math.degrees(math.atan(got) - math.atan(want))) < 0.1 * math.degrees(math.atan(want)), (got, want)


# -- hair ----------------------------------------------------------------------------------------------------------------
def test_hair_feels_a_force_as_it_feels_its_own_wind(vulkan):
    from orrunfx.hair import sim_gate
    from orrunfx.hair.solver import FibreParams, FibreSolver

    st = sim_gate.straight_fibre(25, 0.06)

    def tips(own, force):
        s = FibreSolver(st, FibreParams(wind=(own, 0.0, 0.0), hold=0.0, drag=0.0, air=1.0))
        if force:
            s.set_air_forces(F.ForceField([wind(force)]))
        for _ in range(12):
            s.step(1 / 24)
        return s.points()[0, -1]

    still, own, blown = tips(0.0, 0.0), tips(4.0, 0.0), tips(0.0, 4.0)
    assert np.linalg.norm(own - still) > 1e-3
    assert np.linalg.norm(blown - own) < 0.02 * np.linalg.norm(own - still)


# -- 7: sand -------------------------------------------------------------------------------------------------------------
def test_loose_grains_reach_the_wind_less_their_terminal_speed(vulkan):
    from types import SimpleNamespace

    from orrunfx.gas.mixture import grain_record
    from orrunfx.mpm import materials as M
    from orrunfx.mpm.core import MpmCore
    from orrunfx.solvers.mpm import MpmSolver

    m, dx, U = M.resolve("sand"), 0.02, 12.0
    x = np.stack(np.meshgrid(*[np.arange(3) * 0.2 + 0.31] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    c = MpmCore((0, 0, 0), dx, np.stack([M.record(m, (dx / 2) ** 3)]), x, np.zeros_like(x), np.zeros(len(x), np.uint32),
                np.zeros((len(x), 2), np.float32), [M.wave_speed(m)], [False], gravity=(0, 0, -G))
    s = MpmSolver()
    s.core, s.bodies, s.materials, s._t = c, [SimpleNamespace(name="s")], [m], SimpleNamespace(gas=None)
    s.set_forces(F.ForceField([wind(U, along="z")]))
    for _ in range(480):
        s._ready_forces(1 / 240)
        c.run(1 / 240)
    rho, invd = grain_record(m, dx / 2)[:2]
    lag = 0.0
    for _ in range(4000):  # drag = weight
        re = max(1.2 * lag / (1.81e-5 * invd), 1e-9)
        k = 18 * 1.81e-5 * invd**2 / rho * (1 + 0.15 * re**0.687 if re < 1000 else 0.44 / 24 * re)
        lag += 1e-3 * (G - k * lag)
    v = c.read("v")
    assert 0.2 < lag < 0.8 * U
    assert np.abs(v[:, 2] / (U - lag) - 1.0).max() < 0.10 and np.abs(v[:, :2]).max() < 0.1


def test_the_wind_leaves_the_inside_of_a_heap_alone(vulkan):
    def heap(*forces):
        s = scene(*forces, mpm_bodies=[MpmBody("heap", lo=(0, 0, 0), hi=(0.24, 0.24, 0.12))])
        c = run(s, 8).solvers["mpm"].c
        return c.read("x")

    a, b = heap(), heap(wind(3.0))
    inside = (np.abs(a[:, :2] - 0.12) < 0.05).all(1) & (a[:, 2] < 0.06)
    moved = np.linalg.norm(a - b, axis=1)
    assert inside.sum() > 50 and moved[inside].max() < 1e-3 and moved.max() > 3e-3


# -- 8: water ------------------------------------------------------------------------------------------------------------
def test_a_whirlpool_turns_the_water(vulkan):
    f = ForceObject("pool", type="vortex", position=(0.25, 0.25, 0.0), speed=1.0, radius=0.1, reach=0.4, height=0.0, inflow=0.0, lift=0.0, stir=8.0)

    def pool(*forces):
        s = scene(*forces, liquid_bodies=[LiquidBody("w", lo=(0, 0, 0), hi=(0.5, 0.5, 0.2), cell=0.025)])
        s.tank = Tank((0, 0, 0), (0.5, 0.5, 0.6))
        return run(s, 12).solvers["liquid"].c

    c = pool(f)
    x, v = c.read("x") - (0.25, 0.25, 0.0), c.read("v")
    r = np.hypot(x[:, 0], x[:, 1])
    turn = (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]) / np.maximum(r, 1e-6)
    ring = (r > 0.07) & (r < 0.14)
    assert 0.4 < turn[ring].mean() < 1.0
    # the water stands as deep as it does without the force: its volume is kept
    assert abs(x[:, 2].mean() / pool().read("x")[:, 2].mean() - 1.0) < 0.02


def test_a_magnet_pulls_the_water_body_it_names(vulkan):
    f = ForceObject("m", type="magnet", position=(0.0, 0.0, 0.6), strength=1.3, radius=0.2, height=0.2, reach=2.0, pulls="ferro")
    s = scene(f, gravity=False, liquid_bodies=[LiquidBody(n, lo=(x, -0.05, 0.2), hi=(x + 0.1, 0.05, 0.3), cell=0.025, ground=False)
                                               for n, x in (("ferro", -0.15), ("plain", 0.05))])
    s.tank = None
    liquid = run(s, 2).solvers["liquid"]
    v = {n: liquid.c.read("v")[a:b, 2].mean() for n, (a, b) in liquid.ranges.items()}
    assert v["ferro"] > 0.1 and abs(v["plain"]) < 0.02 * v["ferro"]


# -- 9: smoke ------------------------------------------------------------------------------------------------------------
def fan_and_puff(*more, **lists) -> Scene:
    fan = wind(3.0, name="fan", shape="beam", radius=0.35, reach=0.0, spread=0.0, position=(-1.0, 0.0, 0.5))
    return scene(fan, *more, gas_domains=[GasDomain("air", lo=(-1, -1, 0), hi=(1, 1, 1), voxel_size=0.05, buoyancy=0.0)],
                 gas_sources=[GasSource("puff", center=(-0.5, 0, 0.5), size=(0.12,) * 3, temperature=0.0)], **lists)


def test_smoke_follows_a_fan(vulkan):
    g = run(fan_and_puff(), 12).solvers["gas"].gas.grid
    d, u = g.values("density"), g.values("u")
    assert abs((d * u).sum() / d.sum() / 3.0 - 1.0) < 0.15


def test_a_wind_leans_a_fire_that_burns_with_oxygen(vulkan):
    """Its flames are on voxels half the size of the air's: the wind acts on the air, and they follow."""
    def lean(*forces):
        s = scene(*forces, gas_domains=[GasDomain("air", lo=(-0.5, -0.5, 0), hi=(0.5, 0.5, 1), voxel_size=0.025, air="fast",
                                                  subgrid="deardorff", combustion="oxygen")],
                  gas_sources=[GasSource("bed", center=(0, 0, 0.05), size=(0.1, 0.1, 0.025), shape="box", temperature=900.0,
                                         fire_power=20.0)])
        g = run(s, 8).solvers["gas"].gas.cg
        t = g.values("temperature")
        return float((t * (g.origin[0] + (g.voxel_coords()[:, 0] + 0.5) * g.dx)).sum() / t.sum())

    assert abs(lean()) < 0.03 < 0.1 < lean(wind(2.0))


def test_what_flies_in_smoke_feels_the_wind_once(vulkan):
    """A light box in the fan's smoke and one with no smoke: the gas carries the fan's air to the first, the force to the second."""
    box = [RigidBox("b", (-0.3, 0.0, 0.5), (0.08,) * 3, density=20.0)]
    s = fan_and_puff(gravity=False, rigid_boxes=box)
    dry = scene(s.forces[0], gravity=False, rigid_boxes=list(box))
    a, b = (run(q, 10).solvers["rigid"].body_transforms()[0, 0] + 0.3 for q in (s, dry))
    assert b > 0.02 and 0.5 < a / b < 1.3, (a, b)


def test_grains_in_a_mixed_gas_feel_the_wind_once(vulkan):
    """Loose grains that share the cells of a gas: its air or the force itself carries them, never both."""
    def speed(gas):
        s = fan_and_puff(gravity=False, mpm_bodies=[MpmBody("grit", lo=(0.3, -0.05, 0.45), hi=(0.4, 0.05, 0.55))])
        if not gas:
            s.gas_domains, s.gas_sources = [], []
        sim = Simulation(s)
        c = sim.solvers["mpm"].c
        c.write("x", (c.read("x") - (0.35, 0.0, 0.5)) * 4.0 + (0.35, 0.0, 0.5))  # strewn: no two of them touch
        for _ in range(3):
            sim.step()
        if gas:
            assert sim.solvers["force"].field.in_mixture("mpm")
        return sim.solvers["mpm"].c.read("v")[:, 0].mean()

    mixed, alone = speed(True), speed(False)
    # the grains weigh about 20 times the air they fill, which slows down as it speeds them up; the force alone never does
    assert alone > 0.1 and 0.05 < mixed / alone < 0.6, (mixed, alone)


def test_a_force_smoke_does_not_feel_still_blows_things_in_it(vulkan):
    box = [RigidBox("b", (-0.4, 0.0, 0.5), (0.05,) * 3, density=20.0)]
    s = fan_and_puff(gravity=False, rigid_boxes=box)
    s.forces[0].smoke = False
    dry = scene(s.forces[0], gravity=False, rigid_boxes=list(box))
    a, b = (run(q, 6).solvers["rigid"].body_transforms()[0, 0] + 0.4 for q in (s, dry))
    assert b > 0.005 and 0.5 < a / b < 1.3, (a, b)


def test_a_one_way_gas_leaves_the_wind_to_the_force(vulkan):
    box = [RigidBox("b", (-0.4, 0.0, 0.5), (0.05,) * 3, density=20.0)]
    s = fan_and_puff(gravity=False, rigid_boxes=box)
    s.coupling = [{"source": "rigid", "target": "gas", "mode": "one_way"}]
    dry = scene(s.forces[0], gravity=False, rigid_boxes=list(box))
    a, b = (run(q, 6).solvers["rigid"].body_transforms()[0, 0] + 0.4 for q in (s, dry))
    assert 0.8 < a / b < 1.2, (a, b)


def test_no_wind_blows_under_water(vulkan):
    """A heavy crate on the bottom of a tank stays put in a storm that pushes the same crate about on dry land."""
    def crate(depth):
        s = scene(wind(30.0), rigid_boxes=[RigidBox("c", (0.4, 0.4, 0.061), (0.06,) * 3, density=1100.0)])
        s.tank = Tank((0, 0, 0), (0.8, 0.8, 0.8))
        if depth:
            s.liquid_bodies = [LiquidBody("w", lo=(0, 0, 0), hi=(0.8, 0.8, depth), cell=0.04)]
        sim = Simulation(s)
        sim.step()
        f = sim.solvers["force"]
        c = f._t.cols
        F_, _ = f.on_bodies(c.transform.numpy(), c.half_extents.numpy(), np.zeros((1, 6)), c.mass.numpy())
        return F_[0, 0]

    dry, wet = crate(0.0), crate(0.32)
    assert dry > 5.0 and wet < 0.05 * dry, (dry, wet)


def test_a_breakable_in_one_piece_is_blown_as_one_box(vulkan):
    from orrunfx.scene.scene import Breakable

    def push(**kw):
        s = scene(wind(20.0), gravity=False, **kw)
        sim = Simulation(s)
        sim.step()
        f = sim.solvers["force"]
        c = f._t.cols
        q, half, m = c.transform.numpy(), c.half_extents.numpy(), c.mass.numpy()
        return f.on_bodies(q, half, np.zeros((len(q), 6)), m)[0][:, 0].sum(), len(q)

    whole, _ = push(rigid_boxes=[RigidBox("b", (0, 0, 1.0), (0.25,) * 3, density=600.0)])
    cut, n = push(breakables=[Breakable("b", (0, 0, 1.0), (0.25,) * 3, material="oak", pieces=60, strength=1000.0, anchored=False)])
    assert n > 30 and 0.8 < cut / whole < 1.25, (cut, whole)


def test_pieces_of_pieces_feel_what_their_breakable_feels(vulkan):
    """A breakable that breaks again keeps room for more bodies than it starts with. The wind stopped such a scene with an
    internal error; now every later piece has the weights of what it came off. (ui-stress seed 47602.)"""
    from orrunfx.scene.scene import Breakable

    def drop(name, x):
        return Breakable(name, (x, 0, 1.2), (0.2,) * 3, material="concrete", pieces=12, strength=0.2, breaks=2, anchored=False, velocity=(0, 0, -12.0))

    gale = wind(20.0)
    gale.weights = "calm 0"
    sim = Simulation(scene(gale, breakables=[drop("calm", -2.0), drop("blown", 2.0)]))
    for _ in range(8):
        sim.step()
    f, r = sim.solvers["force"], sim.solvers["rigid"]
    n, began = r.core.nb, len(f._rows)
    assert n > began and r.breaker.cuts, "nothing broke twice"
    rows, own = f._rows_now(n), r.breaker.owner
    late = [b for b in own if b >= began]
    assert {r.breakables[own[b]].name for b in late} == {"calm", "blown"}
    for b in late:
        assert rows[b] == f.field.row(r.breakables[own[b]].name)
    c = f._t.cols
    q, half, m = c.transform.numpy(), c.half_extents.numpy(), c.mass.numpy()
    F_, _ = f.on_bodies(q, half, np.zeros((len(q), 6)), m)
    calm = [b for b in late if r.breakables[own[b]].name == "calm" and m[b] > 0]
    blown = [b for b in late if r.breakables[own[b]].name == "blown" and m[b] > 0]
    assert calm and blown and np.abs(F_[calm]).max() == 0.0 and F_[blown, 0].max() > 0.0


def test_a_magnet_pulls_only_what_it_names():
    a, b = (ForceObject(n, type="magnet", strength=1.3, radius=0.1, reach=2.0, pulls=p) for n, p in (("a", "sand"), ("b", "")))
    sand, iron, mud = MpmBody("sand"), RigidBox("i", (0, 0, 0), (0.1,) * 3, density=7870.0), MpmBody("mud")
    field, x = F.ForceField([a, b], things=[sand, iron, mud]), np.array([[0.0, 0.0, 0.3]])
    one, both, none = (field.pull(x, F.FEELS["sand"], field.row(o)) for o in (sand, iron, mud))
    assert np.allclose(2.0 * one, both) and np.abs(one).max() > 0 and not none.any()
    assert not field.has_pull(F.FEELS["sand"], field.row(mud))


# -- 13 to 18: what Blender's force fields have (docs/FORCES.md) -----------------------------------------------------------
def acting(x, v=(0, 0, 0), who="solids", **kw):
    field = F.ForceField([ForceObject("f", gusts=0.0, **kw)])
    x = np.atleast_2d(np.asarray(x, float))
    return field.act(x, np.broadcast_to(np.asarray(v, float), x.shape), F.FEELS[who])


def test_a_push_goes_away_from_a_point_a_line_a_plane_or_one_way():
    x = (0.6, 0.0, 0.8)
    for acts_from, want in (("point", (0.6, 0, 0.8)), ("line", (1, 0, 0)), ("plane", (0, 0, 1)), ("direction", (0, 0, 1))):
        a = acting(x, type="push", push=7.0, radius=0.01, acts_from=acts_from)[0][0]
        assert np.allclose(a, 7.0 * np.array(want), atol=1e-6), acts_from
    assert np.allclose(acting(x, type="push", push=-7.0, radius=0.01)[0][0], (-4.2, 0, -5.6))


def test_the_falloff_is_what_the_settings_say():
    """1 / (1 + distance past near) ^ power, as Blender's, and nothing past far, behind the front side, or off the tube or cone."""
    kw = dict(type="push", push=1.0, radius=0.001, falloff=2.0, near=1.0)
    size = lambda x, **more: float(np.linalg.norm(acting(x, **{**kw, **more})[0]))  # noqa: E731
    assert abs(size((0.5, 0, 0)) - 1.0) < 1e-6 and abs(size((3.0, 0, 0)) - 1.0 / 9.0) < 1e-6
    assert size((3.0, 0, 0), far=2.9) == 0.0 and size((0, 0, -0.5), side="front") == 0.0 and size((0, 0, -0.5), side="back") == 1.0
    tube = dict(zone="tube", across_near=0.5, across_falloff=1.0, across_far=4.0)
    assert abs(size((1.5, 0, 0.5), **tube) - 0.5) < 1e-6 and size((4.1, 0, 0.5), **tube) == 0.0
    cone = dict(zone="cone", across_far=30.0)
    assert abs(size((0.1, 0, 0.5), **cone) - 1.0) < 1e-6 and size((0.5, 0, 0.5), **cone) == 0.0


def test_a_spring_swings_and_damping_settles_it(vulkan):
    """x = cos(w t) without damping; with a rest length things settle that far away."""
    def path(frames, **kw):
        s = scene(ForceObject("s", type="spring", position=(0, 0, 2.0), **kw), gravity=False,
                  rigid_boxes=[RigidBox("b", (0.5, 0, 2.0), (0.05,) * 3)])
        sim = Simulation(s)
        out = []
        for _ in range(frames):
            sim.step()
            out.append(sim.solvers["rigid"].body_transforms()[0, 0])
        return np.array(out)

    w = 2.0 * math.pi  # a swing a second
    x = path(24, stiffness=w * w)
    assert np.abs(x - 0.5 * np.cos(w * np.arange(1, 25) / 24.0)).max() < 0.04, x
    assert abs(path(60, stiffness=60.0, damping=12.0, rest=0.3)[-1] - 0.3) < 0.01


def test_drag_slows_by_its_law(vulkan):
    """Linear: v = v0 e^(-c t); quadratic: v = v0 / (1 + k v0 t)."""
    for kw, want in ((dict(damping=2.0), 4.0 * math.exp(-2.0)), (dict(damping=0.0, drag=1.0), 4.0 / 5.0)):
        s = scene(ForceObject("d", type="drag", **kw), gravity=False, rigid_boxes=[RigidBox("b", (0, 0, 2.0), (0.05,) * 3, velocity=(4.0, 0, 0))])
        sim = run(s, 23)
        a = sim.solvers["rigid"].body_transforms()[0, 0]
        sim.step()
        sim.step()
        v = (sim.solvers["rigid"].body_transforms()[0, 0] - a) * 12.0
        assert abs(v / want - 1.0) < 0.05, (kw, v, want)


def test_a_bend_turns_the_path_into_a_circle(vulkan):
    """Speed v and rate w make a circle of radius v / w."""
    s = scene(ForceObject("m", type="bend", bend=2.0 * math.pi), gravity=False,
              rigid_boxes=[RigidBox("b", (0, 0, 2.0), (0.05,) * 3, velocity=(2.0 * math.pi * 0.5, 0, 0))])
    sim = Simulation(s)
    x = []
    for _ in range(24):
        sim.step()
        x.append(sim.solvers["rigid"].body_transforms()[0, :3])
    x = np.array(x)
    assert np.abs(np.linalg.norm(x[:, :2] - (0.0, 0.5), axis=1) - 0.5).max() < 0.03
    assert np.linalg.norm(x[-1] - (0, 0, 2.0)) < 0.05


def test_weights_say_who_feels_how_much(vulkan):
    box = lambda n, y: RigidBox(n, (0, y, 2.0), (0.05,) * 3)  # noqa: E731
    s = scene(ForceObject("p", type="push", push=5.0, acts_from="direction", rotation=(0, 90, 0), weights="half 0.5, not 0, back -1, * 2"),
              gravity=False, rigid_boxes=[box("half", 0), box("not", 1), box("back", 2), box("other", 3)])
    x = run(s, 12).solvers["rigid"].body_transforms()[:, 0]
    full = 0.5 * 5.0 * 0.25
    assert np.allclose(x, full * np.array([0.5, 0.0, -1.0, 2.0]), atol=0.05 * full), x


def test_moves_and_turns_can_be_left_out(vulkan):
    def end(**kw):
        f = ForceObject("j", type="wind", shape="beam", speed=12.0, radius=0.15, spread=0.0, rotation=(0, 90, 0), position=(-1, 0.1, 2.0), **kw)
        q = run(scene(f, gravity=False, rigid_boxes=[RigidBox("b", (0, 0, 2.0), (0.1,) * 3, density=60.0)]), 6).solvers["rigid"].body_transforms()[0]
        return q[0], np.linalg.norm(q[3:6])

    both, slide, spin = end(), end(turns=False), end(moves=False)
    assert both[0] > 0.01 and both[1] > 0.01
    assert abs(slide[0] / both[0] - 1.0) < 0.2 and slide[1] < 1e-4  # turned, it shows the wind another side
    assert abs(spin[0]) < 1e-4 and spin[1] > 0.5 * both[1]


LIFT = dict(type="push", push=2.0 * G, acts_from="direction")  # up, twice as hard as gravity: things fall upwards


@pytest.mark.parametrize("what", ["unified", "vbd", "mpm", "liquid", "hair"])
def test_every_simulation_is_pushed_and_by_its_weight(what, vulkan):
    """The same push moves cloth, sand, water and hair alike, and one whose weight is a half just carries its weight."""
    from orrunfx.hair import sim_gate
    from orrunfx.hair.solver import FibreParams, FibreSolver

    def rise(weights):
        f = ForceObject("up", weights=weights, **LIFT)
        if what.startswith("hair"):
            s = FibreSolver(sim_gate.straight_fibre(25, 0.06), FibreParams(gravity=(0, 0, -G), hold=0.0, drag=0.0, air=0.0))
            if weights is not None:
                s.set_air_forces(F.ForceField([f]))
            for _ in range(4):
                s.step(1 / 48)
            return s.points()[0, -1, 2]
        s = scene(*([f] if weights is not None else []))
        if what in ("unified", "vbd"):
            s.garments = [Garment("a", [Panel("p", [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)], position=(0, 0, 1.0))], resolution=0.05)]
            s.settings.cloth_backend = what
            read = lambda k: k["cloth"].positions("a")[:, 2]  # noqa: E731
        elif what == "mpm":
            s.mpm_bodies = [MpmBody("a", lo=(0, 0, 0.5), hi=(0.1, 0.1, 0.6))]
            read = lambda k: k["mpm"].c.read("x")[:, 2]  # noqa: E731
        else:
            s.tank = None
            s.liquid_bodies = [LiquidBody("a", lo=(0, 0, 0.5), hi=(0.1, 0.1, 0.6), cell=0.025, ground=False)]
            read = lambda k: k["liquid"].c.read("x")[:, 2]  # noqa: E731
        sim = Simulation(s)
        before = np.mean(read(sim.solvers))
        for _ in range(3):
            sim.step()
        return np.mean(read(sim.solvers)) - before

    none, half, full = rise(None), rise("* 0.5"), rise("a 1")
    if what.startswith("hair"):
        base = 0.5 * (none + full)  # up as far as down
        assert abs(half - base) < 0.15 * abs(full - none) and full > none + 1e-3, (none, half, full)
        return
    # against the fall without it, which each simulation slows (cloth in air) or steps (water) its own way
    assert none < -0.04 and abs(half) < 0.2 * abs(none) and abs(full + none) < 0.35 * abs(none), (none, half, full)


def test_a_push_moves_smoke_and_leaves_clear_air(vulkan):
    s = fan_and_puff()
    s.forces = [ForceObject("p", type="push", push=20.0, acts_from="direction", rotation=(0, 90, 0))]
    still = fan_and_puff()
    still.forces = []
    a, b = (run(q, 10).solvers["gas"].gas.grid for q in (s, still))

    def middle(g):
        d = g.values("density")
        return float((d * g.values("u")).sum() / d.sum())

    assert middle(a) > 0.2 and abs(middle(b)) < 0.05


def test_slip_lets_wind_along_a_sheet_pass(vulkan):
    """A sheet lying in the wind is dragged along it; with slip 1 it is not."""
    ends = []
    for slip in (0.0, 1.0):
        s = scene(wind(5.0, slip=slip), gravity=False)
        s.garments = [Garment("a", [Panel("p", [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)], position=(0, 0, 1.0))], resolution=0.05)]
        s.settings.cloth_backend = "unified"
        sim = Simulation(s)
        x0 = np.mean(sim.solvers["cloth"].positions("a")[:, 0])
        for _ in range(4):
            sim.step()
        ends.append(np.mean(sim.solvers["cloth"].positions("a")[:, 0]) - x0)
    assert ends[0] > 1e-3 and abs(ends[1]) < 0.05 * ends[0], ends


def test_grip_says_how_hard_a_wind_holds(vulkan):
    """No grip, no push; more grip, more push."""
    from orrunfx.hair import sim_gate
    from orrunfx.hair.solver import FibreParams
    from orrunfx.hair.solver_slang import SlangFibreSolver

    tips = []
    for grip in (None, 0.0, 1.0, 3.0):
        s = SlangFibreSolver(sim_gate.straight_fibre(25, 0.06), FibreParams(hold=0.0, drag=0.0, air=1.0))
        if grip is not None:
            s.set_air_forces(F.ForceField([wind(0.7, along="z", grip=grip)]))
        for _ in range(6):
            s.step(1 / 24)
        tips.append(s.points()[0, -1])
    none, one, three = (np.linalg.norm(t - tips[0]) for t in tips[1:])
    assert one > 1e-4 and none < 0.05 * one and three > 1.3 * one, tips


def test_waking_water_is_pushed_once(vulkan):
    f = ForceObject("pool", type="vortex", speed=0.5, radius=0.1, reach=0.4, height=0.0, inflow=0.0, lift=0.0, stir=2.0, position=(0.25, 0.25, 0.0))
    s = scene(f, liquid_bodies=[LiquidBody("w", lo=(0, 0, 0), hi=(0.5, 0.5, 0.2), cell=0.05)])
    s.tank = Tank((0, 0, 0), (0.5, 0.5, 0.6))
    k = Simulation(s).solvers["liquid"]
    given = []
    push = k._blow.points.water
    k._blow.points.water = lambda core, dt, *a: (given.append(dt), push(core, dt, *a))[1]
    k.asleep = True
    for _ in range(40):
        k.step(1 / 240)
    assert abs(sum(given) - (40 / 240 - k._acc)) < 1e-9


# -- 10, 11: handovers, resuming -------------------------------------------------------------------------------------------
def test_twice_the_handovers_give_the_same_path(vulkan):
    f = ForceObject("twister", type="vortex", speed=12.0, radius=0.5, reach=0.0, height=0.0, inflow=3.0, lift=8.0, gusts=0.3)
    ends = []
    for sync in (12, 24):
        s = scene(f, rigid_boxes=[RigidBox("b", (0.5, 0, 1.0), (0.1,) * 3, density=15.0)])
        ends.append(run(s, 20, sync_steps=sync).solvers["rigid"].body_transforms()[0, :3])
    assert np.linalg.norm(ends[0] - ends[1]) < 0.05 * np.linalg.norm(ends[1] - (0.5, 0, 1.0)), ends


def test_a_resumed_run_equals_a_straight_one(vulkan):
    from orrunfx.core import checkpoint

    def shot():
        mag = ForceObject("m", type="magnet", attach_to="car", position=(0, 0, 0.3), strength=1.3, radius=0.1, height=0.2, pulls="heap",
                          anim={"boost": [[0, 0.5], [6, 2.0]]})
        blow = wind(4.0, gusts=0.5, anim={"speed": [[0, 1.0], [6, 6.0]]})
        s = fan_and_puff(mag, blow, rigid_boxes=[RigidBox("car", (0.3, 0.3, 0.5), (0.08,) * 3, velocity=(1.0, 0, 0))],
                         mpm_bodies=[MpmBody("heap", lo=(-0.1, -0.1, 0.4), hi=(0.0, 0.0, 0.5))],
                         liquid_bodies=[LiquidBody("w", lo=(-0.4, -0.4, 0.2), hi=(-0.3, -0.3, 0.3), cell=0.025)])
        return Simulation(s)

    def state(sim):
        k = sim.solvers
        return [k["rigid"].body_transforms(), k["mpm"].c.read("x"), k["mpm"].c.read("v"), k["liquid"].c.read("v"),
                k["gas"].gas.grid.values("u")]

    a = shot()
    for _ in range(3):
        a.step()
    saved = checkpoint.snapshot(a)
    b = shot()
    checkpoint.resume(b, *saved)
    for sim in (a, b):
        sim.step()
        sim.step()
    for p, q in zip(state(a), state(b), strict=True):
        assert np.array_equal(p, q)


def test_a_weight_on_wind_is_a_share_of_its_speed():
    flag, box = MpmBody("flag"), MpmBody("box")
    field = F.ForceField([wind(8.0, weights="flag 0.5, box 0")], things=[flag, box])
    x = np.zeros((1, 3))
    (u, w, _), (_, none, _) = (field.air(x, F.FEELS["cloth"], field.row(o)) for o in (flag, box))
    assert np.allclose(u, (4.0, 0, 0)) and w[0] == 1.0 and none[0] == 0.0


def test_keyframed_speed_does_not_race_through_the_gusts(monkeypatch):
    """The gusts' phase is the sum of the rate over time (here 8 to 16 a second in the 11th second), however the run got there."""
    def make():
        return F.ForceField([ForceObject("t", type="turbulence", speed=2.0, gust_size=0.5, anim={"speed": [[240, 2.0, "linear"], [264, 4.0, "linear"]]})])

    a, b = make(), make()
    phases = []
    for t in np.arange(0, 12.0, 0.11):
        a.advance(t)
        phases.append(a.recs[0, 19])
    b.advance(t)
    assert b.recs[0, 19] == a.recs[0, 19]
    steps = np.diff(phases) / 0.11
    assert steps.min() > 7.9 and steps.max() < 16.1
    b.advance(11.0)
    assert abs(b.recs[0, 19] - 92.0) < 0.1  # 80, then 12 on average


def test_only_forces_that_reach_the_cloth_choose_its_solver():
    s = scene()
    s.garments = [Garment("cape", [Panel("p", [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)])], resolution=0.1)]
    s.mpm_bodies = [MpmBody("sand")]
    magnet = lambda p: ForceObject("m", type="magnet", pulls=p)  # noqa: E731
    for f, want in ((magnet(""), False), (magnet("sand"), False), (magnet("sand, cape"), True), (wind(5.0), True),
                    (wind(5.0, weights="cape 0"), False), (wind(5.0, cloth=False), False)):
        assert (f.cloth and F.feels(f, s.garments)) is want, f


@pytest.mark.parametrize("weights,blown", [("pool 0", False), ("* 0, pool 1", True), ("pool 1", True)])
def test_spray_and_sand_in_a_gas_have_their_own_weights(weights, blown, vulkan):
    """From the first step on: the gas's own records of whose particles are whose."""
    from orrunfx.gas.mixture import Mixture

    f = F.ForceField([wind(5.0, weights=weights)], things=[MpmBody("other"), LiquidBody("pool")])
    water = SimpleNamespace(kind=1, rec=np.array([(1000.0, 10.0, 1.0, 0.0)], np.float32), buf="old",
                            solver=SimpleNamespace(ranges={"other": (0, 5), "pool": (5, 9)}))
    m = Mixture()
    m.wind = f
    m._weigh(water)
    first, end, row, _ = water.rec[2]
    assert (first, end) == (5, 9) and water.buf is None
    assert bool(f.weights(int(row))[0] > 0.0) is blown


def test_drag_on_smoke_is_the_same_in_every_direction(vulkan):
    from orrunfx.gas.blow import Blow
    from orrunfx.gas.settings import Channel, GasSettings
    from orrunfx.gas.vk import VkGasSolver

    field = F.ForceField([ForceObject("d", type="drag", damping=0.0, drag=1.0), ForceObject("p", type="push", push=3.0, acts_from="direction")])
    for v in ((4.0, 0.0, 0.0), (4.0 / math.sqrt(2), 4.0 / math.sqrt(2), 0.0)):
        g = VkGasSolver(GasSettings(lo=(0, 0, 0), hi=(1.6, 1.6, 1.6), dx=0.1), [Channel("density")])
        g.grid.set_tiles(np.argwhere(np.ones((2, 2, 2), bool)))
        for c, value in zip(("u", "v", "w", "density"), (*v, 1.0), strict=True):
            g.grid.set_dense(c, np.full((16, 16, 16), value, np.float32))
        pl = g.r.plan()
        Blow(field)(g, pl, 0.1)
        pl.run()
        got = [g.grid.dense(c)[8, 8, 8] for c in "uvw"]
        want = np.array([v[0], v[1], 0.3]) / 1.4  # the drag at the end of the step: 1 + 0.1 s * 1 / m * 4 m/s
        assert np.allclose(got, want, atol=1e-4), (v, got)
