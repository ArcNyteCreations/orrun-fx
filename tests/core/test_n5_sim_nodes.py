# SPDX-License-Identifier: GPL-3.0-or-later
"""Forces, gas microsolvers and particle operators (node networks N5: core/gas_nodes.py, core/particle_nodes.py).

Every node is checked against a second method: the gas nodes against the gas solver's own step, forces against
their closed forms, particle operators against counts and geometry worked out by hand."""

import math

import numpy as np
import pytest

from orrunfx.core import gas_nodes as GN
from orrunfx.core import nodegraph as G
from orrunfx.core import zones as Z
from orrunfx.core.geometry import Geometry


@pytest.fixture(autouse=True)
def _fresh_cache(tmp_path, monkeypatch):
    Z.CACHE.clear()
    monkeypatch.setenv("ORRUNFX_BAKE_DIR", str(tmp_path / "bakes"))
    yield
    Z.CACHE.clear()


def run(type_name, geo, ctx=None, **params):
    t = G.NODE_TYPES[type_name]
    p = {**t.defaults, **params}
    for k, v in p.items():
        t.params[k].check(k, v)
    ins = geo if isinstance(geo, dict) else {"geometry": geo}
    return t.cook(ctx or G.Ctx("n", frame=1.0, fps=24.0), ins, p)["geometry"]


def particles(P, v=None):
    g = Geometry.from_points(np.asarray(P, dtype=np.float64))
    if v is not None:
        g.set_attrib("point", "v", np.asarray(v, dtype=np.float64))
    return g


# -- gas -----------------------------------------------------------------------------------------------------
def smoke_solver(runner):
    """A gas solver with a few steps of a hot puff in it, its source then switched off."""
    from orrunfx.gas.settings import SPHERE, GasSettings, Source
    from orrunfx.gas.vk import VkGasSolver

    # wide enough that the awake tiles never reach its open sides: the solver has no box, the microsolver chain
    # (a dense volume) has, and they agree while the smoke stays inside it
    s = VkGasSolver(GasSettings(lo=(-0.96, -0.96, 0.0), hi=(0.96, 0.96, 1.6), dx=0.04, closed=16), runner=runner)
    s.sources.append(Source(shape=SPHERE, transform=(0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0), size=(0.12, 0.12, 0.12),
                            values={"density": 1.0, "temperature": 400.0}, velocity=(0.3, 0.0, 0.5)))
    for _ in range(3):
        s.step(1 / 24)
    s.sources.clear()
    return s


def as_geometry(s) -> Geometry:
    vol = GN.Volume(s.grid.origin, s.grid.dx, np.array(s.grid.shape), s.grid.closed, list(s.channels))
    return vol.replace(Geometry(), vol.points(s))


def dense(geo: Geometry, name: str, shape) -> np.ndarray:
    m = GN.gas_mask(geo)
    ijk = np.asarray(geo.read("point", "voxel"))[m]
    vals = np.asarray(geo.read("point", name))[m]
    out = np.zeros(tuple(shape) + vals.shape[1:])
    out[tuple(ijk.T)] = vals
    return out


def test_microsolver_chain_matches_the_gas_solver(gas_runner):
    s = smoke_solver(gas_runner)
    geo = as_geometry(s)
    shape = s.grid.shape
    ctx = G.Ctx("n", frame=4.0, fps=24.0)
    for _ in range(4):
        s.step(1 / 24)
        geo = run("gas_advect", geo, ctx, keep_mass=False)
        geo = run("gas_buoyancy", geo, ctx)
        geo = run("gas_vorticity", geo, ctx)
        geo = run("gas_project", geo, ctx)
    want = GN.Volume(s.grid.origin, s.grid.dx, np.array(shape), s.grid.closed, list(s.channels)).points(s)
    for name in ("density", "temperature", "vel"):
        a, b = dense(geo, name, shape), dense(want, name, shape)
        scale = max(np.abs(b).max(), 1e-6)
        assert np.abs(a - b).max() <= 1e-3 * scale, name
    assert GN.gas_mask(geo).sum() == GN.gas_mask(want).sum()


def test_emit_matches_the_solver_emitter(gas_runner):
    from orrunfx.gas.settings import SPHERE, GasSettings, Source
    from orrunfx.gas.vk import VkGasSolver

    g = run("gas_volume", Geometry(), center=(0.0, 0.0, 0.5), size=(1.0, 1.0, 1.0), voxel=0.05, walls="open")
    g = run("gas_emit", g, center=(0.1, 0.0, 0.4), size=(0.3, 0.3, 0.3), density=2.0, temperature=0.0)
    vol = GN.Volume.of(g, "t")
    s = VkGasSolver(GasSettings(lo=tuple(vol.origin), hi=tuple(vol.origin + vol.size * vol.dx), dx=0.05, closed=0),
                    runner=gas_runner)
    s.sources.append(Source(shape=SPHERE, transform=(0.1, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0), size=(0.15,) * 3,
                            values={"density": 2.0}))
    s.update_tiles()
    pl = s.r.plan()
    s._emit(pl, 1 / 24)
    pl.run()
    want = GN.Volume.of(g, "t").points(s)
    assert np.allclose(dense(g, "density", vol.size), dense(want, "density", vol.size), atol=1e-6)
    total = float(np.asarray(g.read("point", "density")).sum()) * 0.05**3
    assert total == pytest.approx(2.0 * 4 / 3 * math.pi * 0.15**3, rel=0.08)


def test_gas_rides_through_a_simulation_zone_and_rises(vulkan):
    g = G.Graph()
    vol = g.add_node("gas_volume", "vol", {"size": (1.0, 1.0, 2.0), "voxel": 0.05})
    b, e = g.add_node("sim_begin", "sb"), g.add_node("sim_end", "se")
    g.connect(b, "zone", e, "zone")
    g.connect(vol, "geometry", b, "geometry")
    prev = b
    for t in ("gas_emit", "gas_advect", "gas_buoyancy", "gas_project"):
        k = g.add_node(t, t)
        g.connect(prev, "geometry", k, "geometry")
        prev = k
    g.connect(prev, "geometry", e, "geometry")
    heights = []
    for f in (4, 12):
        geo = g.evaluate(e, {}, frame=float(f))["geometry"]
        m = GN.gas_mask(geo)
        d = np.asarray(geo.read("point", "density"))[m]
        z = np.asarray(geo.P)[m, 2]
        heights.append(float((d * z).sum() / d.sum()))
    assert heights[1] > heights[0] + 0.02  # hot smoke climbs


def test_project_removes_divergence(gas_runner):
    s = smoke_solver(gas_runner)
    geo = as_geometry(s)
    rng = np.random.default_rng(1)
    m = GN.gas_mask(geo)
    vel = np.array(geo.read("point", "vel"))
    vel[m] += rng.normal(0, 0.5, (int(m.sum()), 3))
    geo.set_attrib("point", "vel", vel)

    def div(g):
        with GN.Volume.of(g, "t").solver(g) as sol:
            pl = sol.r.plan()
            sol._walls(pl)
            pl.run()
            return np.abs(sol.divergence()).max()

    before = div(geo)
    after = div(run("gas_project", geo, tolerance=1e-6, iterations=500))
    assert after < before * 1e-2


def test_diffuse_keeps_mass_and_dissipate_fades_exactly(vulkan):
    g = run("gas_volume", Geometry(), center=(0.0, 0.0, 1.0), size=(1.6, 1.6, 1.6), voxel=0.05, walls="open")
    g = run("gas_emit", g, center=(0.0, 0.0, 1.0), size=(0.2, 0.2, 0.2), temperature=0.0)
    total = float(np.asarray(g.read("point", "density")).sum())
    peak = float(np.asarray(g.read("point", "density")).max())
    d = run("gas_diffuse", g, rate=0.005)
    assert float(np.asarray(d.read("point", "density")).sum()) == pytest.approx(total, rel=1e-5)
    assert float(np.asarray(d.read("point", "density")).max()) < peak
    f = run("gas_dissipate", g, rate=2.0)
    assert np.allclose(np.asarray(f.read("point", "density")),
                       np.asarray(g.read("point", "density")) * math.exp(-2.0 / 24), rtol=1e-6, atol=1e-7)
    with pytest.raises(Exception, match="no channel"):
        run("gas_dissipate", g, channels="fuel")


def test_gas_volume_keeps_other_geometry_and_checks_names():
    pts = particles([[0, 0, 0], [1, 1, 1]])
    g = run("gas_volume", pts, channels="density fuel")
    assert g.count("point") == 2 and not GN.gas_mask(g).any()
    assert GN.Volume.of(g, "t").channels == ["density", "fuel"]
    with pytest.raises(Exception, match="plain name"):
        run("gas_volume", Geometry(), channels="den-sity")
    with pytest.raises(Exception, match="kept for the gas"):
        run("gas_volume", Geometry(), channels="vel")
    with pytest.raises(Exception, match="no gas"):
        run("gas_advect", pts)


def test_gas_survives_bake_files(tmp_path, vulkan):
    g = run("gas_volume", Geometry(), size=(0.8, 0.8, 0.8), voxel=0.05)
    g = run("gas_emit", g, center=(0.0, 0.0, 1.0), size=(0.2, 0.2, 0.2))
    Z.write_frame(str(tmp_path), "b", 3, {"geometry": g})
    back = Z.read_frame(str(tmp_path), "b", 3)["geometry"]
    assert GN.Volume.of(back, "t").channels == ["density", "temperature"]
    assert np.array_equal(dense(back, "density", GN.Volume.of(g, "t").size),
                          dense(g, "density", GN.Volume.of(g, "t").size))
    run("gas_advect", back)  # the read-back gas still cooks


def test_emit_from_particles_puts_smoke_round_each(vulkan):
    pts = particles([[0.0, 0.0, 0.5], [0.3, 0.0, 0.5]])
    g = run("gas_volume", pts, center=(0.0, 0.0, 0.5), size=(1.0, 1.0, 1.0), voxel=0.05)
    g = run("gas_emit", g, source="particles", size=(0.2, 0.2, 0.2), temperature=0.0)
    m = GN.gas_mask(g)
    d = np.asarray(g.read("point", "density"))
    P = np.asarray(g.P)
    near = [np.linalg.norm(P[m] - c, axis=1) < 0.04 for c in ([0.0, 0.0, 0.5], [0.3, 0.0, 0.5])]
    assert all(np.all(d[m][k] > 0.99) for k in near)
    assert np.all(d[m][np.linalg.norm(P[m] - [0.15, 0.3, 0.5], axis=1) < 0.05] == 0)
    assert (~m).sum() == 2  # the particles stay


# -- forces --------------------------------------------------------------------------------------------------
def test_wind_matches_its_closed_form_over_steps():
    g = particles([[0, 0, 0]], [[0, 0, 0]])
    ctx = G.Ctx("w", frame=1.0, fps=24.0)
    for _ in range(10):
        g = run("force_wind", g, ctx, velocity=(4.0, 0.0, 0.0), drag=2.0)
    want = 4.0 * (1 - (1 - 2.0 / 24) ** 10)
    assert np.asarray(g.read("point", "v"))[0] == pytest.approx([want, 0, 0])


def test_drag_decays_exactly_even_when_strong():
    g = particles([[0, 0, 0]], [[2.0, 0, -1.0]])
    out = run("force_drag", g, rate=500.0)
    assert np.allclose(np.asarray(out.read("point", "v")), np.array([[2.0, 0, -1.0]]) * math.exp(-500 / 24))


def test_point_force_and_vortex_directions():
    g = particles([[1.0, 0, 0], [0, 2.0, 0]], np.zeros((2, 3)))
    a = np.asarray(run("force_point", g, position=(0.0, 0.0, 0.0), strength=24.0).read("point", "v"))
    assert np.allclose(a, [[-1, 0, 0], [0, -1, 0]])
    far = np.asarray(run("force_point", g, position=(0.0, 0.0, 0.0), strength=24.0, radius=1.5).read("point", "v"))
    assert np.allclose(far[1], 0) and far[0][0] < 0
    v = np.asarray(run("force_vortex", g, swirl=1.0, pull=0.0, drag=24.0, radius=10.0).read("point", "v"))
    assert v[0][1] > 0 and abs(v[0][0]) < 1e-9  # counter-clockwise round +z at (1, 0, 0) is +y
    assert v[1][0] < 0 and abs(v[1][1]) < 1e-9
    pulled = np.asarray(run("force_vortex", g, swirl=0.0, pull=24.0, drag=0.0, radius=10.0).read("point", "v"))
    assert pulled[0][0] < 0 and pulled[1][1] < 0


def test_fan_blows_only_in_its_cone():
    g = particles([[0, 0, 1.0], [1.0, 0, 0.2], [0, 0, -1.0]], np.zeros((3, 3)))
    v = np.asarray(run("force_fan", g, speed=5.0, angle=20.0, reach=5.0).read("point", "v"))
    assert v[0][2] > 0 and np.allclose(v[1:], 0)


def test_forces_push_the_gas_faces_and_skip_it_when_asked(vulkan):
    g = run("gas_volume", Geometry(), size=(0.8, 0.8, 0.8), voxel=0.05)
    g = run("gas_emit", g, center=(0.0, 0.0, 1.0), size=(0.2, 0.2, 0.2))
    m = GN.gas_mask(g)
    out = run("force_wind", g, velocity=(2.4, 0.0, 0.0), drag=1.0)
    vel = np.asarray(out.read("point", "vel"))[m]
    assert np.allclose(vel[:, 0], 0.1) and np.allclose(vel[:, 1:], 0)
    same = run("force_wind", g, velocity=(2.4, 0.0, 0.0), gas=False)
    assert np.allclose(np.asarray(same.read("point", "vel")), np.asarray(g.read("point", "vel")))
    assert not same.has_attrib("point", "v") or np.allclose(np.asarray(same.read("point", "v"))[m], 0)


# -- particle operators --------------------------------------------------------------------------------------
def particle_sim(substeps: int, nodes, frame: float):
    g = G.Graph()
    b, e = g.add_node("sim_begin", "sb", {"substeps": substeps}), g.add_node("sim_end", "se")
    g.connect(b, "zone", e, "zone")
    prev = b
    for i, (t, p) in enumerate(nodes):
        k = g.add_node(t, f"n{i}", p)
        g.connect(prev, "geometry", k, "geometry")
        prev = k
    g.connect(prev, "geometry", e, "geometry")
    return g.evaluate(e, {}, frame=frame)["geometry"]


def test_source_follows_the_rate_at_any_substeps():
    for sub in (1, 3):
        Z.CACHE.clear()
        geo = particle_sim(sub, [("particle_source", {"rate": 100.0})], 25.0)
        assert geo.count("point") == 100
        assert sorted(np.asarray(geo.read("point", "id")).tolist()) == list(range(100))
        assert set(np.asarray(geo.read("point", "age")).tolist()) == {0.0}


def test_source_on_a_surface_stays_on_it_and_moves_along_normals():
    grid = G.NODE_TYPES["grid"]
    em = grid.cook(G.Ctx("g"), {}, {**grid.defaults})["geometry"]
    z0 = float(np.asarray(em.P)[:, 2].mean())
    out = run("particle_source", {"geometry": None, "emitter": em}, G.Ctx("s", frame=24.0, fps=24.0),
              rate=2400.0, velocity=(0.0, 0.0, 0.0), normal_speed=1.0, spread=0.0)
    P, v = np.asarray(out.P), np.asarray(out.read("point", "v"))
    assert out.count("point") == 100
    assert np.allclose(P[:, 2], z0) and np.allclose(np.abs(v[:, 2]), 1.0)


def test_particles_age_and_die_when_old():
    geo = particle_sim(1, [("particle_source", {"rate": 24.0, "life": 0.5, "life_spread": 0.0}),
                           ("particle_step", {"gravity": (0.0, 0.0, 0.0)}), ("particle_kill", {})], 49.0)
    age = np.asarray(geo.read("point", "age"))
    # 24 a second, each living half a second: a new one ages a step in the step it is made, so 11 are alive
    assert sorted(age.tolist()) == pytest.approx([i / 24 for i in range(1, 12)])


def test_collide_bounces_off_the_ground_and_a_mesh():
    g = particles([[0, 0, -0.1]], [[0, 0, -2.4]])  # came from z = 0 this step
    out = run("particle_collide", g, bounce=0.5, friction=0.0)
    assert np.asarray(out.P)[0, 2] >= 0
    assert np.asarray(out.read("point", "v"))[0] == pytest.approx([0, 0, 1.2])
    assert int(np.asarray(out.read("point", "hit"))[0]) == 1
    grid = G.NODE_TYPES["grid"]
    wall = grid.cook(G.Ctx("g"), {}, {**grid.defaults})["geometry"]
    zw = float(np.asarray(wall.P)[:, 2].mean())
    g = particles([[0.1, 0.1, zw - 0.05], [5.0, 5.0, zw - 0.05]], [[0, 0, -2.4], [0, 0, -2.4]])
    out = run("particle_collide", {"geometry": g, "collider": wall}, ground=False, response="stick")
    P = np.asarray(out.P)
    assert P[0, 2] == pytest.approx(zw, abs=1e-4) and P[1, 2] == pytest.approx(zw - 0.05)
    assert np.asarray(out.read("point", "hit")).tolist() == [1, 0]
    gone = run("particle_collide", {"geometry": g, "collider": wall}, ground=False, response="kill")
    assert gone.count("point") == 1


def test_kill_outside_a_box_and_at_random_is_repeatable():
    rng = np.random.default_rng(0)
    g = particles(rng.uniform(-2, 2, (1000, 3)))
    inside = run("particle_kill", g, old=False, outside=True, size=(2.0, 2.0, 2.0))
    assert np.all(np.abs(np.asarray(inside.P)) <= 1.0)
    a = run("particle_kill", g, old=False, chance=24.0 * math.log(2))
    b = run("particle_kill", g, old=False, chance=24.0 * math.log(2))
    assert a.count("point") == b.count("point") and 400 < a.count("point") < 600


def test_attract_pulls_to_the_nearest_goal_point():
    goal = particles([[1.0, 0, 0], [-1.0, 0, 0]])
    g = particles([[0.6, 0, 0], [-0.4, 0.2, 0]], np.zeros((2, 3)))
    v = np.asarray(run("particle_attract", {"geometry": g, "goal": goal}, strength=24.0, damping=0.0).read("point", "v"))
    assert np.allclose(v, [[0.4, 0, 0], [-0.6, -0.2, 0]])


def test_particles_follow_the_gas_flow(vulkan):
    g = run("gas_volume", particles([[0.0, 0.0, 1.0]], [[0, 0, 0]]), size=(1.0, 1.0, 1.0), voxel=0.05)
    g = run("gas_emit", g, center=(0.0, 0.0, 1.0), size=(0.6, 0.6, 0.6), velocity=(1.0, 0.0, 0.0))
    out = run("particle_follow_gas", g, grip=1000.0)
    m = ~GN.gas_mask(out)
    assert np.asarray(out.read("point", "v"))[m][0] == pytest.approx([1.0, 0, 0], abs=1e-3)


def test_step_particles_leaves_the_gas_alone(vulkan):
    g = run("gas_volume", particles([[0.0, 0.0, 1.0]], [[1.0, 0, 0]]), size=(0.8, 0.8, 0.8), voxel=0.05)
    g = run("gas_emit", g, center=(0.0, 0.0, 1.0), size=(0.2, 0.2, 0.2))
    out = run("particle_step", g)
    m = GN.gas_mask(out)
    assert np.array_equal(np.asarray(out.P)[m], np.asarray(g.P)[m])
    assert np.asarray(out.P)[~m][0][0] == pytest.approx(1.0 / 24)


def test_every_n5_node_tells_its_story():
    from orrunfx.core import node_story as S

    names = [k for k in G.NODE_TYPES if k.startswith(("gas_volume", "gas_emit", "gas_advect", "gas_buoyancy",
                                                     "gas_vorticity", "gas_diffuse", "gas_project", "gas_dissipate",
                                                     "force_", "particle_"))]
    assert len(names) >= 18
    for k in names:
        t = G.NODE_TYPES[k]
        assert t.summary and t.help, k
        assert S.summary(t.summary, dict(t.defaults), t.params), k


# -- review fixes ----------------------------------------------------------------------------------------------
def test_diffuse_keeps_mass_against_a_floor_and_tile_edges(vulkan):
    g = run("gas_volume", Geometry(), center=(0.0, 0.0, 0.4), size=(0.8, 0.8, 0.8), voxel=0.05, walls="floor")
    g = run("gas_emit", g, center=(0.0, 0.0, 0.05), size=(0.3, 0.3, 0.3), temperature=0.0)
    total = float(np.asarray(g.read("point", "density")).sum())
    d = run("gas_diffuse", g, rate=0.2)
    assert float(np.asarray(d.read("point", "density")).sum()) == pytest.approx(total, rel=1e-5)


def test_emit_from_particles_leaves_other_voxels_and_pushes(vulkan):
    pts = particles([[0.0, 0.0, 0.5]])
    g = run("gas_volume", pts, center=(0.0, 0.0, 0.5), size=(1.0, 1.0, 1.0), voxel=0.05)
    g = run("gas_emit", g, center=(0.3, 0.3, 0.5), size=(0.2, 0.2, 0.2), density=0.0, temperature=-1200.0, mode="add")
    g = run("gas_emit", g, source="particles", size=(0.2, 0.2, 0.2), temperature=10.0, velocity=(0.0, 0.0, 2.0))
    m = GN.gas_mask(g)
    T, P = np.asarray(g.read("point", "temperature"))[m], np.asarray(g.P)[m]
    assert T[np.linalg.norm(P - [0.3, 0.3, 0.5], axis=1) < 0.05].min() < -40  # the cold spot stays cold
    w = np.asarray(g.read("point", "vel"))[m][:, 2]
    assert w[np.linalg.norm(P - [0.0, 0.0, 0.5], axis=1) < 0.05].max() == pytest.approx(2.0)


def test_vortex_steers_gas_like_particles(vulkan):
    """A force that mixes velocity components (Vortex steers along its tangent) gives a gas face the same change
    as a particle sitting on that face with the same flow."""
    g = run("gas_volume", Geometry(), center=(0.0, 0.0, 1.0), size=(1.0, 1.0, 1.0), voxel=0.05)
    g = run("gas_emit", g, center=(0.25, 0.0, 1.0), size=(0.4, 0.4, 0.4), velocity=(1.0, 0.0, 0.0))
    kw = dict(position=(0.0, 0.0, 1.0), swirl=0.0, pull=0.0, drag=24.0, radius=10.0)
    out = run("force_vortex", g, **kw)
    vol = GN.Volume.of(g, "t")
    m = GN.gas_mask(out)
    ijk, vel = np.asarray(out.read("point", "voxel"))[m], np.asarray(out.read("point", "vel"))[m]
    row = int(np.nonzero(np.all(ijk == np.floor((np.array([0.25, -0.05, 1.0]) - vol.origin) / vol.dx), axis=1))[0][0])
    face = vol.origin + (ijk[row] + [0.5, 0.0, 0.5]) * vol.dx  # its low y face
    p = particles([face], [[1.0, 0.0, 0.0]])
    pv = np.asarray(run("force_vortex", p, **kw).read("point", "v"))[0]
    assert abs(pv[1]) > 0.05  # off the axis line the tangent has an x part, so the flow is steered
    assert vel[row][1] == pytest.approx(pv[1], abs=0.01)


def test_follow_gas_leaves_particles_outside_the_smoke_alone_and_samples_sparse_gas(vulkan):
    g = run("gas_volume", particles([[0.0, 0.0, 1.0], [80.0, 0.0, 1.0]], [[0, 0, 5.0], [0, 0, 5.0]]),
            center=(40.0, 0.0, 1.0), size=(100.0, 2.0, 2.0), voxel=0.05)
    g = run("gas_emit", g, center=(0.0, 0.0, 1.0), size=(0.4, 0.4, 0.4), velocity=(1.0, 0.0, 0.0))
    g = run("gas_emit", g, center=(90.0, 0.0, 1.0), size=(0.4, 0.4, 0.4))
    out = run("particle_follow_gas", g, grip=1000.0)
    v = np.asarray(out.read("point", "v"))[~GN.gas_mask(out)]
    assert v[0] == pytest.approx([1.0, 0, 0], abs=1e-3) and v[1] == pytest.approx([0, 0, 5.0])


def test_a_second_collide_keeps_the_first_ones_hits():
    g = particles([[0, 0, -0.1], [3.0, 0, 1.0]], [[0, 0, -2.4], [0, 0, 0]])
    g.set_group("point", "far", np.array([False, True]))
    once = run("particle_collide", g)
    twice = run("particle_collide", once, group="far")
    assert np.asarray(twice.read("point", "hit")).tolist() == [1, 0]
