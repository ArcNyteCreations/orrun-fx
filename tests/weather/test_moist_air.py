# SPDX-License-Identifier: GPL-3.0-or-later
"""Moist air, clouds, rain and snow (weather/, docs/plans/sims-weather.md gates A1-A9). The bubble benchmark runs on a
coarse grid here; its published 100 m grid runs on the GPU (weather/benchmark.py)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from orrunfx.weather import sounding as S

vk = pytest.importorskip("orrunfx.weather.vk")
SIDES_Y = 4 | 8 | 16 | 32  # closed but for the two x sides


@pytest.fixture(autouse=True)
def _device():
    from orrunfx.core import vulkan_backend

    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan device (hardware or lavapipe)")


def _still(theta=300.0, qv=0.0, top=20_000.0):
    return S.Sounding(np.array([0.0, top]), np.array([theta, theta]), np.array([qv, qv]))


def _solver(nx=32, ny=8, nz=16, dx=100.0, land=None, awake=True, **kw):
    kw = {"closed": SIDES_Y, "sounding": _still(), "sponge": 0.0, **kw}
    s = vk.WeatherSettings(lo=(-0.5 * nx * dx, 0.0, 0.0), hi=(0.5 * nx * dx, ny * dx, nz * dx), dx=dx, **kw)
    w = vk.VkWeather(s, land=land)
    if awake:
        every = np.argwhere(np.ones(w.grid.tiles_shape, bool)).astype(np.int32)
        w.wanted_tiles = lambda: every
    w.reset()
    w.update_tiles()
    return w


# -- A1 the sky ------------------------------------------------------------------------------------------------------
def test_sounding_is_hydrostatic():
    z = np.arange(0.0, 12_000.0, 20.0)
    for kind in S.KINDS:
        a = S.build(kind).at(z)
        dpdz = (a["p"][2:] - a["p"][:-2]) / 40.0
        np.testing.assert_allclose(dpdz, -S.G * a["rho"][1:-1], rtol=2e-3)  # (kinks of the profile are smoothed)
        mean = 0.5 * (a["rho"][1:] + a["rho"][:-1])
        assert abs((a["p"][0] - a["p"][-1]) / (S.G * mean.sum() * 20.0) - 1.0) < 1e-4, kind


def test_storm_air_can_storm_and_steady_air_cannot():
    storm = S.build("storm").parcel(dz=50.0)
    assert 1500.0 < storm["cape_free"] < 3000.0
    assert 800.0 < storm["lcl"] < 1400.0 and storm["el"] > 9000.0
    fair = S.build("fair").parcel(dz=50.0, warm=0.5)
    assert 400.0 < fair["lcl"] < 800.0  # BOMEX's cloud base is near 500 m
    assert fair["el"] < 7000.0
    for kind in ("rain", "snow", "clear"):
        assert S.build(kind).parcel(dz=50.0)["cape"] < 10.0


def test_saturation_keeps_water_and_energy():
    th, qv, qc = S.saturate(np.array([300.0, 280.0, 300.0]), np.array([0.03, 0.001, 0.01]), np.array([0.0, 0.004, 0.0]), 9e4)
    np.testing.assert_allclose(qv + qc, [0.03, 0.005, 0.01], rtol=1e-12)
    pi = 0.9**S.KAPPA
    assert abs(qv[0] / S.q_sat(th[0] * pi, 9e4) - 1.0) < 1e-6  # cloud and vapour in balance
    assert th[0] > 300.0 and th[1] < 280.0  # condensing warms, evaporating cools
    assert qc[2] == 0.0 and th[2] == 300.0


# -- A2, A3 the published bubble ---------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("moist", [False, True])
def test_rising_bubble(moist):
    from orrunfx.weather.benchmark import run

    # 208 m cells: the band is 20 % here, 15 % on the published 100 m grid (app/weather_shot_gpu.py)
    r = run(moist, levels=48, dt=6.0)
    assert abs(r["w"] / r["paper"]["w"] - 1.0) < 0.20, r
    if not moist:  # the paper has 2.07 K: the plan's recorded miss, which must not grow
        assert 1.25 < r["theta"] < 2.07, r
    assert r["theta_min"] > -0.05
    assert r["water_drift"] < 1e-4


# -- A4 the pressure solve -----------------------------------------------------------------------------------------------
def test_constant_density_is_the_gas_solver():
    w = _solver(nx=32, nz=16)
    w.base[:, [vk.RHO, vk.SRHO, vk.RHOF]] = 1.0
    w._base = w.r.buffer(0, w.base.astype(np.float32))
    g = w.grid
    x = w.centres()
    rng = np.random.default_rng(1)
    w.put("rhs", np.where(x[:, 3] > 0, rng.normal(size=len(x)), 0.0))
    pl = w.r.plan()
    pl.add("gas_fill", g.threads, g.addr, p=(g["solid"],), s=(0.0,))
    pl.add("gas_kinds", g.threads, g.addr, p=(g["solid"], g["kind"]))
    pl.run()
    w.put("tmp_a", np.where(x[:, 3] > 0, rng.normal(size=len(x)), 0.0))
    out = []
    for name, base in (("wx_apply", (w._base,)), ("pg_apply", ())):  # the matrix itself, bit by bit
        pl = w.r.plan()
        pl.add(name, g.threads, g.addr, p=(g["kind"], g["tmp_a"], g["tmp_b"], g["tmp_b"], *base))
        pl.run()
        out.append(g.values("tmp_b").copy())
    assert np.abs(out[0]).max() > 1.0
    np.testing.assert_array_equal(*out)
    w.pressure.operator = ("wx_apply", "wx_residual", (w._base,))
    w.pressure.solve(g["kind"], g["rhs"], g["pressure"])
    ours = g.values("pressure").copy()
    del w.pressure.operator
    w.put("pressure", np.zeros(len(x)))
    w.pressure.solve(g["kind"], g["rhs"], g["pressure"])
    np.testing.assert_allclose(ours, g.values("pressure"), atol=1e-5 * np.abs(ours).max())


def test_mass_is_kept_where_the_air_thins():
    w = _solver(nx=32, nz=48, dx=250.0, sounding=S.build("storm"), bubbles=(vk.Bubble((0, 0, 3000), (2000, 1e9, 2000), 3.0),))
    for _ in range(3):
        info = w.step(5.0)
    assert info["pressure_residual"] < 1e-4
    g = w.grid
    i, j, k = np.indices(g.shape)
    full = {}
    c = g.voxel_coords()
    keep = w.centres()[:, 3] > 0
    for n in "uvw":
        a = np.zeros(np.array(g.shape) + 1)
        a[tuple(c[keep].T)] = g.values(n)[keep]
        full[n] = a
    rho, rf = w.base[1:-1, vk.RHO], np.append(w.base[1:-1, vk.RHOF], 0.0)
    u, wz = full["u"], full["w"] * rf
    div = (u[1:, :-1, :-1] - u[:-1, :-1, :-1]) * rho + wz[:-1, :-1, 1:] - wz[:-1, :-1, :-1]
    assert np.abs(div[1:-1]).max() < 2e-3 * np.abs(wz).max()  # (the last column's far face is not stored)


def test_closed_on_every_side_is_refused():
    with pytest.raises(ValueError, match="open side"):
        vk.VkWeather(vk.WeatherSettings(closed=63))


# -- A5, A7 rain and snow --------------------------------------------------------------------------------------------
def _layer(w, amount=1e-5, lo=800.0, hi=1200.0):
    """Rain in the middle of the domain, little enough that its weight does not drive it out of the open sides."""
    x = w.centres()
    w.put("qp", np.where((x[:, 3] > 0) & (np.abs(x[:, 0]) < 400.0) & (x[:, 2] > lo) & (x[:, 2] < hi), amount, 0.0))


@pytest.mark.parametrize("celsius,speed,kind", [(20.0, 10.0, 0), (-10.0, 2.0, 1)])
def test_what_falls_lands_on_time_and_nothing_is_lost(celsius, speed, kind):
    w = _solver(nx=32, nz=16, sounding=_still(celsius + 273.15), evaporate=0.0)
    w.speeds()
    _layer(w)
    start = w.water()["qp"]
    dt = 40.0 / speed
    landed = []
    for _ in range(36):
        w.step(dt)
        landed.append(w.water()["ground"])
    a = w.water()
    assert abs(sum(a.values()) / start - 1.0) < 1e-4
    ground = w.read_landed()
    assert ground[..., kind].sum() > 0.99 * ground.sum()  # rain in warm air, snow in frost
    half = np.interp(0.5 * start, landed, dt * np.arange(1, 37))
    assert abs(half * speed / 1000.0 - 1.0) < 0.12  # the layer's middle, 1000 m up


def test_packed_ice_falls_as_hail_and_thin_snow_floats():
    """Much frozen water in a cubic metre rimes and falls faster, as sounding.rimed_share says; little stays snow."""
    T, dt = 263.15, 8.0
    for water in (2.0e-4, 5.0e-3):
        w = _solver(nx=32, nz=16, sounding=_still(T), evaporate=0.0)
        w.speeds()
        z = w.centres()[:, 2]
        rho = w.level_values(vk.RHO)
        w.put("qp", np.where(z > 700.0, water / rho, 0.0))
        w.step(dt)
        # what crossed the layer's underside, against the speed its ice should have there
        fell = float((w.grid.values("qp") * rho)[z < 700.0].sum()) / 256.0 * w.grid.dx / (water * dt)
        k = int(np.argmin(np.abs(z - 750.0)))
        cold = float((w.level_values(vk.TH) * w.level_values(vk.PI))[k])
        want = 2.0 + (10.0 - 2.0) * float(S.rimed_share(cold, water))
        assert fell == pytest.approx(want, rel=0.1), water
    assert want > 6.0


@pytest.mark.slow
@pytest.mark.parametrize("awake", [True, False])
def test_vapour_cloud_rain_and_ground_add_up(awake):
    """A moist bubble makes a cloud, the cloud rains, the rain lands: all the water is somewhere at the end."""
    w = _solver(nx=128, nz=32, awake=awake, sounding=_still(300.0, qv=0.003), autoconversion=5e-3, cloud_limit=2e-4)
    every = np.argwhere(np.ones(w.grid.tiles_shape, bool)).astype(np.int32)
    if not awake:
        own, w.wanted_tiles = w.wanted_tiles, lambda: every
        w.update_tiles()
    x = w.centres()
    r = np.hypot(x[:, 0], x[:, 2] - 1000.0) / 800.0
    w.put("qv", np.where(x[:, 3] > 0, 0.012 * np.cos(0.5 * np.pi * np.minimum(r, 1.0)) ** 2, 0.0))
    if not awake:
        w.wanted_tiles = own
    start = sum(w.water().values())
    cloud = 0.0
    for _ in range(90):
        w.step(10.0)
        a = w.water()
        cloud = max(cloud, a["qc"])
    assert cloud > 0.0 and a["ground"] > 0.0
    assert abs(sum(a.values()) / start - 1.0) < 1e-4
    if not awake:
        assert w.grid.n_active < len(every)


@pytest.mark.parametrize("celsius, kind", [(2.0, 0), (0.0, 1)])
def test_rain_above_two_degrees_and_snow_below_zero(celsius, kind):
    share = float(S.rain_share(celsius + 273.15))
    assert share == (1.0 if kind == 0 else 0.0)


def test_rain_cools_the_dry_air_under_it():
    w = _solver(nx=32, nz=16, sounding=_still(295.0, qv=0.004))
    _layer(w, 1e-3)
    before = sum(w.water().values())
    for _ in range(10):
        w.step(4.0)
    assert w.grid.values("theta").min() < -0.05 and w.grid.values("qv").max() > 1e-5
    assert abs(sum(w.water().values()) - before) < 1e-4 * before


# -- A6 a cloud over warm ground ---------------------------------------------------------------------------------------
@pytest.mark.slow
def test_clouds_form_at_the_height_the_air_says():
    dx = 100.0
    snd = S.build("fair")
    w = _solver(nx=48, ny=8, nz=32, dx=dx, awake=False, sounding=snd, heat=300.0, evaporation=300.0, patch=1200.0,
                edge=400.0, sponge=0.2, cloud_limit=1.0)
    for _ in range(90):
        w.step(20.0)
        if w.grid.values("qc").max() > 2e-4:
            break
    x = w.centres()
    qc = w.grid.values("qc")
    assert qc.max() > 2e-4, "no cloud in half an hour over warm ground"
    base = x[qc > 1e-5, 2].min()
    # the air that rises is what the ground has made of it: its own level of condensation
    low = (x[:, 2] < 400.0) & (x[:, 3] > 0)
    warm, moist = w.grid.values("theta")[low], w.grid.values("qv")[low]
    top = warm > np.quantile(warm, 0.5)
    lcl = snd.parcel(dz=10.0, warm=float(warm[top].mean()), moist=float(moist[top].mean()))["lcl"]
    assert abs(base - lcl) <= max(dx, 0.1 * lcl), (base, lcl)
    assert w.grid.values("w").max() < np.sqrt(2.0 * snd.parcel(warm=1.0)["cape_free"])


# -- A8 land ----------------------------------------------------------------------------------------------------------
@pytest.mark.slow
def test_wind_over_a_ridge_rains_on_the_windward_side():
    nx, ny, dx = 64, 8, 400.0  # a broad ridge: rain that forms in
    # minutes: a narrow ridge or slow drops let the wind carry it past the top
    x = (np.arange(nx) + 0.5 - 0.5 * nx) * dx
    land = np.repeat((1500.0 * np.exp(-((x / 5000.0) ** 2)))[None], ny, axis=0).astype(np.float32)
    w = _solver(nx=nx, ny=ny, nz=16, dx=dx, land=land, sounding=S.build("rain", wind=8.0), sponge=0.3,
                autoconversion=5e-3, cloud_limit=5e-4)
    for _ in range(150):
        w.step(24.0)
    assert w.grid.values("qc").max() > 1e-4
    fell = w.read_landed().sum(axis=(0, 2))
    assert fell.sum() > 0.0
    assert fell[: nx // 2].sum() > fell[nx // 2 :].sum()


# -- A9 repeat and resume --------------------------------------------------------------------------------------------
def test_runs_repeat_and_resume():
    def make():
        return _solver(nx=32, nz=16, dx=200.0, sounding=S.build("storm"), awake=False, heat=200.0, evaporation=200.0,
                       bubbles=(vk.Bubble((0, 800, 1500), (1200, 1200, 1000), 3.0, 0.95),))

    def state(w):
        return {n: w.grid.values(n).copy() for n in ("u", "w", "theta", "qv", "qc", "qp")} | {"land": w.read_landed()}

    import warp as wp

    from orrunfx.core import checkpoint

    wp.init()

    def held(w):  # what a checkpoint walks of a simulation
        return SimpleNamespace(solvers={}, scheduler=w, device="cpu")

    a, b = make(), make()
    for i in range(8):
        a.step(6.0)
        if i == 3:
            saved = checkpoint.snapshot(held(a))
    for _ in range(8):
        b.step(6.0)
    sa, sb = state(a), state(b)
    for n in sa:
        np.testing.assert_array_equal(sa[n], sb[n], err_msg=n)
    c = make()
    checkpoint.restore(held(c), *saved)
    for _ in range(4):
        c.step(6.0)
    for n, v in state(c).items():
        np.testing.assert_array_equal(v, sa[n], err_msg=n)


def test_wind_wakes_the_air_over_hills_without_any_heat():
    land = np.zeros((8, 64), np.float32)
    land[:, 24:40] = 900.0
    s = S.build("rain", wind=10.0)
    still, windy = (_solver(nx=64, nz=16, land=land, awake=False, sounding=x) for x in (S.build("rain", wind=0.0), s))
    for w in (still, windy):
        w.step(5.0)
    assert still.grid.n_active == 0 and windy.grid.n_active > 0
    w = windy
    for _ in range(5):
        w.step(5.0)
    assert np.abs(w.grid.values("w")).max() > 0.5


# -- a storm that sails out of its box -------------------------------------------------------------------------------
def test_clouds_past_the_box_are_drawn_and_far_dry_air_sleeps():
    from orrunfx.weather.look import volume

    s = vk.WeatherSettings(lo=(-1600.0, -1600.0, 0.0), hi=(1600.0, 1600.0, 3200.0), dx=100.0, sounding=S.build("clear"),
                           reach=1600.0)
    w = vk.VkWeather(s)
    tiles = np.array([[x, 1, 1] for x in range(12)], np.int32)  # 4 in the box, then 8 past its open side
    w.grid.set_tiles(tiles)
    x = w.grid.voxel_coords()[:, 0]
    w.put("theta", np.full(len(x), 0.2))  # waves everywhere
    w.put("qc", np.where((x >= 40) & (x < 44), 1e-3, 0.0))  # one cloud, in tile 5
    v = volume(w, detail=0.0)
    assert v is not None
    east = v["translation"][0] + v["voxel_size"] * 8 * (v["tiles"][:, 0].max() + 1)
    assert east > 1600.0
    kept = np.unique(w._near(tiles)[:, 0])
    assert set(range(6)) <= set(kept.tolist()) and kept.max() == 5 + s.pad + 2  # the box, and 1600 m past the cloud


def test_air_over_land_has_no_sealed_pockets_to_look_for():
    """The search for sealed pockets is skipped over any land that stays under the lid: it would find none."""
    from orrunfx.gas.tiles import sealed_pockets

    land = np.random.default_rng(3).uniform(0.0, 1390.0, (16, 32)).astype(np.float32)  # pits one column wide
    bubble = [vk.Bubble((0.0, 800.0, 900.0), (600.0, 600.0, 500.0), 2.0)]
    runs = []
    for look in (False, True):
        w = _solver(ny=16, land=land, awake=False, bubbles=bubble)
        assert not w.pressure.pockets
        w.pressure.pockets = look
        for _ in range(3):
            w.step(10.0)
        assert w.pressure.pinned == 0 and not sealed_pockets(w.grid, w.grid.field_numpy("kind"))
        runs.append(w.grid.field_numpy("w"))
        w.close()
    assert np.abs(runs[0]).max() > 0.01
    np.testing.assert_array_equal(*runs)
    land[:, 5] = 1600.0  # a ridge up to the lid can wall air in
    w = _solver(ny=16, land=land, awake=False)
    assert w.pressure.pockets
    w.close()
