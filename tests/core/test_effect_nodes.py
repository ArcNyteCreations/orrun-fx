# SPDX-License-Identifier: GPL-3.0-or-later
"""Point code, the point and particle nodes made of it, and the curve nodes (docs/EFFECTS.md)."""

from types import SimpleNamespace

import numpy as np
import pytest

from orrunfx.core import gpupoints as GP
from orrunfx.core import nodegraph as N
from orrunfx.core import pointprog as PP
from orrunfx.core.geometry import Geometry, GeometryError


def ctx(frame=1):
    return SimpleNamespace(node_id="n", frame=frame, fps=24.0, dt=1 / 24, step=1 / 24, time=frame / 24)


def cook(name, g=None, version=None, frame=1, inputs=None, out="geometry", **p):
    t = N.NODE_VERSIONS[name][version] if version else N.NODE_TYPES[name]
    return t.cook(ctx(frame), {"geometry": g, **(inputs or {})}, {**t.defaults, **p})[out]


def cloud(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    g = Geometry.from_points(rng.random((n, 3)) * 4 - 2)
    g.set_attrib("point", "v", rng.normal(size=(n, 3)))
    g.set_attrib("point", "age", rng.random(n))
    g.set_attrib("point", "life", np.full(n, 0.8))
    g.set_attrib("point", "id", np.arange(n), type="int")
    g.set_group("point", "half", rng.random(n) < 0.5)
    return g


@pytest.fixture
def vulkan(monkeypatch):
    from orrunfx.core import vulkan_backend

    pytest.importorskip("slangpy")
    if not vulkan_backend.pick().usable:
        pytest.skip("no Vulkan here")
    monkeypatch.setattr(GP, "_gpu", GP._gpu or None)  # (an earlier test may have found no card and kept that)


@pytest.fixture(params=["cpu", "gpu"], ids=["numpy", "kernels"])
def where(request, monkeypatch):
    """The test on the CPU and on the GPU (a software Vulkan where there is no card)."""
    if request.param == "gpu":
        request.getfixturevalue("vulkan")
    monkeypatch.setenv("ORRUNFX_POINTS", request.param)
    monkeypatch.setattr(GP, "MIN_POINTS", 100)
    monkeypatch.setattr(GP, "_gpu", None if GP._gpu is False else GP._gpu)
    yield request.param
    assert request.param == "cpu" or GP._gpu, "it fell back to NumPy"


CODE = """d = length(@P)
@v += curl(@P / 0.5, time, 3) * 3 * dt
@Cd = mix(vec(1, 0, 0), temperature(2000 + @age * 4000), smoothstep(0, 2, d))
if @age > 0.5 and not rand(@id, 3) < 0.2:
    @w = fit(noise(@P * 3, time), -0.5, 0.5, 0, 1) + fbm(@P)
    @P.x += 0.1
elif d < 1: @w = 7
q = vec(@P.x % 0.3, atan2(@P.y, @P.x), pow(abs(@P.z), 0.7))
@q = rotate(@P, vec(0, 0, 1), 30) * rand3(@id) + q / 0 + noise3(q.xyz.x)"""


def test_the_gpu_gives_what_numpy_gives(monkeypatch, vulkan):
    monkeypatch.setattr(GP, "MIN_POINTS", 100)
    code = CODE.replace("q.xyz.x", "q.x")
    got = {}
    for mode in ("cpu", "gpu"):
        monkeypatch.setenv("ORRUNFX_POINTS", mode)
        g = GP.apply(cloud(), code, ctx())
        g = GP.apply(g, "@age += $k", ctx(), "half", k=0.25)
        got[mode] = {k: np.array(g.read("point", k)) for k in g.attribs["point"]}
    assert GP._gpu
    for k, a in got["cpu"].items():
        assert a.dtype == got["gpu"][k].dtype
        assert np.abs(a - got["gpu"][k]).max() <= 1e-4 * max(1.0, np.abs(a).max()), k


def test_a_chain_is_one_kernel_and_the_middle_can_still_be_read(monkeypatch, vulkan):
    monkeypatch.setattr(GP, "MIN_POINTS", 100)
    monkeypatch.setenv("ORRUNFX_POINTS", "gpu")
    g0 = cloud()
    P0 = np.array(g0.P)
    before = dict(GP.STATS)
    g1 = GP.apply(g0, "@P += 1", ctx())
    g2 = GP.apply(g1, "@P *= 2", ctx())
    g3 = GP.apply(g2, "@size = @P.x", ctx())
    assert GP.STATS["kernels"] == before["kernels"]  # nothing has run
    assert g3.count("point") == 3000 and {"P", "size"} <= {i.name for i in g3.attrib_info("point")}
    assert np.allclose(g3.read("point", "size"), (P0[:, 0] + 1) * 2, atol=1e-5)
    assert np.allclose(g3.P, (P0 + 1) * 2, atol=1e-5)
    assert GP.STATS["kernels"] == before["kernels"] + 1
    assert np.allclose(g1.P, P0 + 1, atol=1e-6) and np.array_equal(g0.P, P0)
    g3.attribs["point"]["P"][0] = 5.0  # writing takes a copy, as with any shared array
    assert np.allclose(g2.P[0], (P0[0] + 1) * 2, atol=1e-5)


def test_changing_an_attribute_between_nodes_is_seen(where):
    g = GP.apply(cloud(), "@P += 1", ctx())
    P = np.array(g.P)
    g.set_attrib("point", "age", np.full(3000, 2.0))
    g.set_attrib("point", "P", P * 0)
    h = GP.apply(g, "@P += @age", ctx())
    assert np.allclose(h.P, 2.0)


@pytest.mark.parametrize("name, p", [("force_drag", {}), ("force_point", {"radius": 2.0}), ("force_point", {}), ("force_vortex", {}),
                                     ("force_vortex", {"group": "half"}), ("particle_step", {"drag": 0.3})])  # fmt: skip
def test_new_versions_do_what_the_old_ones_did(where, name, p):
    g = cloud()
    v = max(N.NODE_VERSIONS[name])
    a, b = cook(name, g, version=v - 1, **p), cook(name, g, version=v, **p)
    for k in ("P", "v", "age"):
        assert np.allclose(a.read("point", k), b.read("point", k), atol=2e-6), k


def test_kill_keeps_the_same_points(where):
    g = cloud()
    p = {"outside": True, "size": (3.0, 3.0, 3.0)}
    a, b = cook("particle_kill", g, version=1, **p), cook("particle_kill", g, version=2, **p)
    assert 0 < a.count("point") < 3000
    assert np.array_equal(a.read("point", "id"), b.read("point", "id"))
    assert np.array_equal(a._read_group("point", "half"), b._read_group("point", "half"))
    few = cook("particle_kill", g, chance=1e4)
    assert few.count("point") == 0 and "P" in few.attribs["point"]


def test_a_simulation_of_particles(where):
    g = None
    for f in range(1, 30):
        g = cook("particle_source", g, frame=f, rate=9600.0, life=0.5, life_spread=0.0)
        g = cook("force_turbulence", g, frame=f)
        g = cook("particle_step", g, frame=f)
        g = cook("particle_kill", g, frame=f)
    n = g.count("point")
    assert 4000 <= n <= 4800  # half a second of them
    ids = np.asarray(g.read("point", "id"))
    assert len(np.unique(ids)) == n and g._read_group("point", "particles").all()
    assert np.asarray(g.read("point", "age")).max() < 0.5


def test_what_does_not_fit_a_kernel_runs_anyway(where):
    g = cloud()
    g.set_attrib("point", "name", ["a"] * 3000)
    g.set_attrib("point", "big", np.full(3000, 2**40), type="int")
    out = cook("particle_kill", GP.apply(g, "@P += 1", ctx()))
    assert 0 < out.count("point") < 3000 and out.read("point", "name")[0] == "a" and out.read("point", "big")[0] == 2**40


def test_a_value_that_is_not_a_number_is_refused(where):
    g = GP.apply(cloud(), "@P = exp(@P * 0 + 80) * exp(@P * 0 + 80)", ctx()) if where == "gpu" else None
    with pytest.raises(GeometryError, match="infinite"):
        _ = g.P if g is not None else GP.apply(cloud(), "@P = exp(@P * 0 + 80) * exp(@P * 0 + 80)", ctx())


@pytest.mark.parametrize("code, says", [
    ("@v = ", "line 1"), ("x = y", "@y"), ("\n@P = foo(1)", "line 2: no function 'foo'"), ("import os", "assignments"),
    ("@P = vec(1, 2)", "@P has 3 numbers"), ("@q += 1", "no attribute @q"), ("@P = @P.__class__", "not a component"),
    ("@P = __import__('os')", "no function"), ("x = [1]", "can't be used"), ("time = 3", "can't be changed"),
    ("while 1: @P = @P", "assignments"), ("@P = 'a'", "only numbers"), ("@P += $zz", r"\$zz"), ("(" * 3000, "line 1"),
])  # fmt: skip
def test_wrong_code_says_where(code, says):
    with pytest.raises(PP.ProgramError, match=says):
        GP.apply(cloud(10), code, ctx())


def test_curl_noise_does_not_squeeze():
    p = np.random.default_rng(0).random((2000, 3)).astype(np.float32) * 5
    e = np.float32(1e-2) * np.eye(3, dtype=np.float32)
    grad = [(PP._curl1(p + e[k], 0.0, 0.0) - PP._curl1(p - e[k], 0.0, 0.0)) / 2e-2 for k in range(3)]
    assert np.abs(sum(grad[k][:, k] for k in range(3))).mean() < 0.003 * np.abs(grad[0]).mean()


@pytest.mark.parametrize("how", ["add", "multiply", "set"])
@pytest.mark.parametrize("kind", ["value", "vector", "swirl"])
def test_point_noise(kind, how):
    g = cook("point_noise", cloud(500), kind=kind, how=how, attribute="Cd" if how != "set" else "wobble")
    assert g.has_attrib("point", "Cd" if how != "set" else "wobble")


def test_point_math_and_remap():
    g = cloud(500)
    age = np.asarray(g.read("point", "age"))
    assert np.allclose(cook("point_math", g, attribute="age", value=2.0).read("point", "age"), age * 2)
    speed = cook("point_math", g, attribute="v", operation="length", result="speed").read("point", "speed")
    assert np.allclose(speed, np.linalg.norm(g.read("point", "v"), axis=1), atol=1e-5)
    r = cook("point_remap", g, first=(0, 0, 0), middle=(1, 1, 1), last=(0, 0, 2)).read("point", "Cd")
    assert np.allclose(r[:, 0], np.interp(age, [0, 0.5, 1], [0, 1, 0]), atol=1e-5)
    assert np.allclose(r[:, 2], np.interp(age, [0, 0.5, 1], [0, 1, 2]), atol=1e-5)
    assert cook("point_remap", g, result="pscale").read("point", "pscale").ndim == 1


# -- curves ------------------------------------------------------------------------------------------------
def test_circle_resampled_and_trimmed():
    c = cook("curve_shape", radius=2.0, points=400)
    r = cook("curve_resample", c, count=41)
    assert np.allclose(np.linalg.norm(np.diff(r.P, axis=0), axis=1), 2 * np.pi * 2 / 40, rtol=2e-3)
    assert np.allclose(r.read("point", "u"), np.linspace(0, 1, 41))
    t = cook("curve_trim", c, start=0.25, end=0.75)
    assert t.count("prim") == 1 and np.allclose(np.linalg.norm(t.P[0] - t.P[-1]), 4.0, rtol=1e-3)  # half of it
    assert np.linalg.norm(np.diff(t.P, axis=0), axis=1).sum() == pytest.approx(np.pi * 2, rel=1e-3)
    assert cook("curve_trim", c, end=0.0).count("point") == 0
    assert cook("curve_to_points", r).count("prim") == 0


def test_many_curves_keep_their_own_values():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 5, 0], [0, 5, 3], [0, 5, 4.0]])
    g = Geometry.from_polys(P, [[0, 1], [2, 3, 4]], closed=False)
    g.set_attrib("point", "a", [0.0, 1.0, 10.0, 13.0, 14.0])
    g.set_attrib("prim", "name", ["x", "y"])
    r = cook("curve_resample", g, by="spacing", spacing=0.5)
    assert list(np.diff(r.prim_start)) == [3, 9] and list(r.read("prim", "name")) == ["x", "y"]
    assert np.allclose(r.read("point", "a"), [0, 0.5, 1, *np.arange(10, 14.1, 0.5)])


@pytest.mark.parametrize("shape", ["circle", "spiral", "helix", "star"])
def test_tubes_have_their_radius(shape):
    c = cook("curve_shape", shape=shape, points=200)
    t = cook("curve_tube", c, radius=0.05, sides=8)
    d = np.linalg.norm(np.asarray(t.P).reshape(200, 8, 3) - np.asarray(c.P)[:, None], axis=2)
    assert np.allclose(d, 0.05, atol=1e-9)
    N_ = np.asarray(t.read("point", "N")).reshape(200, 8, 3)
    assert (N_[1:, 0] * N_[:-1, 0]).sum(1).min() > 0.5 or shape == "star"  # it doesn't flip along the way


def test_a_closed_shape_is_a_curve_too():
    sq = Geometry.from_polys([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
    r = cook("curve_resample", sq, count=9)
    assert np.allclose(r.P[0], r.P[-1]) and np.allclose(r.P[4], (1, 1, 0))


def test_lightning_strikes_from_start_to_end():
    kw = {"start": (0.0, 0.0, 3.0), "end": (1.0, 0.0, 0.0), "detail": 6, "branches": 5, "strikes": 2.0, "crawl": 0.0}
    a, b, c = (cook("lightning", frame=f, **kw) for f in (1, 2, 13))
    assert a.count("prim") == 6 and np.allclose(a.P[0], (0, 0, 3)) and np.allclose(a.P[64], (1, 0, 0))
    assert np.array_equal(a.P, b.P) and not np.allclose(a.P, c.P)  # the same bolt until the next strike
    assert set(np.asarray(a.read("point", "level"))) == {0, 1}
    ring = cook("curve_shape")
    assert cook("lightning", inputs={"path": ring}, branches=0).count("prim") == 1


def test_particles_follow_a_curve():
    line = Geometry.from_polys([[0, 0, 0], [10.0, 0, 0]], [[0, 1]], closed=False)
    g = Geometry.from_points([[1.0, 0.5, 0.0]])
    for _ in range(48):
        g = cook("particle_step", cook("force_curve", g, inputs={"curve": line}, swirl=0.0), gravity=(0.0, 0.0, 0.0))
    assert g.P[0, 0] > 4.0 and abs(g.P[0, 1]) == pytest.approx(0.1, abs=0.02)


def test_streaks_go_back_along_the_flight():
    g = Geometry.from_points([[1.0, 0, 0], [0, 0, 0]])
    g.set_attrib("point", "v", [[2.0, 0, 0], [0, 1.0, 0]])
    g.set_attrib("point", "pscale", [0.1, 0.1])
    s = cook("particle_streaks", g, length=0.25, points=3)
    assert s.count("prim") == 2 and np.allclose(s.P[:3], [[1, 0, 0], [0.75, 0, 0], [0.5, 0, 0]])
    assert s.read("point", "pscale")[2] < 0.01


# -- what the code review found (docs/plans/energy-effects.md) ----------------------------------------------------
def test_attributes_added_and_deleted_between_nodes(where):
    g = GP.apply(cloud(), "@a = @glow.x + 1", ctx())  # @glow isn't there yet: 0
    g.set_attrib("point", "glow", np.full((3000, 3), 5.0))
    h = GP.apply(g, "@b = @glow.x + @a", ctx())
    assert np.allclose(h.read("point", "b"), 6.0) and np.allclose(h.read("point", "a"), 1.0)
    k = GP.apply(h, "@age = 9", ctx())
    del k.attribs["point"]["age"]
    k = GP.apply(k, "@age += 2", ctx(), "half")
    assert np.allclose(k.read("point", "age"), 2.0 * np.asarray(k.groups["point"]["half"]))


def test_whole_numbers_are_rounded_after_every_step(where):
    g = GP.apply(cloud(), "@id = 2.5", ctx())
    g = GP.apply(g, "@id = @id + 0.4", ctx())
    g = GP.apply(g, "@id = @id - 5.5", ctx())
    assert np.array_equal(np.unique(g.read("point", "id")), [-2])  # 3, 3, then -2.5 up to -2


def test_one_kernel_that_fails_loses_nothing(monkeypatch, vulkan):
    monkeypatch.setattr(GP, "MIN_POINTS", 100)
    monkeypatch.setenv("ORRUNFX_POINTS", "gpu")
    monkeypatch.setattr(GP, "_fails", 0)
    monkeypatch.setattr(GP, "_gpu", GP._gpu or None)
    a = GP.apply(cloud(), "@P = vec(1, 2, 3)", ctx())
    dict.get(a.attribs["point"], "P")._job.run()  # on the card, not read back
    b = GP.apply(a, "@P += 1", ctx())

    def broken(*_a, **_k):
        raise RuntimeError("does not compile")

    with monkeypatch.context() as m:
        m.setattr(type(GP._gpu), "program", broken)
        assert np.allclose(b.P, (2, 3, 4))
    assert np.allclose(a.P, (1, 2, 3))
    assert GP.gpu() is not None  # and the next one goes to the card again
    monkeypatch.setattr(GP, "_fails", GP.MAX_FAILS)
    assert GP.gpu() is None


def test_no_points_yet_is_not_an_error():
    g = Geometry.from_points(np.zeros((0, 3)))
    assert GP.apply(g, "@v += @Cd.x * vec(1, 0, 0) + @colour.y", ctx()).count("point") == 0


def test_a_tube_keeps_its_width_round_any_bend():
    s = np.linspace(0, 40 * np.pi, 4000)  # a long coil: many small turns
    for P in (np.stack([np.cos(s), np.sin(s), 0.02 * s], 1), np.array([[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [1, 1, 0.0]])):
        g = Geometry.from_polys(P, np.arange(len(P))[None], closed=False)
        t = cook("curve_tube", g, radius=0.01, sides=8)
        ring = np.asarray(t.P).reshape(len(P), 8, 3) - P[:, None]
        assert np.allclose(np.linalg.norm(ring, axis=2), 0.01, atol=1e-6)


@pytest.mark.parametrize("name", ["curve_resample", "curve_trim", "curve_to_points", "curve_tube"])
def test_curve_nodes_pass_nothing_on(name):
    empty = cook("curve_trim", cook("curve_shape"), end=0.0)
    assert cook(name, empty).count("point") == 0


def test_nothing_to_strike_along_or_follow():
    empty = cook("curve_trim", cook("curve_shape"), end=0.0)
    assert cook("lightning", inputs={"path": empty}).count("point") == 0
    assert cook("force_curve", cloud(50), inputs={"curve": empty}).count("point") == 50


def test_side_bolts_count_towards_the_limit(monkeypatch):
    from orrunfx.core import path_nodes

    monkeypatch.setattr(path_nodes, "MAX_POINTS", 100)
    assert cook("lightning", detail=5, branches=3).count("point") == 33 + 3 * 9
    with pytest.raises(GeometryError, match="side bolts"):
        cook("lightning", detail=5, branches=10)


def test_sparks_that_have_all_faded_are_not_an_error():
    g = cloud(20)
    g.set_attrib("point", "age", np.full(20, 5.0))
    out = cook("glow_look", g, radius=0.01, shrink=1.0)
    assert np.allclose(out.read("point", "pscale"), 0) and np.allclose(out.read("point", "glow"), 0)


def test_a_shell_goes_round_faces_curves_and_points():
    box = N.NODE_TYPES["box_mesh"].cook(ctx(), {}, {**N.NODE_TYPES["box_mesh"].defaults, "size": (1.0, 1.0, 1.0), "center": (0.0, 0.0, 0.0)})["geometry"]
    s = cook("shell", box, distance=0.1)
    d = np.asarray(s.P)
    assert np.allclose(np.abs(d), 0.6) and (np.sign(d) == np.sign(np.asarray(s.read("point", "N")))).all()
    line = cook("curve_shape", points=65, position=(0.0, 0.0, 0.0))
    t = np.asarray(cook("shell", line, distance=0.1).P)
    assert np.allclose(np.hypot(np.hypot(t[:, 0], t[:, 1]) - 1.0, t[:, 2]), 0.1, atol=2e-3)
    g = Geometry.from_points(np.array([[0.0, 0, 0], [5.0, 0, 0], [9.0, 0, 0]]))
    for k, v in (("pscale", [0.1, 0.2, 0.3]), ("age", [0.0, 0.5, 3.0]), ("life", [1.0, 1.0, 1.0])):
        g.set_attrib("point", k, np.array(v))
    b = cook("shell", g, distance=0.1)
    P = np.asarray(b.P)
    assert np.allclose(np.linalg.norm(P[P[:, 0] < 2], axis=1), 0.2) and P[:, 0].max() < 6  # the dead one has none
    assert np.allclose(np.unique(np.asarray(b.read("point", "energy"))), (0.5, 1.0))
    both = cook("shell", Geometry.merge([box, line, g]))
    assert both.count("point") > 100 and both.prim_closed.all()
    assert cook("shell", Geometry()).count("point") == 0


def test_old_frames_leave_the_card_and_keep_their_values(monkeypatch, vulkan):
    """Past the memory limit the oldest columns move to memory; buffers used again never show what they held before."""
    monkeypatch.setattr(GP, "MIN_POINTS", 100)
    monkeypatch.setattr(GP, "_budget", lambda: 400_000)  # about three frames of these particles
    kept = {}
    for mode in ("cpu", "gpu"):
        monkeypatch.setenv("ORRUNFX_POINTS", mode)
        g, frames = None, []
        for f in range(1, 25):
            g = cook("particle_source", g, frame=f, rate=48000.0, life=0.2, life_spread=0.0)
            g = cook("particle_kill", cook("particle_step", cook("force_turbulence", g, frame=f), frame=f), frame=f)
            frames.append(g)
        kept[mode] = frames
    assert GP._gpu
    cols = [c for g in kept["gpu"] for c in dict.values(g.attribs["point"]) if isinstance(c, GP.Column)]
    on = sum(c.nbytes for c in cols if c._buf is not None)
    assert cols and on <= 400_000 + max(c.nbytes for c in cols) and any(c._buf is None for c in cols)
    for a, b in zip(kept["cpu"], kept["gpu"], strict=True):
        assert a.count("point") == b.count("point")
        for k in ("P", "v", "age", "id"):
            assert np.abs(np.asarray(a.read("point", k)) - np.asarray(b.read("point", k))).max() < 2e-3, k


def test_frames_that_cannot_move_stay_on_the_card(monkeypatch, vulkan):
    monkeypatch.setenv("ORRUNFX_POINTS", "gpu")
    gpu = GP.gpu()
    monkeypatch.setattr(GP, "_budget", lambda: 8 * 4000)
    want = [np.arange(1000, dtype=np.float32) + k for k in range(20)]
    real, calls = gpu.move_out, []

    def move_out(parts):
        calls.append(len(parts))
        if len(calls) < 3:
            raise RuntimeError("no memory")
        return real(parts)

    monkeypatch.setattr(gpu, "move_out", move_out)
    cols = []
    for a in want:
        cols.append(GP.Column.of(a))
        with GP._LOCK:
            cols[-1].buffer()
        cols[-1]._host = None  # (as if a kernel had made it)
    with GP._LOCK:
        while GP._moves:
            GP._land(wait=True)
    assert len(calls) >= 3 and any(c._buf is None for c in cols) and cols[-1]._buf is not None
    for a, c in zip(want, cols, strict=True):
        assert (c.array() == a).all()


def test_buffers_are_cut_from_chunks_and_used_again(vulkan, monkeypatch):
    monkeypatch.setenv("ORRUNFX_POINTS", "gpu")
    pool = type(GP.gpu().pool)(GP.gpu().device)
    a, b = pool.take(5000), pool.take(5000)
    assert a.chunk is b.chunk and a.offset != b.offset and a.size >= 5000
    where = (b.chunk, b.offset)
    del b
    c = pool.take(4990)
    assert (c.chunk, c.offset) == where
    monkeypatch.setattr(type(pool), "IDLE", 0)
    del a, c
    pool.take(1 << 20)
    assert not pool.free[next(iter(pool.free))]  # what lay unused was let go


def test_many_new_particles_fill_the_ball(where):
    """From MANY a step they are made by point code: the ball, the speeds, the lives and the ids are what the settings say."""
    p = {"rate": 24 * 40_000.0, "center": (1.0, 2.0, 3.0), "radius": 0.5, "velocity": (0.0, 0.0, 4.0), "spread": 1.0, "normal_speed": 0.0,
         "life": 2.0, "life_spread": 0.5, "size": 0.02}
    g = cook("particle_source", None, frame=1, **p)
    n = g.count("point")
    assert n == pytest.approx(40_000, abs=1)
    P = np.asarray(g.read("point", "P")) - (1.0, 2.0, 3.0)
    r = np.linalg.norm(P, axis=1)
    assert r.max() <= 0.5 + 1e-5 and np.abs(P.mean(0)).max() < 0.01
    assert np.mean(r < 0.25) == pytest.approx(1 / 8, abs=0.01)  # evenly through the volume
    v = np.asarray(g.read("point", "v")) - (0.0, 0.0, 4.0)
    speed = np.linalg.norm(v, axis=1)
    assert speed.max() <= 1.0 + 1e-5 and speed.mean() == pytest.approx(0.5, abs=0.01) and np.abs(v.mean(0)).max() < 0.02
    life = np.asarray(g.read("point", "life"))
    assert life.min() >= 1.5 - 1e-5 and life.max() <= 2.5 + 1e-5 and life.mean() == pytest.approx(2.0, abs=0.01)
    assert np.allclose(g.read("point", "pscale"), 0.02) and not np.asarray(g.read("point", "age")).any()
    g2 = cook("particle_source", g, frame=2, **p)
    ids = np.asarray(g2.read("point", "id"))
    assert np.array_equal(ids, np.arange(len(ids))) and int(g2.detail("next_id")) == len(ids)
    assert g2._read_group("point", "particles").all()
    new = np.asarray(g2.read("point", "P"))[n:]
    assert np.abs(new[:100] - np.asarray(g.read("point", "P"))[:100]).max() > 0.05  # another set each step
