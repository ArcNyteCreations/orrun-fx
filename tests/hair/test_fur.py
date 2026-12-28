"""Hair H8: film-density fur made from guides every frame (docs/HAIR.md, "H8")."""

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.hair import Strands
from orrunfx.hair.field import GroomField, MeshSurface, _unit
from orrunfx.hair.fur import Camera, FurMaker, FurParams, _rot_matrix, _rotate, bind_fur
from orrunfx.hair.gate import icosphere
from orrunfx.hair.grow import grow, scatter_roots
from orrunfx.hair.kinds import kind


@pytest.fixture(scope="module")
def ball():
    V, F = icosphere(0.1, 3)
    field = GroomField(MeshSurface(V, F), flow=(0.0, 0.0, -1.0), flow2=(1.0, 0.0, 0.0))
    guides = grow(scatter_roots(V, F, 300, seed=1), field, kind("fur"), length=0.02, seed=0)
    return V, F, guides


def test_rotation_matrix_is_the_smallest_rotation():
    rng = np.random.default_rng(0)
    a, b, v = _unit(rng.normal(size=(50, 3))), _unit(rng.normal(size=(50, 3))), rng.normal(size=(50, 3))
    M = _rot_matrix(a, b)
    assert np.allclose(np.einsum("rij,rj->ri", M, a), b, atol=1e-9)
    assert np.allclose(np.einsum("rij,rj->ri", M, v), _rotate(a, b, v), atol=1e-9)
    assert np.allclose(np.linalg.det(M), 1.0)


def test_fur_follows_its_guides_and_stays_out(ball):
    V, F, guides = ball
    b = bind_fur(V, F, guides, count=5000, seed=2)
    assert np.allclose(b.weights.sum(1), 1.0, atol=1e-6) and b.nbytes / len(b) <= 96
    fr = FurMaker(b, F, FurParams(clump=0.0), device="numpy").make(V, guides.grid())
    assert fr.points.shape == (5000, guides.uniform(), 3) and np.isfinite(fr.points).all()
    r = np.linalg.norm(fr.points[:, 1:].astype(np.float64), axis=2)
    assert r.min() > 0.1 - 1e-4  # outside the ball (its mesh is a little inside the sphere)
    g = guides.grid()
    nd = _unit(g[fr.nearest, -1] - g[fr.nearest, 0])
    d = _unit(fr.points[:, -1] - fr.points[:, 0])
    assert np.mean(np.sum(nd * d, 1)) > 0.9  # points the way its nearest guide does
    st = fr.to_strands(b, guides)
    assert len(st) == 5000 and "melanin" not in st.prim_extra or len(st.prim_extra["melanin"]) == 5000


def test_fur_moves_exactly_with_a_rigid_motion(ball):
    V, F, guides = ball
    b = bind_fur(V, F, guides, count=2000, seed=3)
    mk = FurMaker(b, F, FurParams(clump=0.4, frizz=0.001), device="numpy")
    a = mk.make(V, guides.grid())
    th = 1.1
    R = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    t = np.array([5.0, -2.0, 1.0])
    c = mk.make(V @ R.T + t, guides.grid().astype(np.float64) @ R.T + t)
    assert np.abs(c.points - (a.points.astype(np.float64) @ R.T + t)).max() < 2e-6


def test_fur_does_not_blend_across_a_parting():
    V, F = icosphere(0.1, 3)
    st = grow(scatter_roots(V, F, 400, seed=1), GroomField(MeshSurface(V, F), flow=(0, 0, -1), flow2=(1, 0, 0)),
              kind("fur"), length=0.02, seed=0)
    g = st.grid().copy()
    root = g[:, :1]
    side = np.sign(root[:, 0, 0])[:, None, None]  # comb the two halves (x < 0, x > 0) apart
    nrm = _unit(root[:, 0])
    out = _unit(np.cross(nrm, [0.0, 0.0, 1.0])) * side[:, 0]
    s = np.linspace(0, 0.02, g.shape[1])[None, :, None]
    g = root + s * _unit(0.4 * nrm[:, None] + out[:, None])
    st.points = g.reshape(-1, 3).astype(np.float32)
    b = bind_fur(V, F, st, count=4000, seed=1)
    fr = FurMaker(b, F, FurParams(clump=0.0), device="numpy").make(V, g)
    tip = np.linalg.norm(fr.points[:, -1] - fr.points[:, 0], axis=1)
    assert tip.min() > 0.6 * 0.02  # no fibre averaged two opposite guides down to a stub


def test_level_of_detail_keeps_coverage_nests_and_respects_the_budget(ball):
    V, F, guides = ball
    b = bind_fur(V, F, guides, count=20_000, seed=4)
    mk = FurMaker(b, F, device="numpy")
    full = mk.make(V, guides.grid())

    def area(fr):
        return float((np.linalg.norm(np.diff(fr.points, axis=1), axis=2) * fr.width[:, 1:]).sum())

    near = mk.make(V, guides.grid(), Camera(eye=(0, -1.0, 0), focal_px=1500))
    far = mk.make(V, guides.grid(), Camera(eye=(0, -10.0, 0), focal_px=1500))
    assert len(far) < len(near) <= len(full)
    assert np.isin(far.fibre, near.fibre).all()
    assert area(far) == pytest.approx(area(full), rel=0.15)
    bud = mk.make(V, guides.grid(), Camera(eye=(0, -1.0, 0), focal_px=1500, budget=3000))
    assert len(bud) <= 3000 * 1.08
    window = np.diag([1 / 0.05, 1 / 0.05, 1.0, 1.0])  # orthographic, 10 cm wide: the middle of the ball
    inside = mk.make(V, guides.grid(), Camera(eye=(0, -1.0, 0), focal_px=1500, view_proj=window, margin=0.0))
    assert 0 < len(inside) < 0.7 * len(full)
    assert np.abs(inside.points[:, 0, :2]).max() <= 0.05 + 1e-6


def test_slang_kernels_match_numpy(ball, monkeypatch):
    monkeypatch.setenv("ORRUNFX_HAIR_GPU", "1")
    from orrunfx.hair.fur import _device

    if _device(None) is None:
        pytest.skip("no Vulkan device (not even lavapipe)")
    V, F, guides = ball
    b = bind_fur(V, F, guides, count=3000, seed=5)
    prm = FurParams(clump=0.3, frizz=0.002)
    cam = Camera(eye=(0, -0.6, 0), focal_px=800, budget=1500)
    a = FurMaker(b, F, prm, device="numpy").make(V, guides.grid(), cam)
    mk = FurMaker(b, F, prm, device="gpu")
    w = mk.make(V, guides.grid(), cam)
    assert np.array_equal(a.fibre, w.fibre) and np.array_equal(a.nearest, w.nearest)
    assert np.abs(a.points - w.points).max() < 1e-5 and np.allclose(a.width, w.width, rtol=1e-5)
    w2 = mk.make(V * 1.01, guides.grid() * 1.01)  # next frame, no camera: buffers reused, outputs grow
    a2 = FurMaker(b, F, prm, device="numpy").make(V * 1.01, guides.grid() * 1.01)
    assert np.array_equal(a2.fibre, w2.fibre) and np.abs(a2.points - w2.points).max() < 1e-5


# -- in the graph and the shot ---------------------------------------------------------------------------------
def _fur_graph(count=40_000, shown=5000):
    e = Engine()
    e.create_node("sphere_mesh", "head", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": 200, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "fur", "length": 0.02, "melanin": 0.6})
    e.create_node("hair_fur", "coat", {"count": count, "shown": shown})
    for a in [("head", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("head", "geometry", "groom", "skin"), ("groom", "fibres", "coat", "guides"),
              ("head", "geometry", "coat", "skin")]:
        e.connect(*a)
    return e


def test_fur_node_shows_an_even_pick_and_exports_every_fibre(tmp_path):
    e = _fur_graph()
    st = Strands.from_geometry(e.geometry("coat"))
    assert 4000 <= len(st) <= 5400  # the shown fibres, widened
    assert st.width.max() > 2 * kind("fur").radius_root
    assert np.allclose(st.prim_extra["melanin"], 0.6)
    res = e.export_hair("coat", str(tmp_path / "coat.usda"))
    assert res["curves"] == 40_000


def test_fur_node_refuses_guides_from_another_skin():
    from orrunfx.core.commands import CommandError

    e = _fur_graph()
    e.create_node("sphere_mesh", "other", {"radius": 0.2, "rows": 8, "columns": 8})
    e.connect("other", "geometry", "coat", "skin")
    with pytest.raises(CommandError, match="not grown on this skin"):
        e.geometry("coat")


@pytest.mark.usefixtures("vulkan")
def test_hair_object_fur_follows_the_simulated_guides():
    from orrunfx.app.worker import snapshot
    from orrunfx.core.nodegraph import Graph

    e = _fur_graph()
    e.create_node("hair_object", "pelt", {"fur": 30_000, "wind": [4.0, 0.0, 0.0]})
    e.connect("groom", "fibres", "pelt", "fibres")
    e.connect("head", "geometry", "pelt", "body")
    e._edit("hair solver", lambda g: e._ensure_solver(g, "hair"))
    e.connect("pelt", "objects", Graph(e.scene.graph).solver_node("hair"), "objects")
    e.step(3)
    h = e.sim.solvers["hair"]
    fr = h.fur("pelt", shown=None)
    assert len(fr) == 30_000
    g = h.points("pelt")
    assert np.linalg.norm(fr.points[:, 0] - g[fr.nearest, 0], axis=1).max() < 0.05  # roots sit among their guides
    rest = h._fur["pelt"].make(h._grooms["pelt"][2][0], h._grooms["pelt"][0].grid())
    assert np.mean(fr.points[:, -1, 0] - rest.points[:, -1, 0]) > 1e-4  # the wind blew the coat along +x
    seg, rgb = snapshot(e).hair["pelt"]
    n = g.shape[1]
    assert len(seg) == 2 * (n - 1) * len(rgb) // (n - 1) and len(rgb) <= 30_000 * (n - 1)


# -- the gate ----------------------------------------------------------------------------------------------
def test_fur_gate_small():
    from orrunfx.hair import fur_gate

    res = fur_gate.run(fibres=50_000, guides_n=5000, device="numpy")
    for name, ok in res["checks"].items():
        if name != "frame":  # speed is reported by the gate, not asserted in unit tests
            assert ok, (name, res)


@pytest.mark.gpu
def test_fur_gate_two_million_on_gpu():
    from orrunfx_testing import check_speed

    from orrunfx.hair import fur_gate

    res = fur_gate.run(fibres=2_000_000)
    assert res["device"] == "gpu"
    for name, ok in res["checks"].items():
        if name != "frame":
            assert ok, (name, res)
    check_speed(res["checks"]["frame"], f"2M fur fibres made in {res['frame_s'] * 1000:.1f} ms per frame (limit 50 ms)")
