"""FR8 strands: round-cone hits against brute force, the tessellation bound, the hair tool's USD curves, rays
that leave a fibre, the renderer's strand hits (same picture as the old hair capsules on straight fibres), scene
save/load, object ids, and vellus hair on a field at finger macro."""

from pathlib import Path

import numpy as np
import pytest

from orrunrender import strands as ST
from orrunrender.bench import scenes as S
from orrunrender.scene import Camera, Scene

DATA = Path(__file__).parent / "data"


def test_tessellation_stays_within_its_bound():
    st = ST.read_hair_usda(DATA / "hair_small.usda")
    pc = ST.tessellate(st, tol=0.01)
    assert ST.curve_error(st, pc) <= 0.0105
    assert ST.curve_error(st, ST.tessellate(st)) <= ST.TOL * 1.05
    off = st.offsets  # pieces run root to tip and join exactly, through every control point
    for s in (0, 17, 59):
        sel = pc.curve == s
        assert np.allclose(pc.pa[sel][1:], pc.pb[sel][:-1])
        assert np.allclose(pc.pa[sel][0], st.points[off[s]]) and np.allclose(pc.pb[sel][-1], st.points[off[s + 1] - 1])
        assert pc.ra[sel][0] == pytest.approx(0.5 * st.widths[off[s]])
    straight = S.strand_curves([np.array([[0, 0, 0], [0, 0, 1.0], [0, 1, 1.0]])], 0.01)
    assert len(ST.tessellate(straight)) == 2  # linear strands are their segments


def test_hair_tool_usd_is_read():
    st = ST.read_hair_usda(DATA / "hair_small.usda")
    assert len(st) == 60 and st.basis == "catmull_rom"  # the 2 feathers are ribbons, not strands
    assert st.widths[0] == pytest.approx(120e-6) and st.widths[8] == pytest.approx(60e-6)  # diameters
    assert np.allclose(st.hair[:30, 0], 0.3) and np.allclose(st.hair[30:, 0], 0.7)
    assert np.allclose(st.hair[:, 1], 0.4)
    bad = DATA.parent / "test_strands.py"
    with pytest.raises(ValueError):
        ST.read_hair_usda(bad)


def test_strands_validate():
    with pytest.raises(ValueError):
        ST.Strands(np.zeros((3, 3)), [3, 1], [0.1, 0.1, 0.1])  # a one-point curve
    with pytest.raises(ValueError):
        ST.Strands(np.zeros((2, 3)), [2], [0.1, -0.1])
    with pytest.raises(ValueError):
        ST.Strands(np.zeros((2, 3)), [2], [0.1], hair=[2.0, 0, 0.3, 0.3, 2])
    with pytest.raises(ValueError):
        ST.Strands(np.zeros((2, 3)), [2], [0.1], hair=[np.nan, 0, 0.3, 0.3, 2])


def test_usd_curves_other_than_the_hair_tools_are_refused_or_read(tmp_path):
    text = (DATA / "hair_small.usda").read_text()
    (tmp_path / "np.usda").write_text(text.replace('uniform token wrap = "pinned"', ""))
    with pytest.raises(ValueError, match="wrap"):
        ST.read_hair_usda(tmp_path / "np.usda")
    lin = text.replace('uniform token type = "cubic"', 'uniform token type = "linear"').replace(
        'uniform token basis = "catmullRom"', "")
    (tmp_path / "lin.usda").write_text(lin)
    assert ST.read_hair_usda(tmp_path / "lin.usda").basis == "linear"


def test_old_hair_splat_scenes_become_strands(tmp_path):
    """A scene saved with hair splats (before FR8: capsule rows in g_hair, NaN for other splats) loads with each
    capsule as a straight two-point strand and the other splats kept."""
    from orrunrender.scene import Gaussians

    s = Scene(camera=Camera())
    s.add_material()
    s.add_gaussians(Gaussians([[0, 0, 1.0], [5, 5, 5]], [[0.5, 0.02, 0.02], [0.1, 0.1, 0.0]],
                              [[1, 0, 0, 0], [1, 0, 0, 0]], [1.0, 1.0], [[0.5] * 3] * 2))
    s.save(tmp_path / "s")
    z = dict(np.load(tmp_path / "s.npz"))
    z["g_hair"] = np.array([[0.4, 0.2, 0.3, 0.3, 2.0], [np.nan] * 5])
    np.savez(tmp_path / "s.npz", **z)
    back = Scene.load(tmp_path / "s")
    assert len(back.gaussians) == 1 and np.allclose(back.gaussians.positions, [[5, 5, 5]])
    st = back.strands[0]
    assert st.basis == "linear" and np.allclose(st.points, [[-0.5, 0, 1], [0.5, 0, 1]])
    assert np.allclose(st.widths, 0.04) and np.allclose(st.hair[0], [0.4, 0.2, 0.3, 0.3, 2.0])


def test_vellus_grows_on_the_field_and_above_it():
    bricks = S.field_sphere((0, 0, 0), 8e-3, 0.25e-3)
    st = ST.vellus(bricks, 300, seed=1)
    assert len(st) == 300
    off = st.offsets
    roots = st.points[off[:-1]]
    tips = st.points[off[1:] - 1]
    assert np.abs(np.linalg.norm(roots, axis=1) - 8e-3).max() < 2e-5  # on the skin (half a root radius in)
    lift = np.linalg.norm(st.points, axis=1) - 8e-3
    assert lift[np.setdiff1d(np.arange(len(st.points)), off[:-1])].min() > 0.0  # never under it
    length = np.linalg.norm(tips - roots, axis=1)
    assert 0.4e-3 < length.min() and length.max() < 1.9e-3
    assert st.widths.max() <= 2 * 9e-6 + 1e-12 and st.widths.min() >= 2 * 3e-6 - 1e-12


def test_vellus_at_given_roots_with_a_flow_each():
    """Hairs at chosen roots (a scan's hair-cover samples): one a root, on the skin, each lying along its own flow."""
    bricks = S.field_sphere((0, 0, 0), 8e-3, 0.25e-3)
    rng = np.random.default_rng(0)
    d = rng.normal(size=(50, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    near = d * (8e-3 + rng.uniform(-1e-4, 1e-4, (50, 1)))  # near the skin, not on it
    flow = np.where(d[:, :1] > 0, [[0.0, 0.0, 1.0]], [[0.0, 0.0, -1.0]])
    st = ST.vellus(bricks, 0, seed=2, roots=near, flow=flow, length=(4e-3, 5e-3), lift_deg=10.0)
    assert len(st) == 50
    off = st.offsets
    roots = st.points[off[:-1]]
    assert np.abs(np.linalg.norm(roots, axis=1) - 8e-3).max() < 2e-5
    assert np.linalg.norm(roots / 8e-3 - d, axis=1).max() < 0.02  # at its own root
    run = st.points[off[1:] - 1] - roots
    up = d[:, 0] > 0
    pole = np.abs(d[:, 2]) < 0.9  # the flow is defined off the poles
    assert (run[up & pole, 2] > 0).all() and (run[~up & pole, 2] < 0).all()


