"""FR9: posed bodies through shell maps. The rest store is traced through a posed prism-tet shell; orrunrender.shell
is the CPU reference. Checks: the tets meet face to face (one diagonal per shared quad), the identity and rigid poses
reproduce the plain field, the GPU walk matches the CPU reference on a bent finger, shading normals carry no tet
facets, the shell refuses stores it doesn't hold and folded poses, and the renderer's motion and caches follow it."""
import numpy as np
import pytest

from orrunrender.bench import scenes as S
from orrunrender.scene import Scene
from orrunrender.shell import ShellMap, prism_tets, ray_tet

HALF, R = 0.035, 0.008


@pytest.fixture(scope="module")
def finger():
    bs = S.field_capsule(HALF, R, 1.0e-3)
    v, t = S.capsule_mesh(HALF, R, segments=32, body_rings=28, cap_rings=6)
    return bs, v, t


def test_prisms_meet_face_to_face(finger):
    _bs, v, t = finger
    tets = prism_tets(t, len(v))
    faces = np.sort(np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]]),
                    axis=1)
    _u, cnt = np.unique(faces, axis=0, return_counts=True)
    # a closed sheet's shell: every face is inside (2 tets) except the two layers' triangles (1 tet each)
    assert cnt.max() == 2
    assert (cnt == 1).sum() == 2 * len(t)


def test_ray_tet_span_matches_barycentrics():
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(4, 3))
    o, d = rng.normal(size=3) * 3, rng.normal(size=3)
    ta, tb = ray_tet(o, d, Y)
    T = (Y[1:] - Y[:1]).T
    for t in np.linspace(ta, tb, 7)[1:-1] if ta < tb else []:
        w = np.linalg.solve(T, o + d * t - Y[0])
        assert min(1 - w.sum(), *w) > -1e-9


def test_auto_thickness_keeps_neighbours_apart():
    """Two fingers side by side, 4 mm apart: their shells stay under half the gap, so no rest point is in both."""
    v1, t1 = S.capsule_mesh(HALF, R, segments=24, body_rings=16, cap_rings=4)
    v2 = v1 + [0.0, 2 * R + 0.004, 0.0]
    v = np.concatenate([v1, v2])
    t = np.concatenate([t1, t1 + len(v1)])
    sh = ShellMap.build(v, t, inner=0.003, outer=0.003)
    fv = sh.rest  # the shell's (subdivided) sheet
    facing = (sh.rest_normals[:, 1] > 0.97) & (fv[:, 1] < R + 0.001) & (np.abs(fv[:, 0]) < HALF - 0.005)
    # under half of the free distance (4 mm straight across; a little more from the subdivided sheet, which sits inside the round, and at a slant)
    assert facing.sum() > 20 and sh.h_out[facing].max() <= 0.45 * 0.005
    assert sh.h_out[~facing].max() == pytest.approx(0.003)
    rng = np.random.default_rng(1)
    P = rng.uniform([-0.04, -0.01, -0.01], [0.04, 0.03, 0.01], (20000, 3))
    sh.locate(P, sh.rest_shell)
    assert sh.holders.max() == 1  # no rest point strictly inside two tets


def test_scene_save_load_keeps_the_shell(tmp_path, finger):
    bs, v, t = finger
    sh = ShellMap.build(v, t, inner=0.003, outer=0.003, name="f")
    sh.pose(S.bend(v, 30.0, 0.01))
    sc = Scene()
    m = sc.add_material((0.5, 0.5, 0.5))
    sc.add_field("finger", bs, m, shell=sh)
    sc.save(tmp_path / "s")
    back = Scene.load(tmp_path / "s")
    s2 = back.fields[0].shell
    assert s2 is not None and s2.name == "f"
    np.testing.assert_allclose(s2.posed_shell, sh.posed_shell)
    np.testing.assert_array_equal(s2.tets, sh.tets)


# -- C3 dynamic wrinkles ----------------------------------------------------------------------------------------------
def _squashed_ball():
    """The FR6 recipe ball (mm units) carried by a shell over a sphere sheet, posed squashed along x near its -y pole
    (compressed there, stretched across)."""
    from orrunrender.scene import uv_sphere
    from test_field_film import _recipe_ball

    bs, _, _ = _recipe_ball()
    v, t = uv_sphere((0, 0, 0), 4.0, rings=24, segments=48)
    sh = ShellMap.build(v, t, inner=1.5, outer=0.9, subdivide=0)  # room for creases 3x deeper
    w = np.exp(-((v[:, 1] + 4.0) / 2.5) ** 2)  # 1 at the -y pole, fading over ~2.5 mm
    posed = v * np.stack([1.0 - 0.3 * w, 1.0 + 0.05 * w, 1.0 + 0.12 * w], 1)
    return bs, sh, posed


def test_stretch_and_wrinkle_gains_follow_the_pose():
    bs, sh, posed = _squashed_ball()
    assert np.allclose(sh.stretch(), 1.0) and np.allclose(sh.wrinkle_gains(), 1.0)  # at rest: nothing changes
    sh.pose(posed)
    st, g = sh.stretch(), sh.wrinkle_gains()
    pole = np.argmin(sh.rest[:, 1])
    assert st[pole, 0] == pytest.approx(0.7, abs=0.03) and st[pole, 1] == pytest.approx(1.12, abs=0.03)
    assert g[pole, 0] > 1.5 and g[pole, 1] > 1.2  # compression deepens the creases and furrows
    far = sh.rest[:, 1] > 3.0
    assert np.allclose(g[far], 1.0, atol=5e-3)
    # corner gains: shared corners agree, so the trilinear read is continuous across bricks
    cg = sh.corner_gains(bs)
    from orrunrender import recipe as R

    lv = bs.levels[0]
    k = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
    j = lv.find(lv.coord + np.array([1, 0, 0]))
    ok = np.nonzero(j >= 0)[0]
    right, left = [i for i in range(8) if k[i, 0] == 1], [i for i in range(8) if k[i, 0] == 0]
    assert np.allclose(cg[ok][:, right], cg[j[ok]][:, left])
    p = sh.rest[pole] * 0.999
    assert R.gain_at(bs, cg, p[None])[0, 0] == pytest.approx(g[pole, 0], rel=0.1)  # 2 mm bricks smooth the peak a little
    H, L = R.bounds(bs, mm_unit=1.0)
    Hg, Lg = R.gained_bounds(bs, H, L, cg, mm_unit=1.0)
    assert (Hg >= H).all() and (Lg >= L).all() and Hg.max() > 1.4 * H.max()


def test_layers_thin_where_a_tight_bend_would_fold_them(finger):
    """C3: a 90 degree bend over 12 mm with 4 mm layers folds the full layers' tets; the pose thins those layers
    (smoothly, never below MIN_LAYER) until none turns inside out. A rest pose keeps
    the full layers, and the rest shell's prisms are never twisted."""
    from orrunrender.shell import MIN_LAYER, tet_maps

    bs, v, t = finger
    sh = ShellMap.build(v, t, inner=0.004, outer=0.004)
    X = sh.rest_shell[sh.tets]
    vol = np.einsum("ni,ni->n", np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), X[:, 3] - X[:, 0])
    assert (np.sign(vol).reshape(-1, 3) == np.sign(vol).reshape(-1, 3)[:, :1]).all()
    sh.pose(v)
    assert sh.keep_in is None and sh.keep_out is None
    sh.pose(S.bend(v, 90.0, 0.012))
    _A, _b, det = tet_maps(sh.layers(sh.posed, sh.posed_normals)[sh.tets], sh.rest_shell[sh.tets])
    assert (det <= 0).sum() > 10  # the full layers would fold
    assert sh.check()["inverted"] == 0
    assert sh.keep_in.min() >= MIN_LAYER and (sh.keep_in < 1).any() and (sh.keep_in == 1).mean() > 0.5
    # the sheet is a layer of the shell: points on the rest sheet land on the posed sheet
    rng = np.random.default_rng(3)
    f = rng.integers(0, len(sh.tris), 2000)
    w = rng.dirichlet(np.ones(3), 2000)
    on = sh.to_posed(np.einsum("nk,nki->ni", w, sh.rest[sh.tris[f]]))
    want = np.einsum("nk,nki->ni", w, sh.posed[sh.tris[f]])
    edge = np.linalg.norm(sh.rest[sh.tris[:, 1]] - sh.rest[sh.tris[:, 0]], axis=1).mean()
    assert np.linalg.norm(on - want, axis=1).max() < 1e-9 * edge


def test_loop_step_keeps_odd_spots_in_place():
    """Weights add up to one everywhere, also where three faces share an edge or two openings meet at a point."""
    from orrunrender.shell import loop_subdivide

    fin = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]])  # three faces on one edge
    bow = np.array([[0, 1, 2], [0, 3, 4]])  # two faces that meet in point 0 only
    for t, n in ((fin, 5), (bow, 5)):
        _t, S = loop_subdivide(t, n)
        at = np.random.default_rng(0).normal(size=(n, 3))
        assert np.allclose(S @ np.ones((n, 1)), 1.0)
        if t is bow:
            assert np.allclose((S @ at)[0], at[0])
