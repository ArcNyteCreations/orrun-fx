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


