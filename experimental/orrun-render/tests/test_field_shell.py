"""FR9: posed bodies through shell maps. The rest store is traced through a posed prism-tet shell; orrunrender.shell
is the CPU reference. Checks: the tets meet face to face (one diagonal per shared quad), the identity and rigid poses
reproduce the plain field, the GPU walk matches the CPU reference on a bent finger, shading normals carry no tet
facets, the shell refuses stores it doesn't hold and folded poses, and the renderer's motion and caches follow it."""
import numpy as np
import pytest

from orrunrender import Renderer
from orrunrender import field_gpu as G
from orrunrender.bench import scenes as S
from orrunrender.field import intersect
from orrunrender.scene import FieldInstance, Scene
from orrunrender.shell import ShellMap, prism_tets, ray_tet

HALF, R = 0.035, 0.008


@pytest.fixture(scope="module")
def finger():
    bs = S.field_capsule(HALF, R, 1.0e-3)
    v, t = S.capsule_mesh(HALF, R, segments=32, body_rings=28, cap_rings=6)
    return bs, v, t


def _rays(n=240, seed=3, spread=(0.03, 0.006)):
    rng = np.random.default_rng(seed)
    tgt = np.stack([rng.uniform(-spread[0], spread[0], n), np.zeros(n), rng.uniform(-spread[1], spread[1], n)], 1)
    o = np.tile([0.004, -0.06, 0.03], (n, 1)) + rng.normal(0, 1e-4, (n, 3))
    d = tgt - o
    return o, d / np.linalg.norm(d, axis=1, keepdims=True)


def _ang(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1.0, 1.0)))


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


def test_identity_and_rigid_poses_are_the_plain_field(finger, device):
    bs, v, t = finger
    sh = ShellMap.build(v, t, inner=0.003, outer=0.003)
    o, d = _rays()
    plain = G.trace_full(G.FieldUpload([FieldInstance("p", bs, np.eye(4)[:3])], device, smooth=False), o, d,
                         device=device)
    up = G.FieldUpload([FieldInstance("s", bs, np.eye(4)[:3], shell=sh)], device, smooth=False)
    shl = G.trace_full(up, o, d, device=device)
    hit = np.isfinite(plain["t"])
    assert hit.sum() > 150 and (np.isfinite(shl["t"]) == hit).all()
    assert np.abs(shl["t"] - plain["t"])[hit].max() < 1e-3 * 1e-3  # a thousandth of the 1 mm cell
    assert _ang(shl["ng"], plain["ng"])[hit].max() < 0.05
    assert (shl["tet"][hit] >= 0).all() and (plain["tet"] == -1).all()
    # rigid: turn and move the sheet; the rays meet the rest store moved the same way
    a = 0.6
    Rm = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    T = np.array([0.004, 0.002, -0.003])
    sh.pose(v @ Rm.T + T)
    up.set_shell(0)
    rig = G.trace_full(up, o, d, device=device)
    ref = intersect(bs, (o - T) @ Rm, d @ Rm)
    hit = np.isfinite(ref.t)
    assert hit.sum() > 100 and (np.isfinite(rig["t"]) == hit).all()
    assert np.abs(rig["t"] - ref.t)[hit].max() < 1e-6
    assert _ang(rig["ng"], ref.normal @ Rm.T)[hit].max() < 0.05
    np.testing.assert_allclose(up.tree.tet_s.numpy(), 1.0, atol=1e-5)  # rigid: no footprint change


def test_gpu_matches_cpu_reference_on_a_bent_finger(finger, device):
    bs, v, t = finger
    sh = ShellMap.build(v, t, inner=0.003, outer=0.003)
    sh.pose(S.bend(v, 50.0, 0.012))
    assert sh.check()["folded"] == 0
    o, d = _rays(160)
    up = G.FieldUpload([FieldInstance("s", bs, np.eye(4)[:3], shell=sh)], device, smooth=False)
    g = G.trace_full(up, o, d, device=device)
    c = sh.trace([(bs, np.eye(4)[:3])], o, d)
    hit = np.isfinite(c["t"])
    assert hit.sum() > 80 and (np.isfinite(g["t"]) == hit).all()
    assert np.abs(g["t"] - c["t"])[hit].max() < 2e-6  # float32 vs float64, 2 um at 6 cm
    assert _ang(g["ng"], c["ng"])[hit].max() < 0.1
    assert _ang(g["n"], c["n"])[hit].max() < 0.1  # the blended (shading) normal
    # the hit lies on the shell-mapped rest surface: its rest point is on the store's zero
    assert np.abs(bs.sample(c["rest"][hit])).max() < 0.02 * 1e-3


def test_no_tet_facets_in_shading(finger, device):
    """Along a scanline across the bent joint, the shading normal (the rest normal through the blended vertex maps)
    turns no faster where the ray's tet changes than inside a tet; the same rest normal through each hit tet's own
    map (what shading would see without the blend) jumps there."""
    bs, v, t = finger
    sh = ShellMap.build(v, t, inner=0.003, outer=0.003)
    sh.pose(S.bend(v, 50.0, 0.012))
    up = G.FieldUpload([FieldInstance("s", bs, np.eye(4)[:3], shell=sh)], device)
    xs = np.linspace(-0.014, 0.004, 3000)  # across the joint (blended over |x| < 12 mm), 6 um apart
    o = np.stack([xs, np.full_like(xs, -0.05), np.full_like(xs, 0.0021)], 1)
    d = np.tile([0.0, 1.0, 0.0], (len(xs), 1))
    g = G.trace_full(up, o, d, device=device)
    assert np.isfinite(g["t"]).all()
    tet = g["tet"]
    x = o + d * g["t"][:, None]
    # per hit: blended map (as the GPU blends it) and the tet's own; the rest normal both came from
    VA = sh.vertex_maps()
    ps = sh.posed_shell
    Y = ps[sh.tets[tet]]
    w = np.linalg.solve(np.swapaxes(Y[:, 1:] - Y[:, :1], 1, 2), (x - Y[:, 0])[..., None])[..., 0]
    beta = np.concatenate([1 - w.sum(1, keepdims=True), w], 1)
    Ab = np.einsum("nk,nkij->nij", beta, VA[sh.tets[tet]])
    At = up.tree.tet_a.numpy().astype(np.float64)[tet]
    n_rest = np.linalg.solve(np.swapaxes(Ab, 1, 2), g["n"][..., None])[..., 0]
    n_tet = np.einsum("nji,nj->ni", At, n_rest)
    n_tet /= np.linalg.norm(n_tet, axis=1, keepdims=True)
    change = tet[1:] != tet[:-1]
    assert change.sum() > 20
    step_n = _ang(g["n"][1:], g["n"][:-1])
    step_t = _ang(n_tet[1:], n_tet[:-1])
    assert step_t[change].max() > 5 * np.percentile(step_t[~change], 99)  # facets the test can see
    assert step_n[change].max() < 2 * np.percentile(step_n[~change], 99) + 0.01


def test_footprint_scale_follows_stretch(finger, device):
    bs, v, t = finger
    sh = ShellMap.build(v, t, inner=0.003, outer=0.003)
    sh.pose(v * np.array([1.2, 1.0, 1.0]))  # stretched 20% along the finger
    up = G.FieldUpload([FieldInstance("s", bs, np.eye(4)[:3], shell=sh)], device)
    s = up.tree.tet_s.numpy()
    _A, _b, det = sh.maps()
    np.testing.assert_allclose(s, np.cbrt(det), rtol=1e-5)
    assert np.median(s) < 0.95  # rest units per world unit: below 1 where the skin stretches


def test_shell_refuses_what_it_does_not_hold_and_folds(finger, device):
    bs, v, t = finger
    thin = ShellMap(v, t, 2e-5, 2e-5)  # far thinner than the mesh's sagitta: the store's surface lies outside
    with pytest.raises(ValueError, match="doesn't hold"):
        G.FieldUpload([FieldInstance("s", bs, np.eye(4)[:3], shell=thin)], device)
    sh = ShellMap.build(v, t, inner=0.003, outer=0.003)
    up = G.FieldUpload([FieldInstance("s", bs, np.eye(4)[:3], shell=sh)], device)
    flat = v.copy()
    flat[:, 1] = 0.0  # squashed flat: every prism folds
    sh.pose(flat)
    with pytest.raises(ValueError, match="folded"):
        up.set_shell(0)
    with pytest.raises(ValueError, match="shell"):
        up.set_matrix(0, np.eye(4)[:3])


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


def test_renderer_poses_the_body_and_carries_motion(device):
    """A rendered bent finger: pose_shell moves it (the image changes), the G-buffer marks its pixels as moving
    point by point, and their previous positions are where the same rest points were before the pose."""
    sc, sh, v = S.posed_finger(width=48, height=32, angle=20.0, cell=1.0e-3, skin=False, max_bounces=2)
    r = Renderer(sc, device=device, cache=True)  # the cache turns the G-buffer on; its field sites follow the shell
    before = r.render(4, seed=1).copy()
    old_shell = sh.posed_shell
    r.pose_shell(0, S.bend(v, 45.0, 0.01))
    after = r.render(4, seed=1)
    assert np.abs(after - before).mean() > 1e-3
    ins = r.gbuf.ins.numpy()
    moving = ins == G.SHELL_PIX
    assert moving.sum() > 50
    pos = r.gbuf.pos.numpy()[moving].astype(np.float64)
    prv = r.gbuf.prv.numpy()[moving].astype(np.float64)
    rest = sh.to_rest(pos)
    ok = np.isfinite(rest).all(1)
    tid, bary = sh.locate(rest[ok], sh.rest_shell)
    want = np.einsum("nk,nki->ni", bary, old_shell[sh.tets[tid]])
    assert np.abs(prv[ok] - want).max() < 2e-5
    # a refused (folded) pose leaves the shell as drawn: no motion from a pose never rendered, nothing to save
    drawn = sh.posed.copy()
    flat = v.copy()
    flat[:, 1] = 0.0  # squashed flat: every prism folds
    with pytest.raises(ValueError, match="folded"):
        r.pose_shell(0, flat)
    assert np.array_equal(sh.posed, drawn)
    # a still body has no motion: prev = now reuses the posed shell (same normals)
    assert np.array_equal(sh.shell_at(sh.posed), sh.posed_shell)
    with pytest.raises(ValueError, match="subdivided"):
        sh.pose(v, np.ones_like(v))


def test_cached_render_of_a_rigid_pose_matches_the_moved_store(device):
    """The cache is glued to the rest bricks; its update rays start from sites the shell carries into the posed
    world. A rigid pose through the shell must render like the store simply moved there (same light, same cache)."""
    a = 0.5
    M = np.array([[np.cos(a), -np.sin(a), 0, 0.01], [np.sin(a), np.cos(a), 0, 0.004], [0, 0, 1, 0.002]])

    def scene(shelled):
        sc, sh, v = S.posed_finger(width=32, height=24, angle=0.0, cell=1.0e-3, skin=False, max_bounces=3)
        grey = sc.add_material((0.3, 0.3, 0.3))
        floor = np.array([[-1, -1, -0.012], [1, -1, -0.012], [1, 1, -0.012], [-1, 1, -0.012]], float)
        sc.add_mesh("floor", floor, np.array([[0, 1, 2], [0, 2, 3]]), grey)
        if shelled:
            sh.pose(v @ M[:, :3].T + M[:, 3])
        else:
            sc.fields[0].shell = None
            sc.fields[0].matrix = M.copy()
        return sc

    imgs = []
    for shelled in (False, True):
        r = Renderer(scene(shelled), device=device, cache=True)
        imgs.append(r.render(48, seed=4).astype(np.float64))
    diff = np.abs(imgs[1] - imgs[0]).mean() / imgs[0].mean()
    assert diff < 0.03, diff
