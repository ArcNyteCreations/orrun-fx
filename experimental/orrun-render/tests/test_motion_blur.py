"""Motion blur in film mode (orrunrender.motion; scene.shutter): every camera sample happens at its own moment in the
shutter, so a blurred render must equal the mean of still renders over the shutter (the accumulation-buffer
reference, Haeberli and Akeley 1990), for a moving and turning field instance, a deforming mesh and a panning camera.
Things that don't move render exactly as without a shutter. Lavapipe in CI."""
from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import pytest

from orrunrender import motion as M


def _rot_z(deg: float, t=(0.0, 0.0, 0.0), s: float = 1.0) -> np.ndarray:
    a = math.radians(deg)
    m = np.zeros((3, 4))
    m[:3, :3] = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]) * s
    m[:, 3] = t
    return m


def test_decompose_round_trip_and_slerp_ends():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        st = np.diag(rng.uniform(0.5, 2.0, 3)) + 0.1 * rng.normal(size=(3, 3))
        st = 0.5 * (st + st.T)  # a stretch is symmetric
        m = M.compose(rng.normal(size=3), q, st)
        np.testing.assert_allclose(M.compose(*M.decompose(m)), m, atol=1e-9)
    a, b = M.decompose(_rot_z(0))[1], M.decompose(_rot_z(170))[1]
    np.testing.assert_allclose(M.slerp(a, b, 0.0), a, atol=1e-12)
    np.testing.assert_allclose(abs(np.dot(M.slerp(a, b, 1.0), b)), 1.0, atol=1e-12)
    # halfway through a 170 degree turn is an 85 degree turn (slerp, not a chord that shrinks the object)
    np.testing.assert_allclose(M.at([M.decompose(_rot_z(0)), M.decompose(_rot_z(170))], 0.5), _rot_z(85), atol=1e-9)


def test_keys_follow_the_centred_shutter():
    m, prev, nxt = _rot_z(0, (0, 0, 0)), _rot_z(-40, (-1, 0, 0)), _rot_z(40, (1, 0, 0))
    keys = M.transform_keys(m, prev, nxt, 0.5)  # open a quarter frame before, close a quarter after
    np.testing.assert_allclose(M.at(keys, 0.0), _rot_z(-10, (-0.25, 0, 0)), atol=1e-9)
    np.testing.assert_allclose(M.at(keys, 0.5), m, atol=1e-9)
    np.testing.assert_allclose(M.at(keys, 1.0), _rot_z(10, (0.25, 0, 0)), atol=1e-9)
    assert M.transform_keys(m, m, m, 0.5) is None  # still: no keys
    assert M.transform_keys(m, prev, nxt, 0.0) is None  # no shutter: no blur


def test_swept_boxes_hold_the_box_all_shutter_long():
    lo = np.array([[0.5, -0.1, -0.1], [-2.0, 1.0, 0.0]])
    hi = np.array([[1.5, 0.1, 0.1], [-1.0, 2.0, 0.5]])
    keys = [M.decompose(_rot_z(a, (a / 90, 0, 0), 1.0 + a / 400)) for a in (0, 85, 170)]
    wlo, whi = M.swept_boxes(lo, hi, keys)
    for tau in np.linspace(0, 1, 401):
        m = M.at(keys, tau)
        for i in range(2):
            c = np.array([[x, y, z] for x in (lo[i, 0], hi[i, 0]) for y in (lo[i, 1], hi[i, 1])
                          for z in (lo[i, 2], hi[i, 2])])
            w = c @ m[:, :3].T + m[:, 3]
            assert (w >= wlo[i] - 1e-5).all() and (w <= whi[i] + 1e-5).all(), tau


spy = pytest.importorskip("slangpy")


# No throwaway device at import, and the bending-body test shares one device for all its renders: making and closing
# a device between posed-shell renders crashes lavapipe (CI and local, also on plain main). No driver = skip.


def gpu(f):  # names the tests that render (no behaviour)
    return f


STILLS = 5


def _render(sc, spp: int, seed: int = 0, device=None) -> np.ndarray:
    from orrunrender.slang import FilmRenderer

    try:
        r = FilmRenderer(sc, "vulkan", device=device)
    except Exception as e:  # noqa: BLE001
        if "ulkan" in str(e) or "device" in str(e).lower():  # no Vulkan driver at all, not even lavapipe
            pytest.skip(f"no Vulkan device (install mesa-vulkan-drivers): {type(e).__name__}")
        raise
    try:
        return r.render(spp, seed=seed)
    finally:
        r.close()


def _box(size=32):
    from orrunrender.bench.field import scene_for, u0_bricks

    return scene_for("hard", size, "diffuse", bricks=u0_bricks("hard"))


def _close(blur, ref, tol):
    err = np.abs(blur - ref).mean() / ref.mean()
    assert abs(blur.mean() - ref.mean()) / ref.mean() < 0.02
    assert err < tol, err


@gpu
def test_moving_turning_field_equals_mean_of_stills():
    sc = _box()
    f = sc.fields[0]
    m = np.asarray(f.matrix, np.float64)
    c = m[:, 3].copy()

    def pose(a):  # turn about the instance's own place and slide
        out = m.copy()
        out[:, :3] = _rot_z(a)[:, :3] @ m[:, :3]
        out[:, 3] = c + np.array([a / 150.0, 0.0, 0.0])
        return out

    blur = copy.copy(sc)
    blur.fields = [dataclasses.replace(f, matrix_prev=pose(-60.0), matrix_next=pose(60.0))]
    blur.shutter = 1.0
    img = _render(blur, 64)
    keys = M.transform_keys(m, pose(-60.0), pose(60.0), 1.0)
    stills = []
    for tau in (np.arange(STILLS) + 0.5) / STILLS:
        s = copy.copy(sc)
        s.fields = [dataclasses.replace(f, matrix=M.at(keys, tau))]
        stills.append(_render(s, 16))
    _close(img, np.mean(stills, 0), 0.06)
    still = _render(sc, 64)
    assert np.abs(img - still).mean() / still.mean() > 0.1  # and it really is blurred


@gpu
@pytest.mark.parametrize("copies, opens", [(None, 0.0), ("still", 0.0), ("moving", 0.0), ("moving", 1.0)])
def test_deforming_mesh_equals_mean_of_stills(copies, opens):
    """And so does a mesh that is drawn at two places, one turned and smaller, from one set of triangles, and when those places
    move too, each its own way, with the shutter centred on the frame or opening on it."""
    from orrunrender.scene import Camera, Material, Mesh, Scene

    def quad(cx, h=0.3):
        return np.array([[cx - 0.3, 0, -h], [cx + 0.3, 0, -h], [cx + 0.3, 0, h], [cx - 0.3, 0, h]], float)

    tri = np.array([[0, 1, 2], [0, 2, 3]])
    floor = Mesh("floor", np.array([[-3, 2, -3], [3, 2, -3], [3, 2, 3], [-3, 2, 3]], float), tri, 0)

    way = np.array([[0.0, 0.3, 0.5], [-0.4, 0.0, 0.3]])

    def scene(v, prev=None, nxt=None, sh=0.0, at=0.0):
        me = Mesh("q", v, tri, 1, vertices_prev=prev, vertices_next=nxt)
        if copies:
            me.copies = np.stack([_rot_z(0.0, (-0.5, 0.0, 0.3)), _rot_z(160.0, (0.6, 0.5, -0.4), 0.7)])
        if copies == "moving":
            me.copies[:, :, 3] += at * way
            me.copy_move = way if sh else None
        cam = Camera(position=(0, -4, 0), target=(0, 0, 0), up=(0, 0, 1), fov_deg=40, width=48, height=32)
        return Scene(camera=cam, materials=[Material(albedo=(0.8, 0.8, 0.8)), Material(albedo=(0.9, 0.2, 0.1))],
                     meshes=[floor, me], environment=(1.0, 1.0, 1.0), shutter=sh, shutter_position=opens)

    blurred = scene(quad(0.0), quad(-0.8, 0.1), quad(0.8, 0.5), 1.0)  # slides and stretches
    img = _render(blurred, 64)
    vk = M.vertex_keys(quad(0.0), quad(-0.8, 0.1), quad(0.8, 0.5), M.shutter_of(blurred))
    stills = []
    for tau in (np.arange(STILLS) + 0.5) / STILLS:
        x = tau * 2
        k = min(int(x), 1)
        stills.append(_render(scene(vk[k] + (x - k) * (vk[k + 1] - vk[k]), at=tau - 0.5 + 0.5 * opens), 16))
    _close(img, np.mean(stills, 0), 0.04)


@gpu
def test_panning_camera_equals_mean_of_stills():
    sc = _box()
    cam = sc.camera
    pos = np.asarray(cam.position, float)
    tgt = np.asarray(cam.target, float)

    def panned(deg):
        a = math.radians(deg)
        v = tgt - pos
        rv = np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a), v[2]])
        return dataclasses.replace(cam, target=tuple(pos + rv))

    blur = copy.copy(sc)
    blur.camera_prev, blur.camera_next, blur.shutter = panned(-16.0), panned(16.0), 0.5
    img = _render(blur, 64)
    stills = []
    for tau in (np.arange(STILLS) + 0.5) / STILLS:
        s = copy.copy(sc)
        s.camera = panned(-4.0 + 8.0 * tau)  # the shutter spans a quarter of each side's 16 degrees
        stills.append(_render(s, 16))
    _close(img, np.mean(stills, 0), 0.06)


@gpu
def test_nothing_moving_renders_as_without_a_shutter():
    sc = _box(24)
    still = _render(sc, 8, seed=3)
    s = copy.copy(sc)
    s.shutter = 0.5
    f = sc.fields[0]
    s.fields = [dataclasses.replace(f, matrix_prev=f.matrix, matrix_next=f.matrix)]
    np.testing.assert_array_equal(_render(s, 8, seed=3), still)


@gpu
def test_bending_posed_body_equals_mean_of_stills():
    from orrunrender.bench import scenes as S
    from orrunrender.scene import Camera, Scene
    from orrunrender.shell import ShellMap

    bs = S.field_capsule(0.035, 0.008, 1.0e-3)
    v, t = S.capsule_mesh(0.035, 0.008, segments=32, body_rings=28, cap_rings=6)
    lo, hi = v.min(0), v.max(0)
    c = 0.5 * (lo + hi)
    a, b = S.bend(v, 0.0, 0.01), S.bend(v, 40.0, 0.01)

    def scene(sheet, prev=None, nxt=None, sh_t=0.0):
        sh = ShellMap.build(v, t, inner=0.003, outer=0.003, name="f")
        sh.pose(sheet)
        sh.prev, sh.next = prev, nxt
        sc = Scene(camera=Camera(position=tuple(c + np.array([0.0, -0.16, 0.02])), target=tuple(c), fov_deg=40,
                                 width=40, height=32), environment=(1.0, 1.0, 1.0), shutter=sh_t)
        m = sc.add_material((0.7, 0.5, 0.4))
        sc.add_field("finger", bs, m, shell=sh)
        return sc

    mid = 0.5 * (a + b)
    # one device for all six renders: making and closing a device between posed-shell renders crashes lavapipe
    from orrunrender.slang.renderer import make_device

    dev = make_device("vulkan")
    img = _render(scene(mid, a, b, 1.0), 64, device=dev)
    # the shell vertices go linearly between the keys (motion.vertex_keys); the stills pose the sheet there
    stills = []
    for tau in (np.arange(STILLS) + 0.5) / STILLS:
        x = tau * 2
        sheet = a + (mid - a) * x if x < 1 else mid + (b - mid) * (x - 1)
        stills.append(_render(scene(sheet), 16, device=dev))
    dev.close()
    _close(img, np.mean(stills, 0), 0.06)


@gpu
def test_moving_hair_equals_mean_of_stills():
    from orrunrender.scene import Camera, Scene
    from orrunrender.strands import Strands

    rng = np.random.default_rng(2)
    roots = np.column_stack([rng.uniform(-0.3, 0.3, 12), np.zeros(12), rng.uniform(-0.3, 0.0, 12)])
    pts = np.concatenate([roots + np.array([0.0, 0.0, 0.1 * k]) + np.array([0.02 * k * k, 0.0, 0.0])
                          for k in range(4)], 1).reshape(-1, 3)
    shift = np.array([0.4, 0.0, 0.0])

    def scene(p, prev=None, nxt=None, sh=0.0):
        sc = Scene(camera=Camera(position=(0.0, -2.0, 0.0), target=(0.0, 0.0, 0.0), fov_deg=40, width=40, height=32),
                   environment=(1.0, 1.0, 1.0), shutter=sh)
        sc.add_strands(Strands(p, np.full(12, 4), 0.02, points_prev=prev, points_next=nxt))
        return sc

    img = _render(scene(pts, pts - shift, pts + shift, 1.0), 64)
    stills = [_render(scene(pts + shift * (2 * tau - 1) * 0.5), 16) for tau in (np.arange(STILLS) + 0.5) / STILLS]
    _close(img, np.mean(stills, 0), 0.06)


def test_scaled_to_nothing_stays_sharp_instead_of_failing():
    """An object scaled to zero on a neighbour frame (or this one) has no rotation: that side doesn't move."""
    from orrunrender import motion

    m = np.eye(3, 4)
    gone = np.zeros((3, 4))
    assert motion.transform_keys(gone, m, m, 0.5) is None
    moved = m.copy()
    moved[0, 3] = 1.0
    keys = motion.transform_keys(m, gone, moved, 0.5)
    assert keys is not None and np.allclose(motion.at(keys, 0.0), m)


def _rubble(n: int = 40, bent: int = 3, still: int = 6):
    """Blocks that tumble over the shutter, as one mesh with ``parts``: the last ``bent`` bend too, ``still`` stay put."""
    from orrunrender.scene import box

    rng = np.random.default_rng(4)
    v0, t0 = box((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))
    v0, t0 = np.asarray(v0, float), np.asarray(t0)
    sides, T, parts = {-1: [], 0: [], 1: []}, [], []
    for i in range(n):
        size, at = rng.uniform(0.08, 0.4, 3), rng.uniform(-1.2, 1.2, 3)
        axis, turn, go = rng.normal(size=3), rng.uniform(0.3, 0.9), rng.normal(size=3) * 0.15
        axis /= np.linalg.norm(axis)
        start = np.r_[axis * math.sin(1.0), math.cos(1.0)]
        for s in sides:
            k = 0 if i < still else s
            q = np.r_[axis * math.sin(1.0 + 0.5 * k * turn), math.cos(1.0 + 0.5 * k * turn)]
            p = (v0 * size) @ M.quat_matrix(q if i >= still else start).T + at + k * go
            if i >= n - bent and k:
                p = p + 0.2 * k * v0[:, [1, 2, 0]] ** 2 * (v0[:, :1] > 0)
            sides[s].append(p)
        T.append(t0 + len(v0) * i)
        parts.append(np.full(len(v0), 100 + i))
    return {k: np.concatenate(v) for k, v in sides.items()}, np.concatenate(T), np.concatenate(parts)


def test_solid_pieces_are_found_and_their_matrices_carry_them():
    from types import SimpleNamespace as S

    at, T, parts = _rubble()
    m = S(vertices=at[0], vertices_prev=at[-1], vertices_next=at[1], triangles=T, parts=parts)
    sh = M.Shutter(0.8)
    so, mine = M.solids([(m, 1000, np.arange(6 * 12, len(T)))], sh)
    assert set(np.unique(parts[T[mine - 1000][:, 0]])) == set(range(106, 137))  # not the bent ones
    assert len(so.lo) == 31 and np.array_equal(np.sort(so.tris), mine[np.argsort(mine)])
    keys = M.vertex_keys(at[0], at[-1], at[1], sh)
    rows = so.rows.reshape(31, M.SOLID_F4, 4)
    of = np.repeat(np.arange(31), 12)
    local = so.rest - rows[of, None, -1, :3]
    assert np.abs(local).max() < 0.5 + 1e-5  # each in its own cell
    for k in range(M.KEYS):
        L = rows[of, 3 * k:3 * k + 3]
        np.testing.assert_allclose(np.einsum("nij,ncj->nci", L[..., :3], local) + L[:, None, :, 3], keys[k][T[so.tris - 1000]], atol=3e-6)
    assert M.solids([(S(**{**vars(m), "parts": None}), 0, np.arange(len(T)))], sh)[0] is None


@gpu
def test_solid_pieces_render_as_triangle_by_triangle(monkeypatch):
    from orrunrender.scene import Camera, Material, Mesh, Scene
    from orrunrender.slang import FilmRenderer

    at, T, parts = _rubble()
    out, held = {}, {}
    for solid in (False, True):
        me = Mesh("rubble", at[0], T, 1, vertices_prev=at[-1], vertices_next=at[1], parts=parts)
        floor = Mesh("floor", np.array([[-3, -3, -1.6], [3, -3, -1.6], [3, 3, -1.6], [-3, 3, -1.6]], float), np.array([[0, 1, 2], [0, 2, 3]]), 0)
        sc = Scene(camera=Camera(position=(0, -5, 1.5), target=(0, 0, 0), up=(0, 0, 1), fov_deg=40, width=64, height=48),
                   materials=[Material(albedo=(0.8, 0.8, 0.8)), Material(albedo=(0.7, 0.4, 0.2))], meshes=[floor, me],
                   environment=(1.0, 1.0, 1.0), shutter=0.8)
        monkeypatch.setattr(FilmRenderer, "solid_pieces", solid)
        r = FilmRenderer(sc, "vulkan")
        r.render(32, seed=3)
        out[solid], held[solid] = r.image().astype(float), (r._solids is not None, len(r._mo_tris))
        r.close()
    assert held == {False: (False, 34 * 12), True: (True, 3 * 12)}  # (six blocks stand still)
    assert out[True].std() > 0.02
    d = np.abs(out[True] - out[False])
    # the same paths but for a few that rounding sends the other way at an edge
    assert d.mean() < 2e-3 * out[False].mean() and np.mean(d.max(2) > 0.02) < 0.01, (d.mean(), d.max())
