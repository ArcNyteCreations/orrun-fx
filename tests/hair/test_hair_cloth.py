# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H7c: cloth over hair. Fibres stay on their side of a garment and are swept and pressed by it (one way),
and with a lagged rule hold it up (two way, VBD cloth)."""

import numpy as np
import pytest
import warp as wp

from orrunfx.core.commands import Engine
from orrunfx.core.nodegraph import Graph
from orrunfx.hair import Strands
from orrunfx.hair.cloth_contact import ClothContact
from orrunfx.hair.solver import FibreParams, FibreSolver
from orrunfx.scene.scene import Garment, MeshCollider, Panel


def _hanging(S=5, n=11, length=0.1) -> Strands:
    P = np.zeros((S, n, 3))
    P[:, :, 2] = -np.linspace(0.0, length, n)
    P[:, :, 0] = np.arange(S)[:, None] * 0.01
    N = np.zeros_like(P)
    N[..., 0] = 1.0
    return Strands(P.reshape(-1, 3).astype(np.float32), np.full(S, n, np.int32), np.full(S * n, 4e-5, np.float32),
                   N.reshape(-1, 3).astype(np.float32), np.array(["hair"] * S), np.full((S, 3), -1, np.int32),
                   np.zeros((S, 3), np.float32), np.arange(S, dtype=np.int64))


def _sheet(z: float, size=0.4, cells=20):
    g = np.linspace(-size / 2, size / 2, cells + 1)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
    tri = []
    for i in range(cells):
        for j in range(cells):
            a = i * (cells + 1) + j
            tri += [[a, a + 1, a + cells + 2], [a, a + cells + 2, a + cells + 1]]
    return pts, np.array(tri)


def test_a_rising_sheet_sweeps_hanging_hair_up_and_lets_none_through():
    """Gate: a sheet rising at 0.5 m/s through hanging fibres pushes every free point up ahead of it; none ends
    below the sheet until the sheet reaches the roots, which are held to the skin."""
    s = FibreSolver(_hanging(), FibreParams(hold=0.0), device="cpu")
    s.cloth = ClothContact("cpu")
    pts, tri = _sheet(-0.15)
    vel = np.tile([0.0, 0.0, 0.5], (len(pts), 1))
    pushed = 0
    for f in range(7):  # the sheet ends just under the roots
        s.cloth.set_surface(pts + [0, 0, 0.5 * f / 24], vel, tri, np.full(len(tri), 1e-3))
        s.step(1 / 24)
        pushed += s.cloth.hits
        z_cloth = -0.15 + 0.5 * (f + 1) / 24
        assert (s.points()[:, 2:, 2] >= z_cloth).all()
    assert pushed > 100
    assert s.points()[:, -1, 2].max() > -0.01  # the tips were carried 9 cm up


def test_a_sheet_out_of_reach_changes_nothing():
    a = FibreSolver(_hanging(), FibreParams(hold=0.5), device="cpu")
    b = FibreSolver(_hanging(), FibreParams(hold=0.5), device="cpu")
    b.cloth = ClothContact("cpu")
    pts, tri = _sheet(-0.5)
    b.cloth.set_surface(pts, np.zeros_like(pts), tri, np.full(len(tri), 1e-3))
    for _ in range(6):
        a.step(1 / 24)
        b.step(1 / 24)
    assert np.array_equal(a.points(), b.points()) and b.cloth.hits == 0


@wp.kernel
def _beside(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32),
            x: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.int32)):
    """1 = beside the cloth: within 3 cm of it and straight off its face (not past its edge), else 0."""
    i = wp.tid()
    out[i] = 0
    q = wp.mesh_query_point_no_sign(mesh, x[i], 0.03)
    if q.result:
        c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        a = pts[tri[q.face * 3]]
        n = wp.normalize(wp.cross(pts[tri[q.face * 3 + 1]] - a, pts[tri[q.face * 3 + 2]] - a))
        dd = x[i] - c
        if wp.abs(wp.dot(dd, n)) >= 0.9 * wp.length(dd):
            out[i] = 1


@wp.kernel
def _pierced(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), n: int, out: wp.array(dtype=wp.int32)):
    """Per fibre (one thread each): 1 at every point the fibre reaches only by passing through the cloth an odd
    number of times on its way out from the root, which sits on the skin under the cloth."""
    s = wp.tid()
    odd = int(0)
    out[s * n] = 0
    for k in range(n - 1):
        a = x[s * n + k]
        d = x[s * n + k + 1] - a
        L = wp.length(d)
        if L > 1.0e-9:
            u = d / L
            t0 = float(0.0)
            for _ in range(8):  # every crossing along this segment, nearest first
                r = wp.mesh_query_ray(mesh, a + t0 * u, u, L - t0)
                if not r.result:
                    break
                odd = 1 - odd
                t0 = t0 + r.t + 1.0e-6
                if t0 >= L:
                    break
        out[s * n + k + 1] = odd


def _hood(contact: bool, mode: str = "one_way", represents: float = 1.0) -> Engine:
    e = Engine()
    e.create_node("sphere_mesh", "body", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": 150, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.25})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin")]:
        e.connect(*a)
    e.create_node("hair_object", "mane", {"represents": represents})
    e.connect("groom", "fibres", "mane", "fibres")
    e.connect("body", "geometry", "mane", "body")
    e._edit("hair solver", lambda g: e._ensure_solver(g, "hair"))
    e.connect("mane", "objects", Graph(e.scene.graph).solver_node("hair"), "objects")
    body = e.geometry("body")
    tris, _ = body.triangles()
    e.scene.mesh_colliders.append(MeshCollider("head", points=tuple(map(tuple, body.P)),
                                               triangles=tuple(map(tuple, tris.tolist())), friction=0.5))
    e.scene.garments.append(Garment("hood", [Panel("p", [(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)],
                                                   position=(0, 0, 1.16))], [], resolution=0.015))
    if contact:
        e.set_coupling("cloth", "hair", mode)
    # the hair's contact with VBD cloth is what these gates hold to; on a machine with ZOZO, "auto" would pick it
    # for one way, and two ZOZO sessions can't run at once (the nightly's repeat runs clashed on its lock)
    e.scene.settings.cloth_backend = "vbd"
    e._invalidate()
    return e


def _through_share(P: np.ndarray, pts: np.ndarray, tri: np.ndarray, below: float = 0.95) -> float:
    """Share of the free fibre points (fibres P (S, n, 3), the first two points pinned) hanging beside the cloth
    (points, triangles) below ``below`` that are through it.

    Through means the fibre pierces the cloth to get there: counted along the fibre from its root (on the skin,
    under the cloth), an odd number of crossings. Which side of the nearest face a point lies on is no measure:
    where the hood folds or wrinkles, the nearest face's outer side faces the head, so points still under the
    cloth were counted as through and real ones were missed (#365: in one CPU run 43 of 45 "through" points had
    nothing between them and the head)."""
    S, n = P.shape[:2]
    wpts = wp.array(np.asarray(pts, np.float32), dtype=wp.vec3, device="cpu")
    wtri = wp.array(np.asarray(tri, np.int32).ravel(), dtype=wp.int32, device="cpu")
    mesh = wp.Mesh(points=wpts, indices=wtri)
    x = wp.array(P.reshape(-1, 3).astype(np.float32), dtype=wp.vec3, device="cpu")
    beside = wp.zeros(S * n, dtype=wp.int32, device="cpu")
    pierced = wp.zeros(S * n, dtype=wp.int32, device="cpu")
    wp.launch(_beside, S * n, [mesh.id, wpts, wtri, x, beside], device="cpu")
    wp.launch(_pierced, S, [mesh.id, x, n, pierced], device="cpu")
    b = (beside.numpy().reshape(S, n)[:, 2:] == 1) & (P[:, 2:, 2] < below)
    o = pierced.numpy().reshape(S, n)[:, 2:] == 1
    return float((b & o).sum() / max(b.sum(), 1))


def _through(e: Engine) -> float:
    pts, _, tri, _ = e.sim.solvers["cloth"].surface()
    return _through_share(e.sim.solvers["hair"].points("mane"), pts, tri)


SEEDS = (0, 1, 2, 3)  # the hood is chaotic (#365): a 0.1 um nudge moves a result by several times, so one run
#                       proves nothing and every seed must pass


def _run_hood(e: Engine, seed: int) -> None:
    """20 frames; ``seed`` > 0 nudges every fibre point by ~0.1 um (fixed per seed) after the first frame."""
    e.step(1)
    if seed:
        s = e.sim.solvers["hair"].solvers["mane"]
        X = s.x.numpy()
        s.x.assign(X + np.random.default_rng(seed).normal(0.0, 1e-7, X.shape).astype(np.float32))
    e.step(19)


def _fibre(*zs, x=0.0) -> np.ndarray:
    """One fibre (1, n, 3) through the given heights at (x, 0), roots first."""
    return np.array([[[x, 0.0, z] for z in zs]], np.float64)


def test_the_through_measure_counts_crossings_not_the_nearest_face():
    """The gate's measure on hand-built cases: a flat cloth at z = 0, roots below it."""
    pts, tri = _sheet(0.0, size=0.4, cells=8)
    under = _fibre(-0.05, -0.04, -0.02, -0.015, -0.01)
    through = _fibre(-0.05, -0.04, -0.02, 0.01, 0.02)
    out_and_back = _fibre(-0.05, -0.04, -0.02, 0.01, -0.01)  # crosses twice: its last point is under again
    for t in (tri, tri[:, ::-1]):  # which way the faces point does not matter (a fold turns them over)
        assert _through_share(under, pts, t, below=1.0) == 0.0
        assert _through_share(through, pts, t, below=1.0) == pytest.approx(2 / 3)
        assert _through_share(out_and_back, pts, t, below=1.0) == pytest.approx(1 / 3)
    # two layers (a fold lying flat): a point between them is through the lower one, though the nearest face
    # is the upper layer and the point is on its head side
    low_pts, low_tri = _sheet(-0.004, size=0.4, cells=8)
    pts2 = np.concatenate([pts, low_pts])
    tri2 = np.concatenate([tri, low_tri + len(pts)])
    between = _fibre(-0.05, -0.04, -0.02, -0.002, -0.001)
    assert _through_share(between, pts2, tri2, below=1.0) == pytest.approx(2 / 3)
    assert _through_share(under, pts2, tri2, below=1.0) == 0.0


@pytest.mark.slow
@pytest.mark.gpu_repeat
@pytest.mark.parametrize("seed", SEEDS)
def test_a_hood_falls_over_long_hair_and_the_hair_stays_under_it(seed):
    """Gate: a square of cloth dropped over a head of 25 cm hair drapes over it; of the fibre points hanging
    beside the cloth below the head's middle, under 5% end up through it (about 30% without the contact; 3.6%
    measured on the CPU). The ones that do get out where the cloth slides under a guide's pinned root: one way,
    the cloth knows nothing of the hair and drapes onto the skin between guides (two-way, next)."""
    e = _hood(True)
    _run_hood(e, seed)
    v = _through(e)
    print(f"hood one-way seed {seed}: through {v:.4%} (worst must stay under 5%)")
    assert v < 0.05, f"hood one-way seed {seed}: through {v:.4%}, worst allowed 5%"
    assert e.get_scene_stats()["hair"]["objects"]["mane"]["cloth_pushes"] > 0


@pytest.mark.slow
@pytest.mark.gpu_repeat
@pytest.mark.parametrize("seed", SEEDS)
def test_a_hood_rests_on_the_hair_when_the_hair_pushes_back(seed):
    """Gate (H7c-2): the same hood, two way, over 150 guides standing for 600 hairs each (a head's ~90k): the
    cloth rests on the hair's volume instead of draping between guides onto the skin, so under 1% of the fibre
    points beside it end up through it (0 on the CPU; 0.9-2.1% before the cloth felt the hair's volume)."""
    e = _hood(True, "lagged", 600.0)
    _run_hood(e, seed)
    v = _through(e)
    print(f"hood two-way seed {seed}: through {v:.4%} (worst must stay under 1%)")
    assert v < 0.01, f"hood two-way seed {seed}: through {v:.4%}, worst allowed 1%"
    assert np.abs(e.sim.solvers["cloth"].surface()[1]).max() < 5.0  # the cloth settles; nothing is kicked


def test_cloth_hands_its_mesh_to_the_hair():
    e = _hood(True)
    e.step(1)
    pts, vel, tri, th = e.sim.solvers["cloth"].surface()
    assert len(pts) and tri.max() < len(pts) and len(th) == len(tri) and vel.shape == pts.shape
    assert e.sim.solvers["hair"].solvers["mane"].cloth is not None


@wp.kernel
def _inside(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), depth: float, out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    out[i] = 0
    q = wp.mesh_query_point_sign_normal(mesh, x[i], 1.0)
    if q.result and q.sign < 0.0:
        if wp.length(x[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v)) > depth:
            out[i] = 1


@pytest.mark.slow
def test_two_way_cloth_rests_on_the_hairs_volume_as_it_moves():
    """#365: two way, the VBD cloth collides with a shell round the hair (hair/hull.py) that the hair hands over
    at every handover, so the hood lies on the hair, not on the skin between guides: no cloth point is inside the
    shell by more than a millimetre, and the shell moves with the hair (velocities for the cloth's friction)."""
    e = _hood(True, "lagged", 600.0)
    e.step(12)
    cloth, hair = e.sim.solvers["cloth"], e.sim.solvers["hair"]
    assert list(cloth._hair_volumes) == ["mane"]
    (pts, vel), = hair.volume_hulls().values()
    shape, mesh = cloth._hair_volumes["mane"]
    assert np.allclose(mesh.mesh.points.numpy(), pts, atol=0.02)  # the last handover's shell, a step behind
    assert np.isfinite(vel).all() and np.abs(vel).max() > 0.0
    from orrunfx.hair.hull import HairHull

    hull = wp.Mesh(points=wp.array(pts, dtype=wp.vec3, device="cpu"),
                   indices=wp.array(HairHull().triangles.ravel(), dtype=wp.int32, device="cpu"))
    x = cloth.surface()[0].astype(np.float32)
    out = wp.zeros(len(x), dtype=wp.int32, device="cpu")
    wp.launch(_inside, len(x), [hull.id, wp.array(x, dtype=wp.vec3, device="cpu"), 1e-3, out], device="cpu")
    assert out.numpy().sum() == 0


def test_hair_object_version_1_keeps_the_cloth_off_the_hairs_volume():
    """A scene saved with Hair Object version 1 keeps its old two-way behaviour (docs/SCENE_FORMAT.md)."""
    from pathlib import Path

    e = Engine()
    out = e.load_scene(str(Path(__file__).parent.parent / "data" / "scenes" / "format6-hair-object-v1.orrun"))
    assert out["outdated_nodes"] == ["mane"]
    assert [h.cloth_rests_on_hair for h in e.scene.hair] == [False]
    e.step(1)
    assert e.sim.solvers["cloth"]._hair_volumes == {} and e.sim.solvers["hair"].volume_hulls() == {}


@pytest.mark.gpu
@pytest.mark.gpu_repeat
@pytest.mark.slow
def test_repeatable_hood_over_hair_is_bit_identical_on_cuda():
    """#365: repeatable mode reaches the hair kernels (hair-hair grid, cloth pushes and their lagged forces), so
    the hood over hair gives the same bits twice on CUDA. On the CPU it always did."""
    from orrunfx_testing import on_device

    dev = on_device("cuda:0")
    runs = []
    for _ in range(2):
        e = _hood(True, "lagged", 600.0)
        e.set_settings(repeatable=True, device=dev)
        e.step(12)
        runs.append((e.sim.solvers["hair"].points("mane"), e.sim.solvers["cloth"].surface()[0]))
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])


def _paint(cloth: tuple, hair: np.ndarray, axes: tuple[int, int, int], size: int = 640) -> np.ndarray:
    """An orthographic, depth-tested picture: the cloth (points, triangles) as solid shaded grey triangles and
    the hair (points sampled densely along the fibres) in red, seen from +``axes[2]`` with ``axes[0]`` to the
    right and ``axes[1]`` up. Red shows only where a fibre is nearer than the cloth: hair outside it."""
    pts, tri = cloth
    allp = np.concatenate([pts, hair])
    lo, hi = allp[:, axes[:2]].min(0), allp[:, axes[:2]].max(0)
    k = (size - 20) / float((hi - lo).max())

    def screen(p):
        return np.stack([10 + (p[:, axes[0]] - lo[0]) * k, size - 11 - (p[:, axes[1]] - lo[1]) * k], 1), p[:, axes[2]]

    img = np.full((size, size, 3), 24, np.uint8)
    depth = np.full((size, size), -np.inf)
    xy, d = screen(pts)
    for t in tri:
        q, z = xy[t], d[t]
        x0, y0 = np.floor(q.min(0)).astype(int).clip(0, size - 1)
        x1, y1 = np.ceil(q.max(0)).astype(int).clip(0, size - 1)
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        m = np.array([[q[1, 0] - q[0, 0], q[2, 0] - q[0, 0]], [q[1, 1] - q[0, 1], q[2, 1] - q[0, 1]]])
        if abs(np.linalg.det(m)) < 1e-9:
            continue
        uv = np.linalg.solve(m, np.stack([X.ravel() - q[0, 0], Y.ravel() - q[0, 1]]))
        inside = (uv[0] >= 0) & (uv[1] >= 0) & (uv.sum(0) <= 1)
        if not inside.any():
            continue
        zz = z[0] + uv[0] * (z[1] - z[0]) + uv[1] * (z[2] - z[0])
        px, py = X.ravel()[inside].astype(int), Y.ravel()[inside].astype(int)
        zz = zz[inside]
        nrm = np.cross(pts[t[1]] - pts[t[0]], pts[t[2]] - pts[t[0]])
        shade = int(90 + 140 * abs(nrm[axes[2]]) / max(float(np.linalg.norm(nrm)), 1e-12))
        near = zz > depth[py, px]
        depth[py[near], px[near]] = zz[near]
        img[py[near], px[near]] = (shade, shade, min(255, shade + 10))
    hx, hd = screen(hair)
    for dx in (0, 1):  # fibres two pixels wide
        u = (hx[:, 0] + dx).astype(int).clip(0, size - 1)
        w = hx[:, 1].astype(int).clip(0, size - 1)
        near = hd > depth[w, u] + 1e-4
        img[w[near], u[near]] = (230, 50, 40)
    return img


@pytest.mark.gpu
@pytest.mark.look_still
@pytest.mark.slow
def test_hood_over_hair_stills_for_the_look_judges():
    """Two stills of the two-way hood after 20 frames for the look judges (crown from above, side): fibres in
    front of the cloth (red) are hair outside it; the hood should sit on the hair, not float high."""
    from orrunfx_testing import look_still

    e = _hood(True, "lagged", 600.0)
    e.step(20)
    pts, _, tri, _ = e.sim.solvers["cloth"].surface()
    P = e.sim.solvers["hair"].points("mane")
    t = np.linspace(0.0, 1.0, 16)[:, None]
    hair = (P[:, :-1, None] * (1 - t) + P[:, 1:, None] * t).reshape(-1, 3)
    flip = np.array([1.0, -1.0, 1.0])  # the side view looks along +y: the nearest is the most negative y
    for name, axes, sgn in (("hood_crown", (0, 1, 2), np.ones(3)), ("hood_side", (0, 2, 1), flip)):
        img = _paint((pts * sgn, tri), hair * sgn, axes)
        assert img.shape == (640, 640, 3) and img.dtype == np.uint8
        look_still(name, img)
