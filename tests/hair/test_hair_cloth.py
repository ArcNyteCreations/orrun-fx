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
def _side(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), tri: wp.array(dtype=wp.int32), x: wp.array(dtype=wp.vec3),
          centre: wp.vec3, out: wp.array(dtype=wp.int32)):
    """1 = under the cloth (head side), 2 = through it, 0 = not beside the cloth (far, or past its edge)."""
    i = wp.tid()
    out[i] = 0
    q = wp.mesh_query_point_no_sign(mesh, x[i], 0.03)
    if q.result:
        c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        a = pts[tri[q.face * 3]]
        n = wp.normalize(wp.cross(pts[tri[q.face * 3 + 1]] - a, pts[tri[q.face * 3 + 2]] - a))
        if wp.dot(n, c - centre) < 0.0:
            n = -n
        dd = x[i] - c
        if wp.abs(wp.dot(dd, n)) >= 0.9 * wp.length(dd):
            out[i] = 1
            if wp.dot(dd, n) > 0.0:
                out[i] = 2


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
    e._invalidate()
    return e


def _through(e: Engine, below: float = 0.95) -> float:
    """Share of the free fibre points hanging beside the cloth below the head's middle that are through it."""
    hair = e.sim.solvers["hair"]
    P = hair.points("mane")
    n = P.shape[1]
    pts, _, tri, _ = e.sim.solvers["cloth"].surface()
    wpts = wp.array(pts.astype(np.float32), dtype=wp.vec3, device="cpu")
    wtri = wp.array(tri.astype(np.int32).ravel(), dtype=wp.int32, device="cpu")
    mesh = wp.Mesh(points=wpts, indices=wtri)
    out = wp.zeros(P.shape[0] * n, dtype=wp.int32, device="cpu")
    wp.launch(_side, len(out), [mesh.id, wpts, wtri, wp.array(P.reshape(-1, 3).astype(np.float32), dtype=wp.vec3,
                                                                  device="cpu"), wp.vec3(0.0, 0.0, 1.0), out],
              device="cpu")
    o = out.numpy().reshape(-1, n)[:, 2:]
    low = P[:, 2:, 2] < below
    return float((o[low] == 2).sum() / max((o[low] >= 1).sum(), 1))


@pytest.mark.slow
def test_a_hood_falls_over_long_hair_and_the_hair_stays_under_it():
    """Gate: a square of cloth dropped over a head of 25 cm hair drapes over it; of the fibre points hanging
    beside the cloth below the head's middle, under 5% end up through it (about a third without the contact).
    The ones that do slip out where cloth and scalp squeeze the hair: one way, the cloth presses down to the
    skin, where real cloth would rest on the hair (two-way, next)."""
    e = _hood(True)
    e.step(20)
    assert _through(e) < 0.05
    assert e.get_scene_stats()["hair"]["objects"]["mane"]["cloth_pushes"] > 0


@pytest.mark.slow
def test_a_hood_rests_on_the_hair_when_the_hair_pushes_back():
    """Gate (H7c-2): the same hood, two way, over 150 guides standing for 600 hairs each (a head's ~90k): the
    hair holds the cloth up instead of being squeezed out under it, so under 1% of the fibre points beside it end
    up through it (about 2% one way)."""
    e = _hood(True, "lagged", 600.0)
    e.step(20)
    assert _through(e) < 0.01
    assert np.abs(e.sim.solvers["cloth"].surface()[1]).max() < 5.0  # the cloth settles; nothing is kicked


def test_cloth_hands_its_mesh_to_the_hair():
    e = _hood(True)
    e.step(1)
    pts, vel, tri, th = e.sim.solvers["cloth"].surface()
    assert len(pts) and tri.max() < len(pts) and len(th) == len(tri) and vel.shape == pts.shape
    assert e.sim.solvers["hair"].solvers["mane"].cloth is not None
