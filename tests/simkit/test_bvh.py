# SPDX-License-Identifier: GPL-3.0-or-later
"""simkit BVH and mesh queries against wp.Bvh / wp.Mesh: box candidates, closest points (signed and unsigned),
rays; refit after moving vertices; two builds give the same bits."""

import struct

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")
wp = pytest.importorskip("warp")

SRC = r"""
import bvh;
import grid;
struct P { Mesh* m; float* pts; float* dirs; float* out; int n; float maxd; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void query(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 64), 0, 0);
    int i = int(t.x);
    if (i >= pc.n) return;
    Mesh m = *pc.m;
    float3 p = float3(pc.pts[3 * i], pc.pts[3 * i + 1], pc.pts[3 * i + 2]);
    float3 d = float3(pc.dirs[3 * i], pc.dirs[3 * i + 1], pc.dirs[3 * i + 2]);
    MeshPointHit a = mesh_query_point_no_sign(m, p, pc.maxd);
    MeshPointHit s = mesh_query_point_sign_normal(m, p, pc.maxd);
    MeshRayHit r = mesh_query_ray(m, p, d, 100.0);
    float* o = pc.out + 12 * i;
    o[0] = a.hit ? 1.0 : 0.0; o[1] = float(a.face); o[2] = a.u; o[3] = a.v;
    o[4] = s.hit ? s.sign : 0.0; o[5] = float(s.face); o[6] = s.u; o[7] = s.v;
    o[8] = r.hit ? r.t : -1.0; o[9] = float(r.face); o[10] = r.sign; o[11] = m.average_edge_length;
}
"""

BOX_SRC = r"""
import bvh;
import grid;
struct P { Bvh* b; float* pts; uint* out; int n; int pad; };
[[vk::push_constant]] ConstantBuffer<P> pc;
[shader("compute")][numthreads(64, 1, 1)]
void boxes(uint3 t_g: SV_GroupID, uint3 t_l: SV_GroupThreadID)
{
    uint3 t = uint3(thread_flat(t_g, t_l, 64), 0, 0);
    int i = int(t.x);
    if (i >= pc.n) return;
    float3 p = float3(pc.pts[3 * i], pc.pts[3 * i + 1], pc.pts[3 * i + 2]);
    BvhQuery q = bvh_query_aabb(*pc.b, p, p);
    int k;
    uint c = 0, s = 0;
    while (q.next(k)) { c += 1; s += uint(k) * 2654435761u; }  // order-free summary of the candidate set
    pc.out[2 * i] = c; pc.out[2 * i + 1] = s;
}
"""


def _sphere(n=24):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing="ij")
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    v[:, 0] *= 1.3  # an ellipsoid, so closest points are not just radial
    idx = []
    m = 2 * n
    for i in range(n - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m
            idx += [a, c, b, b, c, d]  # outward winding
    tris = np.array(idx, np.int32).reshape(-1, 3)
    tris = tris[np.abs(np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])).sum(1) > 1e-9]
    return v.astype(np.float32), tris


@pytest.fixture(scope="module")
def dev():
    from orrunfx.simkit import device

    try:
        return device.sim_device()
    except RuntimeError as e:
        pytest.skip(str(e))


def _run_mesh(dev, verts, tris, pts, dirs, maxd, refit_to=None):
    from orrunfx.simkit.prims import Mesh, buffer
    from orrunfx.simkit.vkreplay import Replay

    rp = Replay(dev)
    m = Mesh(rp, len(tris))
    vb, ib = buffer(dev, 0, verts), buffer(dev, 0, tris)
    pb, db, ob = buffer(dev, 0, pts), buffer(dev, 0, dirs), buffer(dev, 48 * len(pts))
    k = rp.kernel(dev.load_module_from_source("simkit_bvh_test", SRC), "query")
    pk = struct.pack("<4Qif", m.info.device_address, pb.device_address, db.device_address, ob.device_address,
                     len(pts), maxd)
    rec = rp.record()
    m.record_build(rec, vb, ib, len(tris))
    rec.dispatch(k, len(pts), pk)
    rec.end()
    rec.submit()
    out = [ob.to_numpy().view(np.float32).reshape(-1, 12).copy()]
    if refit_to is not None:
        vb.copy_from_numpy(refit_to)
        rec2 = rp.record()
        m.record_refit(rec2)
        rec2.dispatch(k, len(pts), pk)
        rec2.end()
        rec2.submit()
        out.append(ob.to_numpy().view(np.float32).reshape(-1, 12).copy())
    lo = m.lo.to_numpy().copy()
    rp.close()
    return out, lo


@wp.kernel
def _wq(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), maxd: float,
        out: wp.array2d(dtype=float)):
    i = wp.tid()
    p = pts[i]
    a = wp.mesh_query_point_no_sign(mesh, p, maxd)
    s = wp.mesh_query_point_sign_normal(mesh, p, maxd)
    r = wp.mesh_query_ray(mesh, p, dirs[i], 100.0)
    out[i, 0] = wp.where(a.result, 1.0, 0.0)
    out[i, 1] = float(a.face)
    out[i, 2] = a.u
    out[i, 3] = a.v
    out[i, 4] = wp.where(s.result, s.sign, 0.0)
    out[i, 5] = float(s.face)
    out[i, 6] = s.u
    out[i, 7] = s.v
    out[i, 8] = wp.where(r.result, r.t, -1.0)
    out[i, 9] = float(r.face)
    out[i, 10] = r.sign


def _warp(verts, tris, pts, dirs, maxd):
    wp.init()
    m = wp.Mesh(wp.array(verts, dtype=wp.vec3, device="cpu"), wp.array(tris.ravel(), dtype=int, device="cpu"))
    out = wp.zeros((len(pts), 12), dtype=float, device="cpu")
    wp.launch(_wq, dim=len(pts), inputs=[m.id, wp.array(pts, dtype=wp.vec3, device="cpu"),
                                         wp.array(dirs, dtype=wp.vec3, device="cpu"), maxd, out], device="cpu")
    return out.numpy()


def _closest(verts, tris, o):
    face = o[:, 1].astype(int)
    t = verts[tris[face]]
    u, v = o[:, 2:3], o[:, 3:4]
    return u * t[:, 0] + v * t[:, 1] + (1 - u - v) * t[:, 2]


def _dist(verts, tris, o, pts):
    return np.linalg.norm(_closest(verts, tris, o) - pts, axis=1)


def test_mesh_queries_match_warp(dev):
    verts, tris = _sphere()
    rng = np.random.default_rng(5)
    pts = rng.uniform(-1.8, 1.8, (3000, 3)).astype(np.float32)
    dirs = rng.normal(size=(3000, 3)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    maxd = 0.6
    (got,), _ = _run_mesh(dev, verts, tris, pts, dirs, maxd)
    ref = _warp(verts, tris, pts, dirs, maxd)
    hit = ref[:, 0] > 0
    assert np.array_equal(got[:, 0] > 0, hit)
    # closest point: the same distance (the face may differ between near-equal candidates)
    assert np.abs(_dist(verts, tris, got[hit], pts[hit]) - _dist(verts, tris, ref[hit], pts[hit])).max() < 1e-6
    sh = ref[:, 4] != 0
    assert np.array_equal(got[:, 4] != 0, sh)
    assert (got[sh, 4] == ref[sh, 4]).mean() > 0.999  # inside/outside
    assert np.abs(_dist(verts, tris, got[sh][:, 4:8], pts[sh]) - _dist(verts, tris, ref[sh][:, 4:8], pts[sh])).max() < 1e-6
    rh = ref[:, 8] >= 0
    assert np.array_equal(got[:, 8] >= 0, rh)
    assert np.abs(got[rh, 8] - ref[rh, 8]).max() < 1e-5
    assert np.array_equal(got[rh, 9], ref[rh, 9])
    edges = np.concatenate([verts[tris[:, 0]] - verts[tris[:, 1]], verts[tris[:, 0]] - verts[tris[:, 2]],
                            verts[tris[:, 2]] - verts[tris[:, 1]]])
    assert abs(got[0, 11] - np.linalg.norm(edges, axis=1).mean()) < 1e-5


def test_refit_and_repeat(dev):
    verts, tris = _sphere(16)
    rng = np.random.default_rng(6)
    pts = rng.uniform(-2.5, 2.5, (1000, 3)).astype(np.float32)
    dirs = np.tile(np.array([[0, 0, 1]], np.float32), (1000, 1))
    moved = (verts * 1.5 + np.array([0.3, 0, 0], np.float32)).astype(np.float32)
    (a, b), lo1 = _run_mesh(dev, verts, tris, pts, dirs, 0.8, refit_to=moved)
    (a2, _), lo2 = _run_mesh(dev, verts, tris, pts, dirs, 0.8, refit_to=moved)
    assert np.array_equal(a, a2) and np.array_equal(lo1, lo2)  # deterministic build and queries
    ref = _warp(moved, tris, pts, dirs, 0.8)
    hit = ref[:, 0] > 0
    assert np.array_equal(b[:, 0] > 0, hit)
    assert np.abs(_dist(moved, tris, b[hit], pts[hit]) - _dist(moved, tris, ref[hit], pts[hit])).max() < 1e-6


def test_bvh_box_candidates(dev):
    from orrunfx.simkit.prims import Bvh, buffer
    from orrunfx.simkit.vkreplay import Replay

    rng = np.random.default_rng(8)
    nb = 777
    c = rng.uniform(-1, 1, (nb, 3)).astype(np.float32)
    h = rng.uniform(0.01, 0.2, (nb, 3)).astype(np.float32)
    lo, hi = c - h, c + h
    pts = rng.uniform(-1.1, 1.1, (4000, 3)).astype(np.float32)
    rp = Replay(dev)
    b = Bvh(rp, nb)
    lb, hb, pb, ob = buffer(dev, 0, lo), buffer(dev, 0, hi), buffer(dev, 0, pts), buffer(dev, 8 * len(pts))
    k = rp.kernel(dev.load_module_from_source("simkit_bvh_box_test", BOX_SRC), "boxes")
    rec = rp.record()
    b.record_build(rec, lb, hb, nb)
    rec.dispatch(k, len(pts), struct.pack("<3Q2i", b.info.device_address, pb.device_address, ob.device_address,
                                          len(pts), 0))
    rec.end()
    rec.submit()
    got = ob.to_numpy().view(np.uint32).reshape(-1, 2)
    rp.close()
    inside = np.all((pts[:, None] >= lo[None]) & (pts[:, None] <= hi[None]), axis=2)
    ref_c = inside.sum(1)
    ref_s = (inside * (np.arange(nb, dtype=np.uint64) * 2654435761 % 2**32)).sum(1) % 2**32
    assert np.array_equal(got[:, 0], ref_c)
    assert np.array_equal(got[:, 1].astype(np.uint64), ref_s.astype(np.uint64))
