"""N7: smooth cache read (lattice nodes shared at mesh vertices) and the camera-facing skin entry."""

from __future__ import annotations

import numpy as np
import warp as wp

from orrunrender.bench import scenes as S
from orrunrender.cache import CacheData, GluedCache, cache_nodes_kernel, node_weights, splat_smooth_e
from orrunrender.render import Renderer
from orrunrender.scene import quad

DEV = "cpu"


@wp.kernel
def _read(cd: CacheData, prims: wp.array(dtype=int), xs: wp.array(dtype=wp.vec3), verts: wp.array(dtype=wp.vec3),
          tris: wp.array(dtype=int, ndim=2), out: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    p = prims[t]
    a = verts[tris[p, 0]]
    ng = wp.cross(verts[tris[p, 1]] - a, verts[tris[p, 2]] - a)
    nw = node_weights(cd, p, xs[t], -ng, ng, verts, tris)  # seen from the front: side 0
    out[t] = cd.n_e[nw.k0] * nw.w0 + cd.n_e[nw.k1] * nw.w1 + cd.n_e[nw.k2] * nw.w2


def _quad_cache(cells: int):
    v, t = quad((0, 0, 0), (1, 0, 0), (0, 1, 0))
    c = GluedCache(v, t, 2, 0, np.zeros(0, np.int32), wp.get_device(DEV), cells=cells)
    return v, t, c


def _fill_cells(v, t, c, f):
    """Every cell's ei (and cnt) set from f at the cell's centre, as if the update had converged."""
    res = c.data.tri_res.numpy()
    off = c.data.tri_off.numpy()
    ei = np.zeros((2 * c.n_entries, 3), np.float32)
    cnt = np.zeros(2 * c.n_entries, np.float32)
    for p in range(len(t)):
        a, b, cc = v[t[p]]
        r = res[p]
        for i in range(r):
            for j in range(r - i):
                x = a + (b - a) * (i + 0.5) / r + (cc - a) * (j + 0.5) / r if i + j < r - 1 else \
                    a + (b - a) * (i + 1 / 3) / r + (cc - a) * (j + 1 / 3) / r
                ei[2 * (off[p] + i * r + j)] = f(x)
                cnt[2 * (off[p] + i * r + j)] = 10
    c.data.ei.assign(ei)
    c.data.cnt.assign(cnt)
    vw = wp.array(v.astype(np.float32), dtype=wp.vec3, device=DEV)
    tw = wp.array(t.astype(np.int32), dtype=int, device=DEV)
    wp.launch(cache_nodes_kernel, dim=2 * c.n_nodes, device=DEV,
              inputs=[vw, tw, c.data, c.nd_tri, c.nd_ij, c.nd_mate, c.v_off, c.v_tris, 0.8])
    return vw, tw


def test_smooth_read_follows_a_gradient_without_steps():
    """A linear light gradient over a two-triangle quad reads back close to linear (the cell read has
    steps one cell wide), and is continuous across the diagonal both triangles share."""
    v, t, c = _quad_cache(64)
    f = lambda x: np.array([x[0], x[1], 1.0], np.float32)  # noqa: E731
    vw, tw = _fill_cells(v, t, c, f)
    rng = np.random.default_rng(3)
    pts = np.c_[rng.random((2000, 2)) * 0.8 + 0.1, np.zeros(2000)].astype(np.float32)
    prims = (pts[:, 1] > pts[:, 0]).astype(np.int32)  # tri 0 = (0,0),(1,0),(1,1); tri 1 the other half
    out = wp.zeros(len(pts), dtype=wp.vec3, device=DEV)
    wp.launch(_read, dim=len(pts), device=DEV, inputs=[c.data, wp.array(prims, dtype=int, device=DEV),
              wp.array(pts, dtype=wp.vec3, device=DEV), vw, tw, out])
    got = out.numpy()
    cell = 1.0 / c.data.tri_res.numpy().max()
    err = np.abs(got[:, :2] - pts[:, :2])
    assert err.mean() < 0.1 * cell  # a flat cell read is off by a quarter cell on average
    assert err.max() < 0.6 * cell  # worst along each triangle's long edge (its cells there are half cells)
    # on the shared diagonal, both triangles read the same light
    d = np.linspace(0.1, 0.9, 50).astype(np.float32)
    out = wp.zeros(len(d), dtype=wp.vec3, device=DEV)
    dp = np.c_[d, d, np.zeros_like(d)].astype(np.float32)
    for p in (0, 1):
        wp.launch(_read, dim=len(d), device=DEV, inputs=[c.data, wp.array(np.full(len(d), p, np.int32), dtype=int, device=DEV),
                  wp.array(dp, dtype=wp.vec3, device=DEV), vw, tw, out])
        if p == 0:
            first = out.numpy().copy()
    assert np.abs(first - out.numpy()).max() < 0.02


def test_vertex_nodes_stay_on_their_side_of_a_crease():
    """A box corner's vertex node only averages faces within the crease angle: a lit floor next to a dark
    wall keeps its light right up to the corner."""
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [1, 1, 1]], float)
    t = np.array([[0, 1, 2], [0, 2, 3], [3, 2, 5], [3, 5, 4]])  # floor (z up), wall at y = 1 (facing -y)
    c = GluedCache(v, t, 4, 0, np.zeros(0, np.int32), wp.get_device(DEV), cells=64)
    _fill_cells(v, t, c, lambda x: np.array([1.0, 1.0, 1.0], np.float32) if x[2] < 1e-6 else np.zeros(3, np.float32))
    ne = c.data.n_e.numpy()
    noff = c.data.tri_noff.numpy()
    # node (0, 0) of the floor triangle 1 is vertex 0, (res, 0) is vertex 2 (on the corner with the wall)
    r = c.data.tri_res.numpy()[1]
    i_v2 = r * (r + 1) - (r * (r - 1)) // 2
    assert np.allclose(ne[2 * (noff[1] + i_v2)], 1.0)


def test_skin_cache_enters_from_the_camera():
    """N7: a thin backlit ear seen at a grazing angle lets less light through than seen head-on: the
    cached light leaving skin follows the camera, so it matches walking per pixel more closely."""
    sc = S.skin(48, 27)
    r = Renderer(sc, device=DEV, cache=True)
    for _ in range(24):
        r.update_cache(1)
    l_cam = r.cache.data.l.numpy().copy()
    sc.camera.position = tuple(np.asarray(sc.camera.target) + (np.asarray(sc.camera.position) - np.asarray(sc.camera.target)) * [1, -1, 1])
    r.cache.reset()
    for _ in range(24):
        r.update_cache(1)
    l_back = r.cache.data.l.numpy()
    m = r.cache.data.lcnt.numpy() > 0
    # the same entries learn different light from opposite cameras (head-on vs hidden: n fallback)
    assert np.abs(l_cam[m] - l_back[m]).mean() > 1e-3


def test_edge_mates_pair_matching_nodes():
    """Mixed cell counts: mates only join triangles of the same count, at the same point of the edge."""
    v, t = quad((0, 0, 0), (1, 0, 0), (0, 1, 0))
    v2 = np.r_[v, v + [2, 0, 0]]
    t2 = np.r_[t, t + 4]
    c = GluedCache(v2, t2, 4, 0, np.zeros(0, np.int32), wp.get_device(DEV), cells=200)
    nd_tri, nd_ij, mate = c.nd_tri.numpy(), c.nd_ij.numpy(), c.nd_mate.numpy()
    res = c.data.tri_res.numpy()
    noff = c.data.tri_noff.numpy()
    assert (np.diff(nd_tri) >= 0).all() and (noff[nd_tri] <= np.arange(len(nd_tri))).all()
    has = np.nonzero(mate >= 0)[0]
    assert len(has) == 2 * 2 * (res[0] - 1)  # both quads: diagonal nodes, both ways
    for n in has:
        m = mate[n]
        assert mate[m] == n and nd_tri[m] != nd_tri[n] and nd_tri[m] // 2 == nd_tri[n] // 2

        def pos(k):
            tt = nd_tri[k]
            i, j = divmod(nd_ij[k], 4096)
            a, b, cc = v2[t2[tt]]
            return a + (b - a) * i / res[tt] + (cc - a) * j / res[tt]
        assert np.allclose(pos(n), pos(m))


def _sphere_cache(count=600):
    """A Renderer-free splat sphere: GluedCache with neighbours, positions/frames as the renderer has them."""
    g = S.sphere_surfels((0.0, 0.0, 0.0), 1.0, count, (0.5, 0.5, 0.5))
    rt = np.transpose(g.rotation_matrices(), (0, 2, 1))
    surfel = g.is_surfel.astype(np.int32)
    c = GluedCache(np.zeros((3, 3)), np.zeros((0, 3), np.int64), 0, len(g), surfel, wp.get_device(DEV))
    c.set_splats(g.positions, rt, g.scales[:, 0], surfel, DEV)
    return g, rt, c


def test_splat_neighbours_are_the_nearest_on_the_surface():
    """N8: every surfel lists its nearest surfels (sorted, within reach), as a brute-force search finds them."""
    from orrunrender.cache import SPLAT_K, SPLAT_REACH

    g, rt, c = _sphere_cache()
    nb = c.data.g_nbr.numpy()
    assert nb.shape == (len(g), SPLAT_K) and c.data.g_k == SPLAT_K
    p = g.positions
    for i in range(0, len(g), 37):
        d = np.linalg.norm(p - p[i], axis=1)
        d[i] = np.inf
        reach = SPLAT_REACH * g.scales[i, 0]
        want = [j for j in np.argsort(d)[:SPLAT_K] if d[j] < reach]
        got = [j for j in nb[i] if j >= 0]
        assert got == want


@wp.kernel
def _splat_read(cd: CacheData, gs: wp.array(dtype=int), xs: wp.array(dtype=wp.vec3), g_pos: wp.array(dtype=wp.vec3),
                g_rt: wp.array(dtype=wp.mat33), g_inv_s: wp.array(dtype=wp.vec3), smooth: int,
                out: wp.array(dtype=wp.vec3)):
    t = wp.tid()
    g = gs[t]
    x = xs[t]
    ce = 2 * (cd.g_base + g)  # outside, seen from outside: side 0
    d = -wp.normalize(x)
    out[t] = cd.e[ce]
    if smooth != 0:
        out[t] = splat_smooth_e(cd, g, ce, x, d, g_pos, g_rt, g_inv_s)


def test_splat_smooth_read_follows_a_gradient():
    """N8: light that varies over a splat sphere reads back closer to the truth through the neighbours
    than one flat value per splat."""
    g, rt, c = _sphere_cache(2000)
    p = g.positions
    f = lambda x: np.column_stack([1.0 + x[:, 2], 1.0 + 0.5 * x[:, 0], np.ones(len(x))])  # noqa: E731
    e = np.zeros((2 * c.n_entries, 3), np.float32)
    e[0::2] = f(p)
    c.data.e = wp.array(e, dtype=wp.vec3, device=DEV)
    c.data.cnt = wp.full(2 * c.n_entries, 10.0, dtype=float, device=DEV)
    rng = np.random.default_rng(1)
    gs = rng.integers(0, len(g), 400)
    # points on each picked splat, up to one scale off its centre in its plane, back on the sphere
    off = rt[gs, 0] * rng.normal(size=(400, 1)) + rt[gs, 1] * rng.normal(size=(400, 1))
    xs = p[gs] + off * g.scales[gs, :1]
    xs /= np.linalg.norm(xs, axis=1, keepdims=True)
    args = [wp.array(gs.astype(np.int32), dtype=int, device=DEV), wp.array(xs.astype(np.float32), dtype=wp.vec3, device=DEV),
            wp.array(p.astype(np.float32), dtype=wp.vec3, device=DEV), wp.array(rt.astype(np.float32), dtype=wp.mat33, device=DEV),
            wp.array((1.0 / np.maximum(g.scales, 1e-9)).astype(np.float32), dtype=wp.vec3, device=DEV)]
    err = []
    for smooth in (0, 1):
        out = wp.zeros(400, dtype=wp.vec3, device=DEV)
        wp.launch(_splat_read, dim=400, device=DEV, inputs=[c.data, *args, smooth, out])
        err.append(np.abs(out.numpy() - f(xs)).mean())
    assert err[1] < 0.6 * err[0]
