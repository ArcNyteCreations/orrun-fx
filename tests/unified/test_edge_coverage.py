# SPDX-License-Identifier: GPL-3.0-or-later
"""Every level-0 cell a sharp crease passes through carries edge planes (``find_edges`` and ``brick_edges``).

An edge near a cell face leaves only a sliver of one face inside the cell; no Hermite sample lands on it, so the
cell's own fit fails and the read falls back to trilinear, which shows as a dark notch on a crisp rim at close
range. Such cells borrow the planes of the neighbour holding the crease (``find_edges`` pass 3). The gate: 100%
of the crease cells on grid-aligned (on and off a grid line), nearly aligned and diagonal box edges, and on a
knife pocket's convex rim and concave floor and walls, with the surface read near the creases as sharp as in
cells that found their own planes. The corners where convex and concave creases meet (a pocket's rim, a boss's foot)
are saddle records (``EDGE_SADDLE``): read trilinearly they were dark blots at every corner of a knife cut.
"""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.unified import bricks as B

CELL = 0.01


def _rot(z_deg: float, x_deg: float = 0.0) -> np.ndarray:
    a, b = np.radians(z_deg), np.radians(x_deg)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rz @ rx


def _box(c, h, R=None):
    R = np.eye(3) if R is None else R

    def d(p):
        q = np.abs((np.asarray(p, np.float64) - c) @ R) - h
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    return d


def _box_creases(c, h, R=None):
    """The 12 edges of a box as segments (a, b)."""
    R = np.eye(3) if R is None else R
    out = []
    for ax in range(3):
        o = [k for k in range(3) if k != ax]
        for s0 in (-1, 1):
            for s1 in (-1, 1):
                a, b = np.zeros(3), np.zeros(3)
                a[ax], b[ax] = -h[ax], h[ax]
                a[o[0]] = b[o[0]] = s0 * h[o[0]]
                a[o[1]] = b[o[1]] = s1 * h[o[1]]
                out.append((a @ R.T + c, b @ R.T + c))
    return out


def _pocket(c, h, r, depth, turn=7.0):
    """A block with a pentagonal knife pocket in its +z face, or with ``depth`` below zero a boss standing on it:
    (distance, creases, saddles). The pocket is the block minus a prism (max of half-spaces: a bound off the
    surface, like the modeller's knife). The saddles are the corners in the block's face, where two convex rim
    creases meet a concave wall crease (at a boss two concave ones a convex)."""
    ang = np.radians(turn + 72.0 * np.arange(5))
    v = c[:2] + r * np.stack([np.cos(ang), np.sin(ang)], 1)  # pentagon corners (x, y)
    nrm = np.stack([np.cos(ang + np.radians(36)), np.sin(ang + np.radians(36))], 1)
    off = (nrm * v).sum(1)
    top, floor = c[2] + h[2], c[2] + h[2] - depth
    block = _box(c, h)

    def d(p):
        p = np.asarray(p, np.float64)
        if depth < 0:
            return np.minimum(block(p), np.max(np.concatenate([p[:, :2] @ nrm.T - off, (p[:, 2] - floor)[:, None],
                                                               (c[2] - p[:, 2])[:, None]], 1), 1))
        prism = np.max(np.concatenate([p[:, :2] @ nrm.T - off, (floor - p[:, 2])[:, None],
                                       (p[:, 2] - top - 1.0)[:, None]], 1), 1)
        return np.maximum(block(p), -prism)

    creases = _box_creases(c, h)
    for i in range(5):
        a, b = v[i], v[(i + 1) % 5]
        creases += [(np.r_[a, top], np.r_[b, top]), (np.r_[a, floor], np.r_[b, floor]),
                    (np.r_[a, floor], np.r_[a, top])]
    return d, creases, [np.r_[x, top] for x in v]


def crease_cells(store: B.BrickStore, creases, n: int = 4000) -> np.ndarray:
    """Level-0 cell ids (brick row * 512 + z*64 + y*8 + x) of every cell whose inside a crease passes through,
    sampled densely along each segment. A crease on a grid plane runs along cell faces, inside no cell: its cells'
    reads are gated by ``near_crease_error``."""
    L = store.levels[0]
    g = []
    for a, b in creases:
        q = (a + (b - a) * np.linspace(0, 1, n)[:, None] - store.origin) / store.cell
        inside = (np.abs(q - np.round(q)) > 1e-6).all(1)
        g.append(np.floor(q[inside]).astype(np.int64))
    g = np.unique(np.concatenate(g), axis=0)
    bi = L.find(g >> 3)
    assert (bi >= 0).all()
    loc = g & 7
    return bi * 512 + loc[:, 2] * 64 + loc[:, 1] * 8 + loc[:, 0]


def coverage(store: B.BrickStore, creases) -> tuple[int, int]:
    cid = crease_cells(store, creases)
    return int(np.isin(cid, store.levels[0].edge_cell.astype(np.int64)).sum()), len(cid)


def _grad(f, p, h):
    g = np.stack([(f(p + e) - f(p - e)) / (2 * h) for e in np.eye(3) * h], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1), 1e-12)[:, None]


def _read_normal(store: B.BrickStore, p: np.ndarray) -> np.ndarray:
    """The read's normal by differences of 0.02 cell that stay in the point's own cell (one-sided by a face: a
    step into the next cell would measure the seam between two cells' reads, not the normal)."""
    h = 0.02 * store.cell
    f0 = store.sample_sdf(p)
    fr = (p - store.origin) / store.cell
    fr = fr - np.floor(fr)
    g = np.zeros_like(p)
    for ax in range(3):
        e = np.zeros(3)
        e[ax] = h
        lo, hi = fr[:, ax] < 0.025, fr[:, ax] > 0.975
        fp, fm = store.sample_sdf(p + e), store.sample_sdf(p - e)
        g[:, ax] = np.where(lo, (fp - f0) / h, np.where(hi, (f0 - fm) / h, (fp - fm) / (2 * h)))
    return g / np.maximum(np.linalg.norm(g, axis=1), 1e-12)[:, None]


def near_crease_error(store: B.BrickStore, dist, creases, rng) -> tuple[float, float]:
    """On the true surface near the creases (within 0.5 cell, away from the 1.5 cells at their ends): the 99th
    percentile |read - true| (cells), and of the read normal's angle to the true one (degrees, 0.05 cell or more
    from a crease, where the normal is defined; the read's gradient over +-0.02 cell)."""
    cell = store.cell
    p, foot = [], []
    for a, b in creases:
        ln = np.linalg.norm(b - a)
        t = rng.uniform(1.5 * cell / ln, 1 - 1.5 * cell / ln, (400, 1))
        f = a + (b - a) * t
        p.append(f + rng.normal(0, 0.3 * cell, (400, 3)))
        foot.append(np.repeat([[*a, *(b - a) / ln]], 400, 0))
    p, foot = np.concatenate(p), np.concatenate(foot)
    for _ in range(4):  # onto the surface
        p = p - dist(p)[:, None] * _grad(dist, p, 1e-6 * cell)
    v = p - foot[:, :3]
    to_line = np.linalg.norm(v - (v * foot[:, 3:]).sum(1, keepdims=True) * foot[:, 3:], axis=1)
    ok = (np.abs(dist(p)) < 1e-6 * cell) & (to_line < 0.5 * cell)
    err = np.percentile(np.abs(store.sample_sdf(p[ok]) - dist(p[ok])), 99) / cell
    ok &= to_line > 0.05 * cell
    cos = (_read_normal(store, p[ok]) * _grad(dist, p[ok], 1e-6 * cell)).sum(1)
    return float(err), float(np.percentile(np.degrees(np.arccos(np.clip(cos, -1, 1))), 99))


BOXES = {
    "on grid lines": (0.0, np.eye(3)),
    "0.1 cell off grid": (0.1, np.eye(3)),
    "0.37 cell off grid": (0.37, np.eye(3)),
    "2 deg off aligned": (0.13, _rot(2.0)),
    "diagonal": (0.13, _rot(30.0, 17.0)),
}


def _box_case(name):
    frac, R = BOXES[name]
    h = np.array([0.15, 0.12, 0.10])
    origin = B.BrickStore.from_distance(_box(np.zeros(3), h), (np.full(3, -0.25), np.full(3, 0.25)), CELL,
                                        edges=None).origin
    c = origin + np.round(-origin / CELL) * CELL + frac * CELL  # the grid's offset from the box
    if name == "on grid lines":
        c = c - (h - np.round(h / CELL) * CELL)
    return _box(c, h, R), _box_creases(c, h, R)


def _check(st, dist, creases, grid_aligned=False):
    got, want = coverage(st, creases)
    assert got == want and (want == 0) == grid_aligned, f"{want - got} of {want} crease cells without planes"
    err, normal = near_crease_error(st, dist, creases, np.random.default_rng(1))
    # the read is the stored u8 distance's step (0.016 cell) off at worst; before pass 3: 0.09-0.28 cell, and
    # normals 50-85 degrees off in the cells that missed their planes
    assert err < 0.025 and normal < 3.0, (err, normal)


@pytest.mark.parametrize("name", list(BOXES))
def test_every_box_crease_cell_has_planes(name):
    dist, creases = _box_case(name)
    st = B.BrickStore.from_distance(dist, (np.full(3, -0.25), np.full(3, 0.25)), CELL)
    _check(st, dist, creases, grid_aligned=name == "on grid lines")


@pytest.mark.parametrize("on_grid", [False, True])
def test_every_knife_pocket_crease_cell_has_planes(on_grid):
    """A knife pocket at 0.5 mm cells (M2's case): convex top rim, concave floor and wall creases; the block's
    faces on grid planes (snapped sizes) or off them."""
    cell = 0.0005
    c, h = np.array([0.0011, -0.0007, 0.0003]), np.array([0.015, 0.012, 0.006])
    dist, creases, _ = _pocket(c, h, 0.008, 0.004)
    pad = 0.002 if on_grid else 0.00213  # the store's origin is its lower bound: faces on or off grid planes
    st = B.BrickStore.from_distance(dist, (c - h - pad, c + h + pad), cell)
    if on_grid:
        _check(st, dist, creases[:12], grid_aligned=True)
        # the knife's rim lies in the grid-aligned top face, its floor and walls don't
        err, normal = near_crease_error(st, dist, creases[12:], np.random.default_rng(1))
        assert err < 0.025 and normal < 3.0, (err, normal)
    else:
        _check(st, dist, creases)
    ep = st.levels[0].edge_planes
    assert ((ep[:, 0] & 4) > 0).sum() > 100 and ((ep[:, 0] & 4) == 0).sum() > 100  # concave and convex


@pytest.mark.parametrize("kind", ["pocket", "boss"])
def test_the_corners_of_a_cut_are_sharp(kind):
    """Round every corner of a cut where its walls meet the face, square and turned: the surface is read where it
    is and its normal belongs to one of the three faces there (before saddle records: 0.3 cell off, normals up to
    90 degrees out, the dark smear Arc saw at the corners of a knifed box)."""
    rng, cell = np.random.default_rng(3), 0.0005
    h = np.array([0.009, 0.009, 0.004])
    for turn, R in ((0.0, np.eye(3)), (18.0, np.eye(3)), (41.0, np.eye(3)), (7.0, _rot(33.0, 62.0))):
        flat, creases, saddles = _pocket(rng.uniform(-cell, cell, 3), h, 0.005, 0.002 if kind == "pocket" else -0.002, turn)

        def dist(p, flat=flat, R=R):
            return flat(np.asarray(p) @ R)

        st = B.BrickStore.from_distance(dist, (np.full(3, -0.016), np.full(3, 0.016)), cell)
        assert (st.levels[0].edge_planes[:, 0] & B.EDGE_SADDLE).any()
        p = np.concatenate([R @ s + rng.uniform(-1.2, 1.2, (300, 3)) * cell for s in saddles])
        for _ in range(6):  # onto the surface
            p = p - dist(p)[:, None] * _grad(dist, p, 1e-6 * cell)
        far = np.full(len(p), np.inf)  # from the nearest crease, where the normal is defined
        for a, b in creases:
            a, b = R @ a, R @ b
            t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            far = np.minimum(far, np.linalg.norm(p - a - t[:, None] * (b - a), axis=1))
        p = p[(np.abs(dist(p)) < 1e-6 * cell) & (far > 0.05 * cell)]
        assert np.abs(st.sample_sdf(p)).max() < 0.06 * cell
        cos = (_read_normal(st, p) * _grad(dist, p, 1e-6 * cell)).sum(1)
        assert np.mean(cos < np.cos(np.radians(5.0))) < 0.01


def test_a_corner_beside_a_thin_wall_keeps_the_wall():
    """Two pockets part by under a cell of wall: a corner handed to the cell it lies in must not read the far side
    of the wall as solid, nor the wall as air (the record is judged at the cell's own corners too)."""
    rng = np.random.default_rng(5)
    c, h = np.zeros(3), np.array([0.12, 0.12, 0.05])
    block = _box(c, h)
    for _ in range(12):
        at = rng.uniform(-0.03, 0.03, 2)
        gap = rng.uniform(0.3, 1.0) * CELL
        R = _rot(rng.uniform(0, 90))
        a = _box(np.r_[at, h[2]], np.array([0.03, 0.03, 0.02]), R)
        b = _box(np.r_[at, h[2]] + R @ np.array([0.06 + gap, rng.uniform(-0.02, 0.02), 0]), np.array([0.03, 0.03, 0.02]), R)

        def d(p, a=a, b=b):
            return np.maximum(block(p), np.maximum(-a(p), -b(p)))

        st = B.BrickStore.from_distance(d, (-h - 0.03, h + 0.03), CELL)
        L = st.levels[0]
        cid = np.asarray(L.edge_cell, np.int64)
        loc = cid % 512
        cells = L.coord[cid // 512].astype(np.int64) * 8 + np.stack([loc & 7, loc >> 3 & 7, loc >> 6], 1)
        for i in range(8):
            o = np.array([i & 1, i >> 1 & 1, i >> 2 & 1])
            v = d(st.origin + (cells + o) * CELL)
            got = B.edge_distance(np.asarray(L.edge_planes), np.tile((o - 0.5) * CELL, (len(cells), 1)), CELL)
            wrong = (np.abs(v) > 0.1 * CELL) & ((v < 0) != (got < 0))
            assert not wrong.any()


def test_no_ray_slips_through_a_wall_on_a_cell_face(monkeypatch):
    """A cut's wall that lies on the face between two cells: each places it a hair inside the other, and a ray went
    through between them into the solid (black spots at the corner in Rendered). The renderer's reference tracer."""
    from orrunfx.render.orrun import brickset_from_store

    F = pytest.importorskip("orrunrender.field")
    block, hole = _box(np.zeros(3), np.array([0.2, 0.2, 0.08])), _box(np.array([-2e-5, 0, 0.08]), np.array([0.1, 0.1, 0.05]))
    st = B.BrickStore.from_distance(lambda p: np.maximum(block(p), -hole(p)),
                                    (np.array([-0.25, -0.25, -0.13]), np.array([0.25, 0.25, 0.13])), CELL)
    bs, rng = brickset_from_store(st, tiles=False), np.random.default_rng(1)
    q = np.stack([np.full(200, 0.1), 0.1 - rng.uniform(0, 3, 200) * CELL, 0.08 - rng.uniform(0, 3, 200) * CELL], 1)
    d = np.array([1, 0.35, -0.3]) + rng.uniform(-0.1, 0.1, (200, 3))
    assert F.intersect(bs, q - 6 * CELL * d, d).entering.all()
    monkeypatch.setattr(F, "FACE_GAP", 0.0)
    assert not F.intersect(bs, q - 6 * CELL * d, d).entering.all()  # this wall does lie on a face
