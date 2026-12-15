# SPDX-License-Identifier: GPL-3.0-or-later
"""Every level-0 cell a sharp crease passes through carries edge planes (``find_edges`` and ``brick_edges``).

An edge near a cell face leaves only a sliver of one face inside the cell; no Hermite sample lands on it, so the
cell's own fit fails and the read falls back to trilinear, which shows as a dark notch on a crisp rim at close
range. Such cells borrow the planes of the neighbour holding the crease (``find_edges`` pass 3). The gate: 100%
of the crease cells on grid-aligned (on and off a grid line), nearly aligned and diagonal box edges, and on a
knife pocket's convex rim and concave floor and walls, with the surface read near the creases as sharp as in
cells that found their own planes.
"""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import native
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
    """A block with a pentagonal knife pocket in its +z face: (distance, creases, saddles). The pocket is the
    block minus a prism (max of half-spaces: a bound off the surface, like the modeller's knife). The saddles
    are the pocket's top corners, where two convex rim creases meet a concave wall crease: no max or min of 3
    planes is that shape, so the cells round them keep the trilinear read (an edge record's format limit)."""
    ang = np.radians(turn + 72.0 * np.arange(5))
    v = c[:2] + r * np.stack([np.cos(ang), np.sin(ang)], 1)  # pentagon corners (x, y)
    nrm = np.stack([np.cos(ang + np.radians(36)), np.sin(ang + np.radians(36))], 1)
    off = (nrm * v).sum(1)
    top, floor = c[2] + h[2], c[2] + h[2] - depth
    block = _box(c, h)

    def d(p):
        p = np.asarray(p, np.float64)
        prism = np.max(np.concatenate([p[:, :2] @ nrm.T - off, (floor - p[:, 2])[:, None],
                                       (p[:, 2] - top - 1.0)[:, None]], 1), 1)
        return np.maximum(block(p), -prism)

    creases = _box_creases(c, h)
    for i in range(5):
        a, b = v[i], v[(i + 1) % 5]
        creases += [(np.r_[a, top], np.r_[b, top]), (np.r_[a, floor], np.r_[b, floor]),
                    (np.r_[a, floor], np.r_[a, top])]
    return d, creases, [np.r_[x, top] for x in v]


def crease_cells(store: B.BrickStore, creases, skip=(), n: int = 4000) -> np.ndarray:
    """Level-0 cell ids (brick row * 512 + z*64 + y*8 + x) of every cell whose inside a crease passes through,
    sampled densely along each segment, but for the cells within 1.5 cells of a point in ``skip``. A crease on a
    grid plane runs along cell faces, inside no cell: its cells' reads are gated by ``near_crease_error``."""
    L = store.levels[0]
    g = []
    for a, b in creases:
        q = (a + (b - a) * np.linspace(0, 1, n)[:, None] - store.origin) / store.cell
        inside = (np.abs(q - np.round(q)) > 1e-6).all(1)
        g.append(np.floor(q[inside]).astype(np.int64))
    g = np.unique(np.concatenate(g), axis=0)
    for v in skip:
        g = g[np.linalg.norm(store.origin + (g + 0.5) * store.cell - v, axis=1) > 1.5 * store.cell]
    bi = L.find(g >> 3)
    assert (bi >= 0).all()
    loc = g & 7
    return bi * 512 + loc[:, 2] * 64 + loc[:, 1] * 8 + loc[:, 0]


def coverage(store: B.BrickStore, creases, skip=()) -> tuple[int, int]:
    cid = crease_cells(store, creases, skip)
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


def _check(st, dist, creases, grid_aligned=False, skip=()):
    got, want = coverage(st, creases, skip)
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
    dist, creases, saddles = _pocket(c, h, 0.008, 0.004)
    pad = 0.002 if on_grid else 0.00213  # the store's origin is its lower bound: faces on or off grid planes
    st = B.BrickStore.from_distance(dist, (c - h - pad, c + h + pad), cell)
    if on_grid:
        _check(st, dist, creases[:12], grid_aligned=True)
        # the knife's rim lies in the grid-aligned top face, its floor and walls don't
        err, normal = near_crease_error(st, dist, creases[12:], np.random.default_rng(1))
        assert err < 0.025 and normal < 3.0, (err, normal)
    else:
        _check(st, dist, creases, skip=saddles)
    ep = st.levels[0].edge_planes
    assert ((ep[:, 0] & 4) > 0).sum() > 100 and ((ep[:, 0] & 4) == 0).sum() > 100  # concave and convex


@pytest.mark.skipif(not native.has("brick_edges"), reason="orrunfx_core (compiled core) not installed")
def test_compiled_core_borrows_the_same_planes():
    """``brick_edges`` (Rust) has the bits of ``find_edges`` sampling the same program, pass 3 included, on a
    knifed block whose creases sit near cell faces."""
    from splatchar.model.recipe import Recipe

    from orrunfx.unified import sdf_native as S

    nodes = {
        "bx": {"kind": "box", "size": [0.3, 0.24, 0.2], "transform": {"translate": [0.0013, 0.001, 0.0011]}},
        "cut": {"kind": "box", "size": [0.12, 0.1, 0.2], "transform": {"rotate": [0, 0, 2],
                                                                       "translate": [0.0207, 0.0103, 0.0802]}},
        "kn": {"kind": "subtract", "children": ["bx", "cut"]},
    }
    m = Recipe(name="kn", nodes=nodes, root="kn")
    a = B.BrickStore.from_field(m, CELL)
    twin = B.BrickStore.from_distance(S.distance(m), m.bounds(), CELL, lipschitz=m.lipschitz(), use_native=False)
    assert np.array_equal(a.levels[0].edge_cell, twin.levels[0].edge_cell)
    assert np.array_equal(a.levels[0].edge_planes, twin.levels[0].edge_planes)
    # and pass 3 ran: some records are borrowed (the twin without it has fewer)
    calls = []
    orig = B._borrow_planes

    def spy(*args, **kw):
        out = orig(*args, **kw)
        calls.append(len(out[0]))
        return out

    B._borrow_planes = spy
    try:
        B.BrickStore.from_distance(S.distance(m), m.bounds(), CELL, lipschitz=m.lipschitz(), use_native=False)
    finally:
        B._borrow_planes = orig
    assert calls and calls[0] > 10
