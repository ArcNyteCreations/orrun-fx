# SPDX-License-Identifier: GPL-3.0-or-later
"""The unified solid solver's model: plain numpy arrays (vertices, triangles, hinges, tets, springs, pins,
colliders), built from meshes here or from a Newton ModelBuilder's output (``from_newton``) or from a scene (``from_scene``), then coloured and
indexed for the Slang kernels (simkit/shaders/solid.slang). Nothing here needs a GPU."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.tri_edges import paired_sides

K_TRI, K_HINGE, K_TET, K_SPRING = 0, 1, 2, 3
S_PLANE, S_BOX, S_SPHERE, S_CAPSULE, S_FIELD, S_GRID = 0, 1, 2, 3, 4, 5
SHAPE = 24


def shape_record(kind: int, pos=(0, 0, 0), quat=(0, 0, 0, 1), size=(0, 0, 0), vel=(0, 0, 0), angvel=(0, 0, 0),
                 mu: float = -1.0, body: int = -1) -> np.ndarray:
    """One analytic collider: plane (local +z up), box (half extents), sphere (radius), capsule (radius, half
    height along local z). ``mu`` < 0 = the solver's friction; ``body`` >= 0 = gets the reaction (two way)."""
    r = np.zeros(SHAPE, np.float32)
    r[0] = kind
    r[1:4], r[4:8], r[8:11], r[11:14], r[14:17] = pos, quat, size, vel, angvel
    r[17], r[18] = mu, body
    return r


GRID_CELLS = 96  # along a modeled piece's longest side


def distance_grid(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """A closed mesh's signed distance on a grid, as solid.slang ``grid_sdf`` reads it (padded to a multiple of 16)."""
    from ..unified.meshquery import MeshQuery

    lo, hi = points.min(0), points.max(0)
    cell = float((hi - lo).max()) / GRID_CELLS
    lo = lo - 3 * cell
    n = np.ceil((hi - lo) / cell).astype(int) + 4
    at = np.stack(np.meshgrid(*(lo[i] + cell * np.arange(n[i]) for i in range(3)), indexing="ij"), -1).reshape(-1, 3)
    d = MeshQuery(points, tris, "core")(at)
    out = np.zeros(-(-(8 + len(d)) // 16) * 16, np.float32)
    out[:3], out[3], out[4:7], out[8:8 + len(d)] = lo, cell, n, d
    return out


def field_part_records(fields) -> np.ndarray:
    """Field parts (``coupling.interfaces.FieldColliders``) as S_FIELD shape rows: pose, velocity (linear,
    angular about the pose's origin), own-frame box of the stored band, brick store index, contact skin,
    friction. Store ``k`` is ``fields.bricks()[k]`` (pack them with ``simkit.bricks.SimBricks``)."""
    q, qd = fields.transform.numpy().reshape(-1, 7), fields.velocity.numpy().reshape(-1, 6)
    lo, hi = fields.lower.numpy().reshape(-1, 3), fields.upper.numpy().reshape(-1, 3)
    out = np.zeros((fields.count, SHAPE), np.float32)
    for k in range(fields.count):
        out[k] = shape_record(S_FIELD, q[k, :3], q[k, 3:], lo[k], qd[k, :3], qd[k, 3:], mu=fields.friction)
        out[k, 19:22], out[k, 22], out[k, 23] = hi[k], k, fields.thickness
    return out


@dataclass
class SolidModel:
    x: np.ndarray  # (n, 3)
    mass: np.ndarray  # (n,), 0 = kinematic
    v: np.ndarray | None = None
    tri: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int32))
    tri_p: np.ndarray = field(default_factory=lambda: np.zeros((0, 8), np.float32))
    tri_lock: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))  # per triangle (or none): set_lock
    hinge: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.int32))
    hinge_p: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    hinge_q: np.ndarray = field(default_factory=lambda: np.zeros((0, 6), np.float32))
    tet: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.int32))
    tet_p: np.ndarray = field(default_factory=lambda: np.zeros((0, 13), np.float32))
    tet_f: np.ndarray = field(default_factory=lambda: np.zeros((0, 8), np.float32))
    spring: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    spring_p: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    pins: list = field(default_factory=list)  # (vertex, target (3,), stiffness; 0 = hard)
    shapes: np.ndarray = field(default_factory=lambda: np.zeros((0, SHAPE), np.float32))
    grids: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))  # S_GRID shapes' distances, end to end
    self_contact: bool = True
    contact_rest: np.ndarray | None = None  # places rest_min measures between, when they are not x (folded surfaces)
    radius: float = 0.001  # contact offset per side [m]
    # each vertex's own (none above `radius`; None: all have that): towards everything else, towards its own sheet, which sheet
    radii: np.ndarray | None = None
    mu: float = 0.5
    gravity: tuple = (0.0, 0.0, -9.81)
    drag: np.ndarray | None = None  # per vertex linear air drag [N s/m]; None = none

    def __post_init__(self):
        self.x = np.ascontiguousarray(self.x, np.float32).reshape(-1, 3)
        self.mass = np.ascontiguousarray(self.mass, np.float32).ravel()
        self.v = np.zeros_like(self.x) if self.v is None else np.ascontiguousarray(self.v, np.float32).reshape(-1, 3)

    @property
    def n(self) -> int:
        return len(self.x)

    # -- adding pieces ------------------------------------------------------------------------------------------
    def add_vertices(self, x, mass) -> int:
        start = self.n
        self.x = np.concatenate([self.x, np.asarray(x, np.float32).reshape(-1, 3)])
        self.v = np.concatenate([self.v, np.zeros((len(np.asarray(x).reshape(-1, 3)), 3), np.float32)])
        self.mass = np.concatenate([self.mass, np.broadcast_to(np.asarray(mass, np.float32), (len(self.x) - start,))])
        return start

    def set_lock(self, tris, most: float, stiffness: float = 2.0e4) -> None:
        """Triangles ``tris`` stretch as they are until they are ``most`` times their own size in some direction, and hardly
        any further (``stiffness`` [N/m]), as linked rings do."""
        if most <= 0 or stiffness <= 0:
            raise ValueError("a lock needs a size and a stiffness above 0")
        if len(self.tri_lock) != len(self.tri):
            self.tri_lock = np.concatenate([self.tri_lock, np.zeros((len(self.tri) - len(self.tri_lock), 2), np.float32)])
        self.tri_lock[tris] = most, stiffness

    def add_cloth(self, x, tris, density: float, mu: float, lam: float, bend: float, damping: float = 0.0,
                  bend_damping: float = 0.0, rest_x=None, quadratic: bool = False) -> int:
        """A triangle sheet: ``density`` [kg/m^2] lumped to vertices, membrane Lame ``mu``, ``lam`` [N/m],
        bending rigidity ``bend`` = D [N m] (cloth/materials.py). Bending is dihedral hinges (discrete shells,
        DIHEDRAL_C calibrated: the leather cantilever is within 2-4% of the elastica at 1x/10x/100x).
        ``quadratic=True`` uses Bergou et al. 2006's quadratic energy instead (flat rest only): its energy is right
        on cylinders but our structured meshes spread its stiffness unevenly, so a cantilever sags ~40% too far."""
        x = np.asarray(x, np.float64).reshape(-1, 3)
        rest = x if rest_x is None else np.asarray(rest_x, np.float64).reshape(-1, 3)
        tris = np.asarray(tris, np.int64).reshape(-1, 3)
        e1, e2 = rest[tris[:, 1]] - rest[tris[:, 0]], rest[tris[:, 2]] - rest[tris[:, 0]]
        nrm = np.cross(e1, e2)
        twice = _length(nrm)
        area = 0.5 * twice
        # 2D rest frame in the triangle's plane
        u = e1 / _length(e1)[:, None]
        w = np.cross(nrm / twice[:, None], u)
        Dm = np.stack([_dot(e1, u), _dot(e2, u), _dot(e1, w), _dot(e2, w)], 1).reshape(-1, 2, 2)
        Di = np.linalg.inv(Dm).reshape(-1, 4)
        tp = np.concatenate([Di, area[:, None], np.broadcast_to([mu, lam, damping], (len(tris), 3))], 1)
        mass = np.bincount(tris.ravel(), np.repeat(density * area / 3.0, 3), len(x))
        start = self.add_vertices(x, mass)
        self.tri = np.concatenate([self.tri, (tris + start).astype(np.int32)])
        self.tri_p = np.concatenate([self.tri_p, tp.astype(np.float32)])
        h, hp = hinges_of(tris, rest, 0.0, bend_damping)
        if len(h) and quadratic:
            hq = quadratic_bending(h, rest, bend, bend_damping)
            hp[:, 2] = 0.0
            self.hinge = np.concatenate([self.hinge, (h + start).astype(np.int32)])
            self.hinge_p = np.concatenate([self.hinge_p, hp])
            self.hinge_q = np.concatenate([self.hinge_q, hq])
        elif len(h):
            # discrete shells (Grinspun 2003): energy 0.5 c D L^2 / (A1 + A2) angle^2 per hinge. c = DIHEDRAL_C is
            # calibrated against the elastica on our strip/panel meshes (as ZOZO's BEND_SCALE is): the textbook 3
            # double counts curvature on the diagonals of the structured meshes our patterns use
            n = len(rest)
            edge = np.sort(np.stack([tris, tris[:, [1, 2, 0]]], 2).reshape(-1, 2), 1)
            keys, owner = np.unique(edge[:, 0] * n + edge[:, 1], return_inverse=True)
            both = np.bincount(owner, np.repeat(area, 3))  # the area of the faces round each edge
            he = np.sort(h[:, 2:], 1)
            both = both[np.searchsorted(keys, he[:, 0] * n + he[:, 1])]
            hp[:, 2] = DIHEDRAL_C * bend * hp[:, 1].astype(np.float64) / np.maximum(both, 1e-20)
            self.hinge = np.concatenate([self.hinge, (h + start).astype(np.int32)])
            self.hinge_p = np.concatenate([self.hinge_p, hp])
            self.hinge_q = np.concatenate([self.hinge_q, np.zeros((len(h), 6), np.float32)])
        return start

    def add_tets(self, x, tets, density, mu, lam, damping: float = 0.0) -> int:
        """A tet soft solid: Lame ``mu``, ``lam`` [Pa], ``density`` [kg/m^3], each one number or one per tet."""
        x = np.asarray(x, np.float64).reshape(-1, 3)
        tets = np.asarray(tets, np.int64).reshape(-1, 4)
        k = len(tets)
        Dm = np.stack([x[tets[:, c]] - x[tets[:, 0]] for c in (1, 2, 3)], 2)
        vol = np.linalg.det(Dm) / 6.0
        if (vol <= 0).any():
            raise ValueError("tets must be positively oriented")
        cols = [np.broadcast_to(np.asarray(c, np.float64), (k,)) for c in (mu, lam, damping)]
        tp = np.concatenate([np.linalg.inv(Dm).reshape(-1, 9), vol[:, None], np.stack(cols, 1)], 1)
        mass = np.bincount(tets.ravel(), np.repeat(np.broadcast_to(density, (k,)) * vol / 4.0, 4), len(x))
        start = self.add_vertices(x, mass)
        self.tet = np.concatenate([self.tet, (tets + start).astype(np.int32)])
        self.tet_p = np.concatenate([self.tet_p, tp.astype(np.float32)])
        self.tet_f = np.concatenate([self.tet_f, np.zeros((k, 8), np.float32)])
        return start

    def set_fibres(self, tets, direction, muscle, active, shortest=0.6, passive=0.0) -> None:
        """Muscle or tendon fibres in tets ``tets``: rest ``direction`` (k, 3), ``muscle`` number (its activation is
        ``SolidCore.set_activation``), ``active`` and ``passive`` stiffness [Pa], ``shortest`` = the stretch where a
        fully active fibre stops pulling. At rest length it pulls with ``active * (1 - shortest)``."""
        tets = np.asarray(tets, np.int64).ravel()
        d = np.asarray(direction, np.float64).reshape(-1, 3)
        d = d / np.maximum(_length(d), 1e-12)[:, None]
        cols = [np.broadcast_to(np.asarray(c, np.float64), (len(tets),)) for c in (active, shortest, passive, muscle)]
        self.tet_f[tets] = np.concatenate([np.broadcast_to(d, (len(tets), 3)), np.stack(cols, 1), np.zeros((len(tets), 1))], 1)

    def add_spring(self, a: int, b: int, rest: float | None = None, k: float = 0.0, damping: float = 0.0,
                   hard: bool = False) -> int:
        rest = float(np.linalg.norm(self.x[a] - self.x[b])) if rest is None else float(rest)
        self.spring = np.concatenate([self.spring, np.array([[a, b]], np.int32)])
        self.spring_p = np.concatenate([self.spring_p, np.array([[rest, k, damping, 1.0 if hard else 0.0]], np.float32)])
        return len(self.spring) - 1

    def add_pin(self, v: int, target=None, k: float = 0.0) -> int:
        """Hold vertex ``v`` at ``target`` (its position if None); ``k`` = 0 is a hard AVBD pin."""
        self.pins.append((int(v), np.asarray(self.x[v] if target is None else target, np.float32), float(k)))
        return len(self.pins) - 1

    def add_shape(self, rec) -> int:
        self.shapes = np.concatenate([self.shapes, np.asarray(rec, np.float32).reshape(1, SHAPE)])
        return len(self.shapes) - 1


DIHEDRAL_C = float(__import__('os').environ.get('ORRUNFX_DIHEDRAL_C', '1.5'))


def hinges_of(tris: np.ndarray, x: np.ndarray, bend: float, damping: float = 0.0):
    """Interior edges as (opposite 0, opposite 1, edge start, edge end) with rest angle and length (Newton's
    edge layout)."""
    one, two = paired_sides(tris)
    h = np.stack([one[:, 2], two[:, 2], one[:, 0], one[:, 1]], 1)
    prm = np.empty((len(h), 4), np.float32)
    prm[:, 0] = _angles(x, h)
    prm[:, 1] = _length(np.asarray(x[h[:, 3]] - x[h[:, 2]], np.float64))
    prm[:, 2], prm[:, 3] = bend, damping
    return h, prm


def quadratic_bending(h: np.ndarray, x: np.ndarray, bend: float, beta: float = 0.0) -> np.ndarray:
    """Per hinge (o0, o1, a, b): cotangent weights K (hinge order), c = D / (A0 + A1), beta. Energy
    0.5 c |sum K_i x_i|^2 sums to 0.5 D integral of curvature^2 (checked on cylinders: 0.98-1.0 of it)."""
    h = np.asarray(h, np.int64).reshape(-1, 4)
    x = np.asarray(x, np.float64)

    def cot(u, w):
        return _dot(u, w) / np.maximum(_length(np.cross(u, w)), 1e-30)

    p2, p3, p0, p1 = (x[h[:, k]] for k in range(4))  # hinge order: o0, o1, a, b
    e0, e1, e2, e3, e4 = p1 - p0, p2 - p0, p3 - p0, p2 - p1, p3 - p1
    c01, c02, c03, c04 = cot(e0, e1), cot(e0, e2), cot(-e0, e3), cot(-e0, e4)
    area = 0.5 * (_length(np.cross(e0, e1)) + _length(np.cross(e0, e2)))
    out = np.empty((len(h), 6), np.float32)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = -c01 - c03, -c02 - c04, c03 + c04, c01 + c02
    out[:, 4] = bend / np.maximum(area, 1e-20)
    out[:, 5] = beta
    return out


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


def _length(a: np.ndarray) -> np.ndarray:
    return np.sqrt(_dot(a, a))


def _angles(x, h) -> np.ndarray:
    """The dihedral angle of every hinge (rows as ``hinges_of`` gives them); 0 where a face or the edge is flat."""
    x0, x1, x2, x3 = (np.asarray(x[h[:, k]], np.float64) for k in range(4))
    e = x3 - x2
    n1, n2 = np.cross(x2 - x0, x3 - x0), np.cross(x3 - x1, x2 - x1)
    l1, l2, el = _length(n1), _length(n2), _length(e)
    ok = ~((el < 1e-12) | (l1 < 1e-20) | (l2 < 1e-20))
    a, b, e = (v / np.where(ok, l, 1.0)[:, None] for v, l in ((n1, l1), (n2, l2), (e, el)))
    return np.where(ok, np.arctan2(_dot(np.cross(a, b), e), _dot(a, b)), 0.0)


def grid_cloth(nx: int, ny: int, size_x: float, size_y: float, origin=(0, 0, 0), axis: str = "xy"):
    """A regular triangulated sheet (alternating diagonals), vertices row by row along x."""
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    u = i.ravel() * size_x / (nx - 1)
    w = j.ravel() * size_y / (ny - 1)
    x = np.zeros((nx * ny, 3))
    if axis == "xy":
        x[:, 0], x[:, 1] = u, w
    else:  # "xz": hanging
        x[:, 0], x[:, 2] = u, -w
    x += np.asarray(origin, float)
    tris = []
    for jj in range(ny - 1):
        for ii in range(nx - 1):
            a, b, c, d = jj * nx + ii, jj * nx + ii + 1, (jj + 1) * nx + ii, (jj + 1) * nx + ii + 1
            if (ii + jj) % 2 == 0:
                tris += [[a, b, d], [a, d, c]]
            else:
                tris += [[a, b, c], [b, d, c]]
    return x, np.asarray(tris, np.int64)


# -- indexing for the kernels ------------------------------------------------------------------------------------

def adjacency(m: SolidModel):
    """vertex -> (element, kind << 2 | corner) CSR, in a fixed order (by vertex, then kind, element, corner)."""
    rows = []
    for kind, arr in ((K_TRI, m.tri), (K_HINGE, m.hinge), (K_TET, m.tet), (K_SPRING, m.spring)):
        if not len(arr):
            continue
        k = arr.shape[1]
        e = np.repeat(np.arange(len(arr)), k)
        o = np.tile(np.arange(k), len(arr))
        v = arr.ravel()
        ok = v >= 0
        rows.append(np.stack([v[ok], np.full(ok.sum(), kind), e[ok], o[ok]], 1))
    if not rows:
        return np.zeros(m.n + 1, np.int32), np.zeros(1, np.int32), np.zeros(1, np.int32)
    r = np.concatenate(rows)
    r = r[np.lexsort((r[:, 3], r[:, 2], r[:, 1], r[:, 0]))]
    ptr = np.zeros(m.n + 1, np.int64)
    np.add.at(ptr, r[:, 0] + 1, 1)
    return np.cumsum(ptr).astype(np.int32), r[:, 2].astype(np.int32), (r[:, 1] << 2 | r[:, 3]).astype(np.int32)


def edges_of(tri: np.ndarray, n: int):
    """Unique triangle edges (lo, hi) sorted, and the vertex -> edge CSR."""
    if not len(tri):
        return np.zeros((0, 2), np.int32), np.zeros(n + 1, np.int32), np.zeros(1, np.int32)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.sort(e, 1).astype(np.int64)
    key = np.unique(e[:, 0] * n + e[:, 1])
    e = np.stack([key // n, key % n], 1).astype(np.int32)
    v = np.concatenate([e[:, 0], e[:, 1]])
    ids = np.concatenate([np.arange(len(e)), np.arange(len(e))])
    order = np.lexsort((ids, v))
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, v + 1, 1)
    return e, np.cumsum(ptr).astype(np.int32), ids[order].astype(np.int32)


def colour(m: SolidModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy colouring of the vertex graph (every element joins its vertices): no two vertices of a colour share
    an element, so a colour solves in parallel. Returns (vertex ids colour by colour, offsets, counts). Kinematic
    vertices are left out (they never solve)."""
    pairs = []
    for arr in (m.tri, m.hinge, m.tet, m.spring):
        if not len(arr):
            continue
        k = arr.shape[1]
        for a in range(k):
            for b in range(a + 1, k):
                p = arr[:, [a, b]]
                p = p[(p >= 0).all(1)]
                pairs.append(p)
    n = m.n
    if pairs:
        # each vertex's neighbours with a lower id (the ones coloured before it)
        p = np.concatenate(pairs).astype(np.int64)
        key = np.sort(np.maximum(p[:, 0], p[:, 1]) * n + np.minimum(p[:, 0], p[:, 1]))
        key = key[np.r_[True, key[1:] != key[:-1]]]
        ptr = np.searchsorted(key, np.arange(n + 1) * n)
        nb = key % n
    else:
        ptr, nb = np.zeros(n + 1, np.int64), np.zeros(0, np.int64)
    free = m.mass > 0
    at, near, solved = ptr.tolist(), nb.tolist(), free.tolist()
    bit = [0] * n  # each vertex's colour as one bit (0 = none yet)
    for v in range(n):
        if solved[v]:
            used = 0
            for w in near[at[v]:at[v + 1]]:
                used |= bit[w]
            bit[v] = ~used & (used + 1)  # the first colour no neighbour has
    col = np.fromiter((b.bit_length() - 1 for b in bit), np.int64, n)
    ids = np.nonzero(col >= 0)[0]
    order = ids[np.argsort(col[ids], kind="stable")]
    ncol = int(np.max(col)) + 1 if len(ids) else 0
    counts = np.bincount(col[ids], minlength=ncol).astype(np.int32)
    offs = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32) if ncol else np.zeros(0, np.int32)
    return order.astype(np.int32), offs, counts


def from_newton(nm, bend_scale: float | None = None, leave_out=(), buckling=None):
    """A SolidModel from a finalised Newton ``Model`` (the cloth builder's output, read as plain arrays on the host):
    particles, triangles (Newton's rest poses and Lame values), bending edges, springs and pinned particles, and its
    colliders: boxes, spheres, capsules and planes as analytic shapes (``shape_body`` says which body moves each),
    triangle meshes merged into one collider mesh. ``buckling``: per bending edge the share of its stiffness it loses past an
    angle, and that angle [rad]. Returns (model, colliders) with colliders a dict:
    ``shape_ids`` (Newton shape per analytic shape), ``mesh_points``/``mesh_tris``/``mesh_mu`` (merged static meshes, world
    space, and their friction per point, or None; not the Newton shapes ``leave_out``, which the caller moves itself), ``body_meshes`` (Newton shape, body, points in the body's frame: meshes that move
    with a body, such as modeled hardware; each is an analytic shape too, by its distance grid) and ``skipped`` (Newton shapes the unified solver does not take yet, by type name)."""
    import newton

    def host(a):
        return np.asarray(a.numpy()) if hasattr(a, "numpy") else np.asarray(a)

    n = nm.particle_count
    x = host(nm.particle_q).reshape(-1, 3) if n else np.zeros((0, 3))
    mass = host(nm.particle_mass).astype(np.float64) if n else np.zeros(0)
    if n:
        flags = host(nm.particle_flags)
        mass = np.where((flags & int(newton.ParticleFlags.ACTIVE)) == 0, 0.0, mass)
    m = SolidModel(x, mass)
    m.v = host(nm.particle_qd).reshape(-1, 3).astype(np.float32) if n else np.zeros((0, 3), np.float32)
    if nm.tri_count:
        tri = host(nm.tri_indices).reshape(-1, 3)
        poses = host(nm.tri_poses).reshape(-1, 2, 2)
        matl = host(nm.tri_materials).reshape(nm.tri_count, -1)  # ke (mu), ka (lambda), kd, ...
        area = host(nm.tri_areas).reshape(-1)
        m.tri = tri.astype(np.int32)
        m.tri_p = np.stack([poses[:, 0, 0], poses[:, 0, 1], poses[:, 1, 0], poses[:, 1, 1], area,
                            matl[:, 0], matl[:, 1], matl[:, 2]], 1).astype(np.float32)
    if nm.edge_count:
        e = host(nm.edge_indices).reshape(-1, 4)
        rest = host(nm.edge_rest_angle).reshape(-1)
        prop = host(nm.edge_bending_properties).reshape(-1, 2)  # ke, kd
        length = np.linalg.norm(x[e[:, 3]] - x[e[:, 2]], axis=1) if len(e) else np.zeros(0)
        rl = getattr(nm, "edge_rest_length", None)
        if rl is not None:
            length = host(rl).reshape(-1)
        # Newton's edge_ke is 6 D L / (A1 + A2) (cloth_vbd._add_sheet); ours is DIHEDRAL_C D L / (A1 + A2)
        scale = DIHEDRAL_C / 6.0 if bend_scale is None else bend_scale
        keep = (e[:, 0] >= 0) & (e[:, 1] >= 0) & (prop[:, 0] > 0)
        m.hinge = e[keep].astype(np.int32)
        m.hinge_p = np.stack([rest[keep], length[keep], prop[keep, 0] * scale, prop[keep, 1]], 1).astype(np.float32)
        m.hinge_q = np.zeros((int(keep.sum()), 6), np.float32)
        if buckling is not None:
            m.hinge_q[:, :2] = np.asarray(buckling, np.float32).reshape(-1, 2)[keep]
    if nm.spring_count:
        sp = host(nm.spring_indices).reshape(-1, 2)
        m.spring = sp.astype(np.int32)
        m.spring_p = np.stack([host(nm.spring_rest_length), host(nm.spring_stiffness), host(nm.spring_damping),
                               np.zeros(len(sp))], 1).astype(np.float32)
    if n:
        m.radius = float(np.max(host(nm.particle_radius)))
    # colliders
    shapes, shape_ids, skipped = [], [], []
    pts, tris, body_meshes, grids, fric = [], [], [], [], []
    body_q = host(nm.body_q).reshape(-1, 7) if nm.body_count else np.zeros((0, 7))
    st = host(nm.shape_type) if nm.shape_count else np.zeros(0, np.int32)
    sb = host(nm.shape_body) if nm.shape_count else np.zeros(0, np.int32)
    sx = host(nm.shape_transform).reshape(-1, 7) if nm.shape_count else np.zeros((0, 7))
    ss = host(nm.shape_scale).reshape(-1, 3) if nm.shape_count else np.zeros((0, 3))
    mu_all = host(nm.shape_material_mu) if nm.shape_count and hasattr(nm, "shape_material_mu") else None
    G = newton.GeoType
    for i in range(nm.shape_count):
        if i in leave_out:
            continue
        p, q = world_pose(sx[i], body_q[sb[i]] if sb[i] >= 0 else None)
        mu = float(mu_all[i]) if mu_all is not None else -1.0
        kind = int(st[i])
        if kind == int(G.BOX):
            shapes.append(shape_record(S_BOX, p, q, ss[i], mu=mu))
        elif kind == int(G.SPHERE):
            shapes.append(shape_record(S_SPHERE, p, q, (ss[i][0], 0, 0), mu=mu))
        elif kind == int(G.CAPSULE):
            shapes.append(shape_record(S_CAPSULE, p, q, (ss[i][0], ss[i][1], 0), mu=mu))
        elif kind == int(G.PLANE):
            shapes.append(shape_record(S_PLANE, p, q, mu=mu))
        elif kind == int(G.MESH) and sb[i] >= 0:  # a modeled piece riding on a body: moved with it every substep
            src = nm.shape_source[i]
            v = np.asarray(src.vertices, np.float64).reshape(-1, 3) * ss[i]
            lp, lq = np.asarray(sx[i][:3], np.float64), np.asarray(sx[i][3:], np.float64)
            local = v @ quat_matrix(lq).T + lp  # in the body's frame
            body_meshes.append((i, int(sb[i]), local))
            shapes.append(shape_record(S_GRID, p, q, mu=mu))
            shapes[-1][20] = sum(len(g) for g in grids) // 16
            grids.append(distance_grid(v, outward(v, np.asarray(src.indices, np.int64).reshape(-1, 3))))
        elif kind == int(G.MESH) and sb[i] < 0:
            src = nm.shape_source[i]
            v = np.asarray(src.vertices, np.float64).reshape(-1, 3) * ss[i]
            R = quat_matrix(q)
            pts.append(v @ R.T + p)
            fric.append(np.full(len(v), mu, np.float32))
            tris.append(outward(pts[-1], np.asarray(src.indices, np.int64).reshape(-1, 3)) + sum(len(a) for a in pts[:-1]))
            continue
        else:
            skipped.append(str(G(kind).name) + (" on a body" if kind == int(G.MESH) else ""))
            continue
        shape_ids.append(i)
    if shapes:
        m.shapes = np.stack(shapes).astype(np.float32)
    if grids:
        m.grids = np.concatenate(grids)
    cols = {"shape_ids": shape_ids, "skipped": skipped,
            "mesh_points": np.concatenate(pts).astype(np.float32) if pts else None,
            "mesh_mu": np.concatenate(fric) if fric else None,
            "mesh_tris": np.concatenate(tris).astype(np.int32) if tris else None, "body_meshes": body_meshes}
    return m, cols


def from_scene(nm, buckling=None):
    """A SolidModel from a scene's arrays (``solid.build.SceneModel``): points, triangles, bending edges, springs, and its
    colliders: boxes and the ground as analytic shapes, still meshes merged into one collider mesh. ``buckling``: per
    bending edge the share of its stiffness it loses past an angle, and that angle [rad]. Returns (model, colliders) with
    colliders a dict: ``shape_ids`` (the scene's shape per analytic one), ``mesh_points``/``mesh_tris``/``mesh_mu`` (the still
    meshes, world space, and their friction per point, or None) and ``body_meshes`` (shape, body, points in the body's
    frame: meshes that move with a body, such as modeled hardware; each is an analytic shape too, by its distance grid)."""
    from .build import ACTIVE, BOX, MESH, PLANE

    x = np.asarray(nm.particle_q)
    m = SolidModel(x, np.where((np.asarray(nm.particle_flags) & ACTIVE) == 0, 0.0, np.asarray(nm.particle_mass, np.float64)))
    m.v = np.zeros((len(x), 3), np.float32)
    if nm.tri_count:
        m.tri = np.array(nm.tri_indices, np.int32)
        m.tri_p = np.concatenate([nm.tri_poses.reshape(-1, 4), nm.tri_areas[:, None], nm.tri_materials], 1).astype(np.float32)
    if nm.edge_count:
        e, law = np.asarray(nm.edge_indices), np.asarray(nm.edge_law)
        keep = (e[:, 0] >= 0) & (e[:, 1] >= 0) & (law[:, 0] > 0)
        m.hinge = e[keep].astype(np.int32)
        # the scene's stiffness is 6 D L / (A1 + A2) (cloth_scene._add_sheet); ours is DIHEDRAL_C D L / (A1 + A2)
        k = law[keep, 0] * (DIHEDRAL_C / 6.0)
        # a fabric's damping is a share of its stiffness [s]: taken as it is, it would hold thin cloth up like syrup
        m.hinge_p = np.stack([nm.edge_rest[keep], nm.edge_length[keep], k, k * law[keep, 1]], 1).astype(np.float32)
        m.hinge_q = np.zeros((int(keep.sum()), 6), np.float32)
        if buckling is not None:
            m.hinge_q[:, :2] = np.asarray(buckling, np.float32).reshape(-1, 2)[keep]
    if nm.spring_count:
        m.spring = np.array(nm.spring_indices, np.int32)
        m.spring_p = np.concatenate([nm.spring_rest_length[:, None], nm.spring_law, np.zeros((nm.spring_count, 1))], 1).astype(np.float32)
    if len(x):
        m.radii = nm.particle_radii.astype(np.float32)
        m.radius = float(m.radii[:, :2].max())
    shapes, shape_ids, pts, tris, body_meshes, grids, fric = [], [], [], [], [], [], []
    for i, kind in enumerate(nm.shape_kind):
        body, mu = int(nm.shape_body[i]), float(nm.shape_mu[i])
        p, q = world_pose(nm.shape_transform[i], nm.body_q[body] if body >= 0 else None)
        if kind == MESH and body < 0:
            v, f = nm.shape_mesh[i]
            tris.append(outward(v, f) + sum(len(a) for a in pts))
            pts.append(v)
            fric.append(np.full(len(v), mu, np.float32))
            continue
        shapes.append(shape_record({BOX: S_BOX, PLANE: S_PLANE, MESH: S_GRID}[kind], p, q, nm.shape_scale[i] if kind == BOX else (0, 0, 0), mu=mu))
        shape_ids.append(i)
        if kind == MESH:  # it rides on a body: moved with it every substep
            v, f = nm.shape_mesh[i]
            body_meshes.append((i, body, v))
            shapes[-1][20] = sum(len(g) for g in grids) // 16
            grids.append(distance_grid(v, outward(v, f)))
    if shapes:
        m.shapes = np.stack(shapes).astype(np.float32)
    if grids:
        m.grids = np.concatenate(grids)
    return m, {"shape_ids": shape_ids, "body_meshes": body_meshes, "mesh_points": np.concatenate(pts).astype(np.float32) if pts else None,
               "mesh_mu": np.concatenate(fric) if fric else None, "mesh_tris": np.concatenate(tris).astype(np.int32) if tris else None}


def quat_matrix(q) -> np.ndarray:
    """Rotation matrix of a quaternion (x, y, z, w)."""
    x, y, z, w = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def world_pose(local, body) -> tuple[np.ndarray, np.ndarray]:
    """A shape's world position and quaternion from its body-local transform (7: p, q xyzw) and the body's."""
    p, q = np.asarray(local[:3], np.float64), np.asarray(local[3:], np.float64)
    if body is None:
        return p, q
    bp, bq = np.asarray(body[:3], np.float64), np.asarray(body[3:], np.float64)
    return bp + quat_matrix(bq) @ p, quat_mul(bq, q)


def outward(x: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """A closed mesh's triangles wound outwards (the contact's inside/outside test reads the winding): flipped when
    the enclosed volume comes out clearly negative. Meshes that enclose no clear volume (open sheets, a ground
    patch) are left as they are; geometrically closed ones with seams or collapsed poles still count."""
    x = np.asarray(x, np.float64)
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    if not len(t):
        return t
    c = x[t.ravel()].mean(0)
    vol = np.einsum("ij,ij->i", x[t[:, 0]] - c, np.cross(x[t[:, 1]] - c, x[t[:, 2]] - c)).sum() / 6.0
    box = float(np.prod(np.maximum(x[t.ravel()].max(0) - x[t.ravel()].min(0), 1e-9)))
    return t[:, ::-1].copy() if vol < -0.05 * box else t
