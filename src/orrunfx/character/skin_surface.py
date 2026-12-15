# SPDX-License-Identifier: GPL-3.0-or-later
"""C1: a character's rest skin as a smooth surface that brick stores are baked from (docs/characters/C1.md).

A family member is a mesh on the species topology (MHR: 2,461 points bundled, more with the MHR assets). Baked as
it is into 0.25 mm hero bricks, its flat triangles would show. So the skin is the member mesh's **interpolating
Loop surface**: the control points are solved so that the Loop limit surface passes exactly through the member's
vertices (Loop 1987 limit stencil, one sparse solve), subdivided ``levels`` times and pushed to the limit. That is
a smooth (C2 away from extraordinary vertices) surface that keeps the member's shape where the mesh says it is,
instead of shrinking fingers the way plain Loop does. Bricks are baked from the exact distance to its triangles
(:class:`MeshDistance`, Warp's BVH, the method FR3's exact mesh import uses), never from splats.

Everything a vertex carries (skin weights, the species' face-region masks) rides through the same linear stencils
(``SkinSurface.carry``), so every surface point knows its bones and regions without a second fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.limits import index32

HAND_JOINTS = ("wrist", "wrist_twist", "thumb", "index", "middle", "ring", "pinky")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


# -- Loop subdivision as sparse stencils ----------------------------------------------------------------------------
def _edges(faces: np.ndarray):
    """Unique edges (E, 2), each face's three edge ids (F, 3) for edges (a,b), (b,c), (c,a), and per edge the two
    opposite vertices (E, 2). The mesh must be closed and manifold (every edge in exactly two faces)."""
    f = np.asarray(faces, np.int64)
    he = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1).reshape(-1, 2)
    opp = f[:, [2, 0, 1]].reshape(-1)
    key = np.sort(he, 1)
    uniq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    if (cnt != 2).any():
        raise ValueError("the skin mesh must be closed and manifold (every edge in exactly two triangles)")
    order = np.argsort(inv, kind="stable")
    o = opp[order].reshape(-1, 2)
    return uniq, inv.reshape(-1, 3), o


def _beta(n: np.ndarray) -> np.ndarray:
    return (5.0 / 8.0 - (3.0 / 8.0 + 0.25 * np.cos(2 * np.pi / n)) ** 2) / n


def _adjacency(nv: int, edges: np.ndarray):
    from scipy import sparse

    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    a = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(nv, nv))
    return a, np.asarray(a.sum(1)).ravel()


def loop_step(nv: int, faces: np.ndarray):
    """One Loop subdivision step as a sparse matrix S ((nv + E) x nv: new points = S @ old points) and the new
    triangles (4 per old one)."""
    from scipy import sparse

    edges, fe, opp = _edges(faces)
    ne = len(edges)
    adj, val = _adjacency(nv, edges)
    b = _beta(val)
    old = sparse.diags(1.0 - val * b) + sparse.diags(b) @ adj
    rows = np.repeat(np.arange(ne), 4)
    cols = np.stack([edges[:, 0], edges[:, 1], opp[:, 0], opp[:, 1]], 1).ravel()
    w = np.tile([3 / 8, 3 / 8, 1 / 8, 1 / 8], ne)
    new = sparse.csr_matrix((w, (rows, cols)), shape=(ne, nv))
    s = sparse.vstack([old, new]).tocsr()
    f = np.asarray(faces, np.int64)
    e = fe + nv
    tris = np.concatenate([
        np.stack([f[:, 0], e[:, 0], e[:, 2]], 1),
        np.stack([f[:, 1], e[:, 1], e[:, 0]], 1),
        np.stack([f[:, 2], e[:, 2], e[:, 1]], 1),
        np.stack([e[:, 0], e[:, 1], e[:, 2]], 1),
    ])
    return s, tris


def loop_limit(nv: int, faces: np.ndarray):
    """The Loop limit-position stencil (nv x nv): limit = (1 - n chi) v + chi sum(neighbours),
    chi = 1 / (3 / (8 beta) + n)."""
    from scipy import sparse

    edges, _fe, _opp = _edges(faces)
    adj, val = _adjacency(nv, edges)
    chi = 1.0 / (3.0 / (8.0 * _beta(val)) + val)
    return (sparse.diags(1.0 - val * chi) + sparse.diags(chi) @ adj).tocsr()


@dataclass
class SkinSurface:
    """The smooth skin: ``points``/``faces`` (the subdivided limit surface); ``stencil``, the sparse subdivision
    and limit map from control points to its points; ``control``, the LU factors that turn the member's vertices
    into the control points whose limit surface passes through them."""

    points: np.ndarray
    faces: np.ndarray
    stencil: Any  # scipy sparse (n_points x n_member_vertices)
    control: Any  # scipy SuperLU of the member mesh's limit stencil
    control_faces: np.ndarray

    @classmethod
    def from_mesh(cls, points: np.ndarray, faces: np.ndarray, levels: int = 3) -> SkinSurface:
        """The interpolating Loop surface of a closed triangle mesh, ``levels`` subdivisions deep."""
        from scipy import sparse
        from scipy.sparse.linalg import splu

        f = np.asarray(faces, np.int64)
        nv = len(points)
        lu = splu(loop_limit(nv, f).tocsc())
        m = sparse.identity(nv, format="csr")
        tris, n = f, nv
        for _ in range(levels):
            s, tris = loop_step(n, tris)
            m = (s @ m).tocsr()
            n = s.shape[0]
        m = (loop_limit(n, tris) @ m).tocsr()
        out = cls(np.zeros((n, 3)), tris, m, lu, f)
        out.points = out.moved(points)
        return out

    def carry(self, values: np.ndarray) -> np.ndarray:
        """Per-vertex values of the member mesh (V, ...) at the surface's points, by plain Loop (approximating:
        smooth and never overshooting, so weights and masks stay in their range)."""
        v = np.asarray(values, np.float64)
        return np.asarray(self.stencil @ v.reshape(len(v), -1)).reshape((self.stencil.shape[0],) + v.shape[1:])

    def moved(self, new_points: np.ndarray) -> np.ndarray:
        """The interpolating surface's points for member vertices ``new_points`` (same topology)."""
        c = self.control.solve(np.asarray(new_points, np.float64))
        return np.asarray(self.stencil @ c)


# -- exact distance to the skin -------------------------------------------------------------------------------------
class MeshDistance:
    """Exact signed distance to a closed triangle mesh, with the closest face and barycentrics, on Warp's BVH (sign
    from the angle-weighted pseudo-normal, exact for a closed manifold). Callable as ``distance(p) -> (m,)``."""

    def __init__(self, points: np.ndarray, faces: np.ndarray, device: str | None = None):
        import warp as wp

        self.device = device or ("cuda" if wp.is_cuda_available() else "cpu")
        self.points = np.asarray(points, np.float64)
        self.faces = np.asarray(faces, np.int64)
        self._mesh = wp.Mesh(points=wp.array(self.points.astype(np.float32), dtype=wp.vec3, device=self.device),
                             indices=wp.array(index32(self.faces, "skin surface faces", ravel=True), dtype=int,
                                                device=self.device))
        self.big = float(np.max(self.points.max(0) - self.points.min(0)) * 4 + 1.0)

    def query(self, p: np.ndarray, batch: int = 4_000_000):
        """(signed distance, face, barycentrics (m, 3)) at points ``p`` (m, 3)."""
        import warp as wp

        p = np.asarray(p, np.float64).reshape(-1, 3)
        d = np.empty(len(p), np.float64)
        face = np.empty(len(p), np.int64)
        bary = np.empty((len(p), 3), np.float64)
        k = _kernel()
        for s in range(0, len(p), batch):
            q = wp.array(p[s:s + batch].astype(np.float32), dtype=wp.vec3, device=self.device)
            n = q.shape[0]
            od = wp.empty(n, dtype=float, device=self.device)
            of = wp.empty(n, dtype=int, device=self.device)
            ouv = wp.empty(n, dtype=wp.vec2, device=self.device)
            wp.launch(k, dim=n, inputs=[self._mesh.id, q, self.big, od, of, ouv], device=self.device)
            d[s:s + n] = od.numpy()
            face[s:s + n] = of.numpy()
            uv = ouv.numpy().astype(np.float64)
            bary[s:s + n] = np.stack([uv[:, 0], uv[:, 1], 1 - uv[:, 0] - uv[:, 1]], 1)
        # float32 BVH, float64 refinement of the distance to the face it found (sub-micrometre at 2 m)
        tri = self.points[self.faces[face]]
        cp = np.einsum("mk,mkc->mc", bary, tri)
        d = np.sign(d) * np.linalg.norm(p - cp, axis=1)
        return d, face, bary

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return self.query(p)[0]

    def closest(self, p: np.ndarray):
        """Closest surface points, their faces and barycentrics."""
        _d, face, bary = self.query(p)
        return np.einsum("mk,mkc->mc", bary, self.points[self.faces[face]]), face, bary


_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        import warp as wp

        @wp.kernel
        def skin_distance_kernel(mesh: wp.uint64, q: wp.array(dtype=wp.vec3), big: float,
                                 out_d: wp.array(dtype=float), out_f: wp.array(dtype=int),
                                 out_uv: wp.array(dtype=wp.vec2)):
            i = wp.tid()
            p = q[i]
            r = wp.mesh_query_point_sign_normal(mesh, p, big)
            if r.result:  # ty: ignore[missing-attribute]
                cp = wp.mesh_eval_position(mesh, r.face, r.u, r.v)  # ty: ignore[missing-attribute]
                out_d[i] = r.sign * wp.length(p - cp)  # ty: ignore[missing-attribute]
                out_f[i] = r.face  # ty: ignore[missing-attribute]
                out_uv[i] = wp.vec2(r.u, r.v)  # ty: ignore[missing-attribute]
            else:
                out_d[i] = big
                out_f[i] = 0
                out_uv[i] = wp.vec2(0.0, 0.0)

        _KERNEL = skin_distance_kernel
    return _KERNEL


# -- the character's rest skin and its anatomy -----------------------------------------------------------------------
@dataclass
class Probe:
    """Points on the skin with the smooth surface's face and barycentrics there."""

    p: np.ndarray
    face: np.ndarray
    bary: np.ndarray

    def __len__(self) -> int:
        return len(self.p)


@dataclass
class CharacterSource:
    """Everything C1 bakes a character from: its smooth rest skin, joints and skin weights, region masks, and its
    skin traits. Build one with :func:`source_from_family` (a family member) or :meth:`from_arrays`."""

    name: str
    mesh_points: np.ndarray  # (V, 3) the member mesh, package frame (metres, Z up, -Y front)
    mesh_faces: np.ndarray
    joint_names: list[str]
    joints: np.ndarray  # (J, 3) rest joint positions
    weights: np.ndarray  # (V, J) dense skin weights (rows sum to 1)
    masks: dict[str, np.ndarray] = field(default_factory=dict)  # species face regions (V,), "lips", "ears", ...
    traits: dict = field(default_factory=dict)  # resolved trait values (melanin, eumelanin, undertone, ...)
    modifiers: dict = field(default_factory=dict)  # age, sex, weight, fitness, frailty
    seed: int = 0
    levels: int = 3
    _surface: SkinSurface | None = None
    _distance: MeshDistance | None = None
    _vn: np.ndarray | None = None

    @classmethod
    def from_arrays(cls, name, points, faces, joint_names, joints, joint_indices, joint_weights, **kw):
        v = len(points)
        w = np.zeros((v, len(joint_names)))
        ji = np.asarray(joint_indices, np.int64).reshape(v, -1)
        jw = np.asarray(joint_weights, np.float64).reshape(v, -1)
        np.add.at(w, (np.repeat(np.arange(v), ji.shape[1]), ji.ravel()), jw.ravel())
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
        return cls(name, np.asarray(points, np.float64), np.asarray(faces, np.int64), list(joint_names),
                   np.asarray(joints, np.float64), w, **kw)

    @property
    def surface(self) -> SkinSurface:
        if self._surface is None:
            self._surface = SkinSurface.from_mesh(self.mesh_points, self.mesh_faces, self.levels)
        return self._surface

    @property
    def distance(self) -> MeshDistance:
        if self._distance is None:
            s = self.surface
            self._distance = MeshDistance(s.points, s.faces)
        return self._distance

    @property
    def vertex_normals(self) -> np.ndarray:
        """Area-weighted unit normals of the smooth surface's points."""
        if getattr(self, "_vn", None) is None:
            s = self.surface
            v = s.points[s.faces]
            fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
            vn = np.zeros_like(s.points)
            for k in range(3):
                np.add.at(vn, s.faces[:, k], fn)
            self._vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)
        return np.asarray(self._vn)

    def surface_normals(self, p: np.ndarray) -> np.ndarray:
        """Smooth outward unit normals of the skin at its closest points to ``p``."""
        s = self.surface
        _cp, face, bary = self.distance.closest(p)
        n = np.einsum("mk,mkc->mc", bary, self.vertex_normals[s.faces[face]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    def joint(self, name: str) -> np.ndarray:
        return self.joints[self.joint_names.index(name)]

    def has(self, name: str) -> bool:
        return name in self.joint_names

    def probe(self, p: np.ndarray, face: np.ndarray | None = None, bary: np.ndarray | None = None) -> Probe:
        """Where points ``p`` sit on the skin (closest face and barycentrics), found once and reused by every
        per-vertex lookup; pass ``face``/``bary`` when the points were made on the surface's own triangles."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        if face is None:
            _cp, face, bary = self.distance.closest(p)
        return Probe(p, np.asarray(face, np.int64), np.asarray(bary, np.float64))

    def at_surface(self, p, values: np.ndarray) -> np.ndarray:
        """Per-member-vertex ``values`` (V, ...) interpolated at the skin points of ``p`` (points or a Probe)."""
        pr = p if isinstance(p, Probe) else self.probe(p)
        s = self.surface
        v = np.asarray(values, np.float64)
        flat = v.reshape(len(v), -1)
        tri = s.faces[pr.face]  # carry only the rows the probe touches
        rows, inv = np.unique(tri, return_inverse=True)
        sv = np.asarray(s.stencil[rows] @ flat)
        out = np.einsum("mk,mkc->mc", pr.bary, sv[inv.reshape(tri.shape)])
        return out.reshape((len(pr.p),) + v.shape[1:])

    def group_weight(self, p, prefixes: tuple[str, ...], side: str = "") -> np.ndarray:
        """How much of the skin at ``p`` (points or a Probe) the joints named ``<side>_<prefix>...`` move."""
        cols = [j for j, n in enumerate(self.joint_names)
                if any(n.startswith(f"{side}_{x}" if side else x) for x in prefixes)]
        if not cols:
            return np.zeros(len(p.p if isinstance(p, Probe) else p))
        return np.clip(self.at_surface(p, self.weights[:, cols].sum(1)), 0, 1)

    # -- frames for the hero stores ------------------------------------------------------------------------------
    def hand_frame(self, side: str):
        """A rest frame for one hand: x along the hand (wrist to middle knuckle), y across the palm (thumb side
        positive for the right hand as for the left, mirrored), z out of the back of the hand. Returns (origin,
        3x3 rows = axes)."""
        w = self.joint(f"{side}_wrist")
        mid = self.joint(f"{side}_middle1")
        idx, pinky = self.joint(f"{side}_index1"), self.joint(f"{side}_pinky1")
        x = _unit(mid - w)
        y = idx - pinky
        y = _unit(y - x * (y @ x))
        z = np.cross(x, y)
        # the back of the hand faces away from the palm: the side the skin's mean normal points at over the dorsum
        return w, np.stack([x, y, z])

    def palm_normal(self, side: str) -> np.ndarray:
        """Unit normal pointing out of the palm (decided from the skin: the palm is on the thumb's flexion side).
        The thumb tip sits on the palm side of the index-pinky line in a rest A-pose."""
        _o, ax = self.hand_frame(side)
        thumb = self.joint(f"{side}_thumb3") if self.has(f"{side}_thumb3") else self.joint(f"{side}_thumb2")
        w = self.joint(f"{side}_wrist")
        s = np.sign((thumb - w) @ ax[2]) or 1.0
        return ax[2] * s

    def head_frame(self):
        """Rest head frame: x left, y back (MHR's -Y is front), z up, at the head joint."""
        return self.joint("c_head"), np.eye(3)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / max(np.linalg.norm(v), 1e-12)


def source_from_family(fam, mid: str, levels: int = 3) -> CharacterSource:
    """A family member as a C1 source: its rest body (traits and sliders applied), its refitted joints and the
    species' skin weights and region masks, and its resolved traits."""
    from splatchar.family.export import refit_joints

    sp = fam.species
    if sp.rig is None:
        raise ValueError(f"the {sp.name} species has no rig")
    pts = fam.body(mid)
    rig = sp.rig
    bind = refit_joints(rig["bind"], rig["parents"], rig["joint_indices"], rig["joint_weights"], sp.base, pts)
    m = fam.members[mid]
    vals = fam.resolve()[mid]["values"]
    return CharacterSource.from_arrays(
        m.name or mid, pts, sp.faces, rig["joints"], np.asarray(bind)[:, :3, 3], rig["joint_indices"],
        rig["joint_weights"], masks={k: np.asarray(v, np.float64) for k, v in sp.masks.items()},
        traits={k: np.asarray(v) for k, v in vals.items() if np.asarray(v).size < 64},
        modifiers=dict(m.modifiers), seed=int(m.seed) if hasattr(m, "seed") else 0, levels=levels)
