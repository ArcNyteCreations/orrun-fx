"""Rigid pieces riding on the unified solid (buckles, rings, clasps, weights): six-DOF bodies coupled to the cloth.

A piece the cloth holds (a buckle at a strap's end) is *ridden*: its six unknowns are part of the cloth's own Newton
solve (solid.slang "Rigid pieces solved with the cloth"), where the held cloth points are points of the piece, not
pins. ``RideSet`` prepares that solve each substep and reads the piece's new pose back. It enters the solve with

- its inertia about where it flies with no cloth,
- points of its surface against the static and moving colliders,
- the cloth's contact push from the substep before, as a force and its secant stiffness (the push grew over about the
  contact radius), so a light piece and the cloth cannot trade ever larger pushes.

Solving cloth and piece in turn instead holds the cloth where the piece would fall to with no cloth: h^2 g off, which
stretches a leather strap with up to 150 times a plastic buckle's weight, the same for a brass one.

A loose piece (nothing holds it; it may lie on cloth or have a strap run through it) takes one block step of the same
potential after the cloth's, with the cloth held still:

    H d = g,   H = M / h^2 + contact stiffness,   g = contact forces + pins given by the caller

Static colliders (ground planes, boxes, spheres, capsules) push it back through sample points (box corners and edge
midpoints, mesh vertices) with an implicit penalty.

Plain numpy on the host: scenes hold a handful of pieces.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import S_BOX, S_CAPSULE, S_GRID, S_PLANE, S_SPHERE, quat_matrix, quat_mul


def skew(r: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


def quat_from_rotvec(w: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.array([0.5 * w[0], 0.5 * w[1], 0.5 * w[2], 1.0]) / np.sqrt(1.0 + 0.25 * a * a)
    s = np.sin(0.5 * a) / a
    return np.array([w[0] * s, w[1] * s, w[2] * s, np.cos(0.5 * a)])


def rotvec_of(q: np.ndarray) -> np.ndarray:
    """The rotation vector of a unit quaternion (x, y, z, w), the short way round."""
    q = q if q[3] >= 0 else -q
    s = float(np.linalg.norm(q[:3]))
    if s < 1e-12:
        return 2.0 * q[:3]
    return q[:3] * (2.0 * np.arctan2(s, q[3]) / s)


@dataclass
class Body:
    """One piece: its origin pose (Newton's body_q convention), centre of mass in its own frame, mass and inertia."""

    index: int  # Newton body
    x: np.ndarray  # origin position
    q: np.ndarray  # orientation (x, y, z, w)
    v: np.ndarray  # centre of mass velocity
    w: np.ndarray  # angular velocity, world
    mass: float
    inertia: np.ndarray  # 3x3, body frame
    com: np.ndarray  # body frame
    kinematic: bool
    samples: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # body-frame points for static contact
    # predicted pose for this substep (pin targets), and the pose at its start
    xp: np.ndarray | None = None
    qp: np.ndarray | None = None
    ridden: bool = False  # solved inside the cloth's Newton step (RideSet)

    def rot(self, q=None) -> np.ndarray:
        return quat_matrix(self.q if q is None else q)

    def centre(self, x=None, q=None) -> np.ndarray:
        return (self.x if x is None else x) + self.rot(q) @ self.com


def box_samples(centre, half, local_q=None) -> np.ndarray:
    """Corners and edge midpoints of a box (in the frame that ``centre`` and ``local_q`` are given in)."""
    s = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                  if (i != 0) + (j != 0) + (k != 0) >= 2], float)
    R = np.eye(3) if local_q is None else quat_matrix(local_q)
    return np.asarray(centre, float) + (s * np.asarray(half, float)) @ R.T


def grid_distance(g: np.ndarray, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance and outward normal to a mesh from its grid (model.distance_grid), as solid.slang ``grid_sdf`` reads it."""
    lo, cell, m = g[:3].astype(float), float(g[3]), g[4:7].astype(int)
    d = g[8:8 + int(np.prod(m))].reshape(m).astype(float)
    at = np.clip(local, lo, lo + cell * (m - 1))
    u = (at - lo) / cell
    i = np.clip(np.floor(u).astype(int), 0, m - 2)
    t = u - i
    c = np.stack([d[i[:, 0] + a, i[:, 1] + b, i[:, 2] + e] for a in (0, 1) for b in (0, 1) for e in (0, 1)], 1).reshape(-1, 2, 2, 2)
    w = np.stack([1.0 - t, t], 2)
    slope = np.array([-1.0, 1.0])
    dist = np.einsum("nabc,na,nb,nc->n", c, w[:, 0], w[:, 1], w[:, 2])
    n = np.stack([np.einsum("nabc,a,nb,nc->n", c, slope, w[:, 1], w[:, 2]), np.einsum("nabc,na,b,nc->n", c, w[:, 0], slope, w[:, 2]),
                  np.einsum("nabc,na,nb,c->n", c, w[:, 0], w[:, 1], slope)], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    past = local - at
    n += past / cell
    return dist + np.linalg.norm(past, axis=1), n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def static_distance(shape: np.ndarray, p: np.ndarray, grids: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance and outward normal of points ``p`` (k, 3) to one static collider. ``grids``: the meshes' (SolidModel.grids)."""
    kind = int(shape[0])
    c, R = shape[1:4].astype(float), quat_matrix(shape[4:8])
    local = (p - c) @ R
    if kind == S_PLANE:
        return local[:, 2], np.broadcast_to(R[:, 2], p.shape).copy()
    if kind == S_SPHERE:
        d = np.linalg.norm(local, axis=1)
        n = local / np.maximum(d, 1e-12)[:, None]
        return d - shape[8], n @ R.T
    if kind == S_CAPSULE:
        z = np.clip(local[:, 2], -shape[9], shape[9])
        rel = local - np.stack([np.zeros_like(z), np.zeros_like(z), z], 1)
        d = np.linalg.norm(rel, axis=1)
        return d - shape[8], (rel / np.maximum(d, 1e-12)[:, None]) @ R.T
    if kind == S_BOX:
        half = shape[8:11].astype(float)
        q = np.abs(local) - half
        out = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(q.max(1), 0.0)
        d = out + inside
        # normal: outside, towards the point from the closest box point; inside, the face of least depth
        clamp = np.clip(local, -half, half)
        n = local - clamp
        ax = np.argmax(q, axis=1)
        for i in np.nonzero(out <= 1e-12)[0]:
            n[i] = 0.0
            n[i, ax[i]] = np.sign(local[i, ax[i]]) or 1.0
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        return d, n @ R.T
    if kind == S_GRID and grids is not None:
        d, n = grid_distance(grids[16 * int(shape[20]):], local)
        return d, n @ R.T
    return np.full(len(p), np.inf), np.zeros_like(p)


class RigidSet:
    """The pieces of one solver, stepped between the cloth's substeps (module docstring)."""

    CONTACT_GAP = 0.0005  # static colliders push from this far out [m]
    FRICTION = 0.5
    contact_radius = 0.002  # the cloth's contact distance (set from the solid model) [m]

    def __init__(self, bodies: list[Body], gravity, statics: np.ndarray, grids: np.ndarray | None = None):
        self.grids = grids
        self.bodies = bodies
        self.gravity = np.asarray(gravity, float)
        self.statics = np.asarray(statics, np.float32).reshape(-1, statics.shape[-1] if statics.size else 1)

    def predict(self, h: float) -> None:
        """Where each body would go with no cloth: the pin targets for this substep (kinematic bodies: as set)."""
        for b in self.bodies:
            if b.kinematic:
                b.xp, b.qp = b.x.copy(), b.q.copy()
                continue
            if b.ridden:
                continue  # RideSet.begin
            c = b.centre() + h * b.v + h * h * self.gravity
            qp = quat_mul(quat_from_rotvec(b.w * h), b.q)
            qp /= np.linalg.norm(qp)
            b.qp = qp
            b.xp = c - quat_matrix(qp) @ b.com

    def solve(self, h: float, pins: list[tuple[int, np.ndarray, np.ndarray, float, np.ndarray]],
              loads: dict[int, tuple]) -> None:
        """One block step per loose dynamic body from its predicted pose. ``pins``: (body, body-frame point, cloth point
        now, rho, lambda) per attached cloth point (held pieces go through ``RideSet`` instead); ``loads``: body ->
        (force, torque about its centre of mass, contact points (m, 3), their forces (m, 3)) from the cloth's contact
        over the substep."""
        by_body: dict[int, list] = {}
        for p in pins:
            by_body.setdefault(p[0], []).append(p)
        for k, b in enumerate(self.bodies):
            if b.ridden:
                continue
            if b.kinematic:
                if b.xp is not None and b.qp is not None:
                    b.x, b.q = b.xp, b.qp
                b.v[:] = 0.0
                b.w[:] = 0.0
                continue
            R = quat_matrix(b.qp)
            c = b.xp + R @ b.com
            Iw = R @ b.inertia @ R.T
            H = np.zeros((6, 6))
            H[:3, :3] = np.eye(3) * b.mass / (h * h)
            H[3:, 3:] = Iw / (h * h)
            g = np.zeros(6)
            for pin in by_body.get(k, ()):
                _, local, xc, rho, lam = pin
                pt = b.xp + R @ local
                r = pt - c
                J = np.hstack([np.eye(3), -skew(r)])
                g += J.T @ (rho * (xc - pt) + lam)  # pulls the body's point towards the cloth's
                H += rho * J.T @ J
            load = loads.get(k)
            if load is not None:
                f, t, pts, fs = load
                g[:3] += f
                g[3:] += t
                # the cloth's contact as a spring: its push grew over about the contact radius, so its stiffness is
                # |f| / r along f (a secant). Implicit here, it stops a light piece and the cloth trading ever larger
                # pushes substep to substep.
                for pt, fi in zip(pts, fs, strict=True):
                    mag = float(np.linalg.norm(fi))
                    if mag <= 0.0:
                        continue
                    nrm = fi / mag
                    Jn = nrm @ np.hstack([np.eye(3), -skew(pt - c)])
                    H += (mag / self.contact_radius) * np.outer(Jn, Jn)
            # static colliders: implicit penalty on the sample points, a few Newton passes with friction by
            # removing the sliding velocity of touching points (Coulomb cone, capped by the normal push)
            d6 = np.linalg.solve(H, g)
            if len(self.statics) and len(b.samples):
                d6 = self._statics(b, h, H, g, d6, c, R)
            dc, dth = d6[:3], d6[3:]
            cn = c + dc
            qn = quat_mul(quat_from_rotvec(dth), b.qp)
            qn /= np.linalg.norm(qn)
            c0 = b.centre()
            b.v = (cn - c0) / h
            b.w = rotvec_of(quat_mul(qn, np.array([-b.q[0], -b.q[1], -b.q[2], b.q[3]]))) / h
            b.q = qn
            b.x = cn - quat_matrix(qn) @ b.com

    def _statics(self, b: Body, h: float, H0, g0, d6, c, R) -> np.ndarray:
        """Static colliders on the sample points: penalty ``k (gap - distance)`` linearised at each pass, with its
        stiffness in H, and lagged Coulomb friction (IPC style: a damper on the point's sliding over the substep,
        as strong as mu times the last pass's normal push allows)."""
        k_pen = 50.0 * b.mass / (h * h)  # stiff against the piece's own inertia
        eps = 1.0e-4  # sliding below this over a substep counts as sticking [m]
        pts0 = b.xp + b.samples @ R.T
        start = b.x + b.samples @ b.rot().T
        r0 = pts0 - c
        Js = [np.hstack([np.eye(3), -skew(r)]) for r in r0]
        fn_last: dict[tuple[int, int], float] = {}
        for _ in range(5):
            H, g = H0.copy(), g0.copy()
            touching = False
            p = pts0 + d6[:3] + np.cross(d6[3:], r0)
            for s_i, sh in enumerate(self.statics):
                dist, n = static_distance(sh, p, self.grids)
                for i in np.nonzero(dist < self.CONTACT_GAP)[0]:
                    touching = True
                    J = Js[i]
                    Jn = n[i] @ J
                    pen = self.CONTACT_GAP - dist[i] + Jn @ d6  # depth at d6 = 0 along this normal
                    g += k_pen * pen * Jn
                    H += k_pen * np.outer(Jn, Jn)
                    fn = fn_last.get((s_i, i), k_pen * max(self.CONTACT_GAP - dist[i], 0.0))
                    fn_last[(s_i, i)] = k_pen * max(self.CONTACT_GAP - dist[i], 0.0)
                    Pt = np.eye(3) - np.outer(n[i], n[i])
                    slide = Pt @ (p[i] - start[i])
                    cf = self.FRICTION * fn / max(float(np.linalg.norm(slide)), eps)
                    Jt = Pt @ J
                    H += cf * (Jt.T @ Jt)
                    g -= cf * (Jt.T @ (Pt @ (pts0[i] - start[i])))
            if not touching:
                return d6
            d6 = np.linalg.solve(H, g)
        return d6


def sym21(a: np.ndarray) -> np.ndarray:
    """The upper triangle of a 6x6 matrix, row by row (solid.slang sym6)."""
    return a[np.triu_indices(6)]


class RideSet:
    """The pieces solved inside the cloth's Newton step: what each substep hands the GPU and takes back."""

    def __init__(self, bodies: list[Body], index: list[int], held: list[tuple[int, int, np.ndarray]]):
        """``index``: the ridden bodies (into ``bodies``); ``held``: (body, cloth vertex, body-frame point)."""
        self.bodies, self.index = bodies, list(index)
        last = {v: (k, p) for k, v, p in held}  # a vertex two pieces hold goes with the later one
        self.counts, body, vertex, local = [], [], [], []
        for row, k in enumerate(self.index):
            b = bodies[k]
            pts = [(v, p - b.com) for v, (kk, p) in sorted(last.items()) if kk == k]
            pts += [(-1, p - b.com) for p in b.samples]
            self.counts.append(len(pts))
            body += [row] * len(pts)
            vertex += [v for v, _ in pts]
            local += [p for _, p in pts]
        self.body, self.vertex = np.array(body, np.int32), np.array(vertex, np.int32)
        self.local = np.array(local, np.float32).reshape(-1, 3)
        self.starts = np.concatenate([[0], np.cumsum(self.counts)[:-1]]) if self.counts else np.zeros(0)
        self.sewn = np.zeros(len(self.index), bool)  # held by a garment with seams: weightless while it is sewn
        self.reset()

    def reset(self) -> None:
        """No history: the next substep's first guess is free flight, and no spring pulls yet."""
        n = len(self.index)
        self.rate = np.zeros((n, 6))  # the last substep's acceleration of the centre and turn
        self.rate_before = np.zeros((n, 6))  # and the one before it
        self.have_rate = np.zeros(n)
        self.push = np.zeros((n, 6))  # the springs' force and torque in the last substep
        self.push_k = np.zeros((n, 21))  # and its stiffness

    def kept(self) -> tuple:
        """What the next substep reads of the ones before it."""
        return self.rate, self.rate_before, self.have_rate, self.push, self.push_k

    def _carried(self, r: int) -> np.ndarray:
        """What of the last acceleration to expect again: the part the substep before it had too, as in a fall, a swing or a
        steady pull. A knock (a prong caught by its hole) is not carried on: expected again, it is answered by a bigger one
        the other way, until the piece jumps out."""
        acc, was = self.rate[r].copy(), self.rate_before[r]
        for part in (slice(0, 3), slice(3, 6)):
            acc[part] *= np.clip(float(acc[part] @ was[part]) / max(float(acc[part] @ acc[part]), 1e-30), 0.0, 1.0)
        return acc

    def begin(self, h: float, gravity: np.ndarray, sewing: bool = False) -> np.ndarray:
        """The pieces' rows for this substep (solid.slang RB_*). ``xp``/``qp`` become where the cloth's contact sees the
        piece: carried on at its last acceleration, so a hanging piece is seen where it hangs."""
        rows = np.zeros((len(self.index), 128), np.float32)
        for r, k in enumerate(self.index):
            b = self.bodies[k]
            g = np.zeros(3) if sewing and self.sewn[r] else gravity
            acc = self._carried(r) if self.have_rate[r] else np.concatenate([g, np.zeros(3)])
            c = b.centre()

            def turned(w, q=b.q):
                out = quat_mul(quat_from_rotvec(w), q)
                return out / np.linalg.norm(out)

            qy, qx = turned(b.w * h), turned(b.w * h + acc[3:] * h * h)
            cx = c + h * b.v + h * h * acc[:3]
            b.qp, b.xp = qx, cx - quat_matrix(qx) @ b.com
            Ry = quat_matrix(qy)
            row = rows[r]
            row[0:3], row[3:7] = c, b.q
            row[7:10], row[10:14] = c + h * b.v + h * h * g, qy
            row[14:17], row[17:21] = cx, qx
            row[21:28] = row[0:7]
            row[35] = b.mass / (h * h)
            row[36:45] = (Ry @ b.inertia @ Ry.T / (h * h)).ravel()
            row[45:51], row[51:72] = self.push[r], self.push_k[r]
            row[72], row[73] = self.starts[r], self.counts[r]
        return rows

    def end(self, h: float, rows: np.ndarray, springs=()) -> None:
        """The solved poses and velocities, and the pull for the next substep of springy ``springs``: (body, body-frame
        point, cloth point now, stiffness, further pull)."""
        for r, k in enumerate(self.index):
            b = self.bodies[k]
            c = rows[r, 21:24].astype(float)
            q = rows[r, 24:28].astype(float)
            q /= np.linalg.norm(q)
            v = (c - rows[r, 0:3].astype(float)) / h
            w = rotvec_of(quat_mul(q, np.array([-b.q[0], -b.q[1], -b.q[2], b.q[3]]))) / h
            self.rate_before[r] = self.rate[r]
            self.rate[r] = np.concatenate([v - b.v, w - b.w]) / h
            self.have_rate[r] = 1.0
            seen = b.centre(b.xp, b.qp)  # the springs act about the centre as it was foreseen
            b.x, b.q, b.v, b.w = c - quat_matrix(q) @ b.com, q, v, w
            self.push[r] = 0.0
            K = np.zeros((6, 6))
            for kk, local, xc, stiff, more in springs:
                if kk == k:
                    pt = b.xp + quat_matrix(b.qp) @ local
                    J = np.hstack([np.eye(3), -skew(pt - seen)])
                    self.push[r] += J.T @ (stiff * (xc - pt) + more)
                    K += stiff * J.T @ J
            self.push_k[r] = sym21(K)
