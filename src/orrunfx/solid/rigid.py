"""Rigid pieces riding on the unified solid (buckles, rings, clasps, weights): six-DOF bodies coupled to the cloth.

Each substep the cloth is solved with its attached points held (hard AVBD pins) where the bodies are predicted to
be; then every body takes one block step of the same incremental potential with the cloth held still:

    H d = g,   H = M / h^2 + sum rho_i J_i^T J_i + contact stiffness,   g = sum J_i^T (rho_i C_i + lambda_i) + F

with ``J_i = [I, -[r_i]x]`` the motion of attachment point ``i`` for a body twist, ``rho``/``lambda`` the pins'
AVBD stiffness and multiplier as the cloth solve left them, ``C_i`` how far the cloth point sits from the body's
point, and ``F`` the cloth's contact push on the body's shapes and meshes plus its weight. This is one
Gauss-Seidel sweep over the coupled system (vertex block descent with the body as one more block, as in AVBD,
Giles et al. 2025): the pins' stiffness is implicit, so a 10 g buckle on stiff leather stays stable at the cloth's
substep. Static colliders (ground planes, boxes, spheres, capsules) push the pieces back through sample points
(box corners and edge midpoints, mesh vertices) with an implicit penalty.

Plain numpy on the host: scenes hold a handful of pieces.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import S_BOX, S_CAPSULE, S_PLANE, S_SPHERE, quat_matrix, quat_mul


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


def static_distance(shape: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance and outward normal of points ``p`` (k, 3) to one static analytic collider."""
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
    return np.full(len(p), np.inf), np.zeros_like(p)


class RigidSet:
    """The pieces of one solver, stepped between the cloth's substeps (module docstring)."""

    CONTACT_GAP = 0.0005  # static colliders push from this far out [m]
    FRICTION = 0.5
    contact_radius = 0.002  # the cloth's contact distance (set from the solid model) [m]

    def __init__(self, bodies: list[Body], gravity, statics: np.ndarray):
        self.bodies = bodies
        self.gravity = np.asarray(gravity, float)
        self.statics = np.asarray(statics, np.float32).reshape(-1, statics.shape[-1] if statics.size else 1)

    def predict(self, h: float) -> None:
        """Where each body would go with no cloth: the pin targets for this substep (kinematic bodies: as set)."""
        for b in self.bodies:
            if b.kinematic:
                b.xp, b.qp = b.x.copy(), b.q.copy()
                continue
            c = b.centre() + h * b.v + h * h * self.gravity
            qp = quat_mul(quat_from_rotvec(b.w * h), b.q)
            qp /= np.linalg.norm(qp)
            b.qp = qp
            b.xp = c - quat_matrix(qp) @ b.com

    def solve(self, h: float, pins: list[tuple[int, np.ndarray, np.ndarray, float, np.ndarray]],
              loads: dict[int, tuple]) -> None:
        """One block step per dynamic body from its predicted pose. ``pins``: (body, body-frame point, cloth point
        now, rho, lambda[, the cloth's 3x3 stiffness there]) per attached cloth point (with the stiffness, lambda is
        taken as the whole pin force, as the cloth solve leaves it); ``loads``: body -> (force, torque about its centre of mass,
        contact points (m, 3), their forces (m, 3)) from the cloth's contact over the substep."""
        by_body: dict[int, list] = {}
        for p in pins:
            by_body.setdefault(p[0], []).append(p)
        for k, b in enumerate(self.bodies):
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
                _, local, xc, rho, lam = pin[:5]
                pt = b.xp + R @ local
                r = pt - c
                J = np.hstack([np.eye(3), -skew(r)])
                if len(pin) > 5:
                    # from the cloth solve: lambda already holds the pin's force at the end of the solve (the last
                    # dual update added rho C), so adding rho C again would count the strap's pull twice
                    force = np.asarray(lam, float)
                else:
                    force = rho * (xc - pt) + lam  # pulls the body's point towards the cloth's
                g += J.T @ force
                # how stiffly the cloth answers when the body moves: the cloth's own stiffness at the held point
                # when the caller knows it, else the pin's penalty. The penalty is far stiffer than the cloth, and
                # one sweep with it makes a light piece as sluggish as a heavy one (rho h^2 of extra mass), so a
                # buckle on a strap swings down and on until it tears through the cloth.
                K = pin[5] if len(pin) > 5 else rho * np.eye(3)
                H += J.T @ K @ J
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
                dist, n = static_distance(sh, p)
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
