# SPDX-License-Identifier: GPL-3.0-or-later
"""Physical mode: the rig's own joints as an articulated rigid-body sim (XPBD, Müller et al. 2020).

The same joints that pose the rig hold it here. Each body gets its mass, centre and inertia from its part of the
field (``deform.Bodies``), and every joint becomes constraints between two bodies:

- a hinge keeps its anchors together and its axes lined up; a slider keeps the child on its axis and unturned;
  a ball keeps the anchors together; fixed keeps both; a screw turns and slides together (``lead``);
- a **motor** (a PD drive with no give, stopped by ``motor.limit``: N m for turning joints, N for sliding ones)
  pulls each joint the animation sets to its keyed value at that moment. A motor that needs more than its limit
  holds what it can: the joint lags and, after ``STALL_TIME`` seconds off its target, reads **stalled**;
- a piston pushes its two ends to its keyed length (its force limited the same way) and the joints it solves
  turn freely, so the boom rises because the ram pushes it, as on the machine; a pin closes its loop;
- gears, belts and racks turn their driven joint from the driver's measured angle;
- a joint whose force passes ``break.force`` (or torque ``break.torque``) **breaks**: its constraints go and the
  parts part along their owner seams.

Falling rocks are spheres that land on the parts' exact fields (each body's own distance, in its rest frame) and
on the floor. At rest, physical equals kinematic: the motors hold the keyed pose against gravity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import solve as K
from . import spec as S
from .deform import Bodies

GRAVITY = np.array([0.0, 0.0, -9.81])
STALL_TIME = 0.1  # s off target with the motor at its limit before a joint reads stalled
STALL_ANGLE = np.radians(0.5)
STALL_TRAVEL = 0.002  # m
ROCK_DENSITY = 2600.0
FRICTION = 0.6
MAX_PUSH = 3.0  # m/s a contact may add to a rock in one substep


# -- quaternions (w, x, y, z) -------------------------------------------------------------------------------
def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])  # fmt: skip


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qmat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def qfrom(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 1e-12))
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q, np.float64)
    return q / np.linalg.norm(q)


def rotvec(R: np.ndarray) -> np.ndarray:
    """Axis times angle (radians) of a rotation matrix."""
    q = qfrom(R)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return np.zeros(3)
    return q[1:] / s * 2.0 * np.arctan2(s, q[0])


# -- bodies -------------------------------------------------------------------------------------------------
@dataclass
class Body:
    name: str
    inv_mass: float
    inv_I: np.ndarray  # rest frame
    c0: np.ndarray  # centre of mass, rest
    x: np.ndarray
    q: np.ndarray
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    w: np.ndarray = field(default_factory=lambda: np.zeros(3))
    x_prev: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q_prev: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0]))
    R: np.ndarray = field(default_factory=lambda: np.eye(3))

    def world(self, p_rest) -> np.ndarray:
        return self.R @ (np.asarray(p_rest, np.float64) - self.c0) + self.x

    def inv_I_world(self) -> np.ndarray:
        return self.R @ self.inv_I @ self.R.T

    def transform(self) -> K.Xf:
        return self.R, self.x - self.R @ self.c0

    def sync(self) -> None:
        self.R = qmat(self.q)


class _World(Body):
    def world(self, p_rest) -> np.ndarray:
        return np.asarray(p_rest, np.float64)


def _world_body() -> Body:
    b = _World(S.WORLD, 0.0, np.zeros((3, 3)), np.zeros(3), np.zeros(3), np.array([1.0, 0, 0, 0]))
    return b


def _prev_world(b: Body, p_rest) -> np.ndarray:
    """Where rest point ``p_rest`` of body ``b`` was at the start of the substep."""
    if isinstance(b, _World):
        return np.asarray(p_rest, np.float64)
    return qmat(b.q_prev) @ (np.asarray(p_rest, np.float64) - b.c0) + b.x_prev


def _w_pos(b: Body, r: np.ndarray, n: np.ndarray) -> float:
    if b.inv_mass == 0.0:
        return 0.0
    rn = np.cross(r, n)
    return b.inv_mass + float(rn @ b.inv_I_world() @ rn)


def _w_ang(b: Body, n: np.ndarray) -> float:
    if b.inv_mass == 0.0:
        return 0.0
    return float(n @ b.inv_I_world() @ n)


def _rotate(b: Body, dphi: np.ndarray) -> None:
    if b.inv_mass == 0.0:
        return
    b.q = b.q + 0.5 * qmul(np.array([0.0, *dphi]), b.q)
    b.q /= np.linalg.norm(b.q)
    b.sync()


def positional(
    b1: Body,
    b2: Body,
    p1: np.ndarray,
    p2: np.ndarray,
    D: np.ndarray,
    alpha: float,
    h: float,
    lam: float = 0.0,
    cap: float = 0.0,
) -> tuple[float, bool]:
    """Move b1 (at world point p1) by its share of D, and b2 (at p2) the other way. ``alpha`` compliance (m/N),
    ``cap`` the most force (N, 0 none). Answers (the new multiplier, whether the cap held it back)."""
    c = float(np.linalg.norm(D))
    if c < 1e-12:
        return lam, False
    n = D / c
    r1, r2 = p1 - b1.x, p2 - b2.x
    w = _w_pos(b1, r1, n) + _w_pos(b2, r2, n)
    at = alpha / (h * h)
    if w + at <= 0:
        return lam, False
    dl = (c - at * lam) / (w + at)
    capped = False
    if cap > 0:
        new = float(np.clip(lam + dl, -cap * h * h, cap * h * h))
        capped = abs(new - (lam + dl)) > 1e-15
        dl = new - lam
    p = dl * n
    if b1.inv_mass:
        b1.x = b1.x + p * b1.inv_mass
        _rotate(b1, b1.inv_I_world() @ np.cross(r1, p))
    if b2.inv_mass:
        b2.x = b2.x - p * b2.inv_mass
        _rotate(b2, -(b2.inv_I_world() @ np.cross(r2, p)))
    return lam + dl, capped


def angular(b1: Body, b2: Body, phi: np.ndarray, alpha: float, h: float, lam: float = 0.0, cap: float = 0.0
            ) -> tuple[float, bool]:  # fmt: skip
    """Turn b1 by its share of rotation vector ``phi`` and b2 the other way (``cap`` the most torque, N m)."""
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        return lam, False
    n = phi / th
    w = _w_ang(b1, n) + _w_ang(b2, n)
    at = alpha / (h * h)
    if w + at <= 0:
        return lam, False
    dl = (th - at * lam) / (w + at)
    capped = False
    if cap > 0:
        new = float(np.clip(lam + dl, -cap * h * h, cap * h * h))
        capped = abs(new - (lam + dl)) > 1e-15
        dl = new - lam
    p = dl * n
    _rotate(b1, b1.inv_I_world() @ p)
    _rotate(b2, -(b2.inv_I_world() @ p))
    return lam + dl, capped


def _perp(u: np.ndarray) -> np.ndarray:
    v = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
    return v / np.linalg.norm(v)


def _signed_angle(a: np.ndarray, b: np.ndarray, axis: np.ndarray) -> float:
    return float(np.arctan2(np.cross(a, b) @ axis, a @ b))


# -- the sim ---------------------------------------------------------------------------------------------------
@dataclass
class Settings:
    substeps: int = 16
    project: bool = True  # put the parts back exactly on their joints after each frame (positions only)
    gravity: bool = True
    floor: float | None = 0.0  # rocks land here (None: no floor)
    rocks: list = field(default_factory=list)  # [{"centre": [x,y,z], "radius": r, "velocity": [..], "at": frame}]
    start: float = 0.0

    @staticmethod
    def of(d: dict | None) -> Settings:
        d = dict(d or {})
        s = Settings()
        if "substeps" in d:
            s.substeps = int(np.clip(int(d["substeps"]), 1, 200))
        if "project" in d:
            s.project = bool(d["project"])
        if "gravity" in d:
            s.gravity = bool(d["gravity"])
        if "floor" in d:
            s.floor = None if d["floor"] is None else float(d["floor"])
        if "start" in d:
            s.start = float(d["start"])
        rocks = d.get("rocks") or []
        if not isinstance(rocks, list) or len(rocks) > 500:
            raise S.RigError("rocks must be a list (at most 500)")
        for i, r in enumerate(rocks):
            if not isinstance(r, dict) or "centre" not in r or "radius" not in r:
                raise S.RigError(f"rock {i + 1}: needs a centre and a radius")
            if float(r["radius"]) <= 0:
                raise S.RigError(f"rock {i + 1}: radius must be above 0")
        s.rocks = rocks
        return s


@dataclass
class Rock:
    x: np.ndarray
    v: np.ndarray
    r: float
    inv_mass: float
    at: float
    x_prev: np.ndarray = field(default_factory=lambda: np.zeros(3))
    live: bool = False


class Sim:
    """One run of a rig in Physical mode. ``step_frame(target_pose_next)`` advances one frame."""

    def __init__(self, rig: dict, solver: K.Solver, bodies: Bodies, pose0: K.Pose, settings: Settings,
                 fps: float = 24.0):  # fmt: skip
        self.rig, self.solver, self.geo, self.st, self.fps = rig, solver, bodies, settings, fps
        self.world = _world_body()
        visual = {j.get(k) for j in rig["joints"] if j["kind"] == "piston" for k in ("barrel", "rod")} - {None}
        self.visual = visual
        self.bodies: dict[str, Body] = {}
        for name in rig["bodies"]:
            if name in visual:
                continue
            m = bodies.mass[name]
            I = bodies.inertia[name]
            R, t = pose0.transform(name)
            c0 = bodies.com[name]
            b = Body(name, 1.0 / m, np.linalg.inv(I), c0, R @ c0 + t, qfrom(R))
            b.sync()
            self.bodies[name] = b
        self.broken: set[str] = set()
        self.stall: dict[str, float] = {}  # joint -> seconds off target at its limit
        self.forces: dict[str, float] = {}
        self.turns: dict[str, float] = {jid: float(np.radians(float(v))) for jid, v in pose0.values.items()
                                        if self.solver.by_id[jid]["kind"] in ("hinge", "screw")
                                        and isinstance(v, (int, float))}  # fmt: skip
        self.capped: dict[str, bool] = {}
        self.err: dict[str, float] = {}
        self.target = dict(pose0.values)
        self.frame = settings.start
        self.rocks = []
        for r in settings.rocks:
            rad = float(r["radius"])
            m = ROCK_DENSITY * 4.0 / 3.0 * np.pi * rad**3 * float(r.get("density_scale", 1.0))
            self.rocks.append(Rock(np.asarray(r["centre"], np.float64), np.asarray(r.get("velocity", (0, 0, 0)),
                                                                                    np.float64), rad, 1.0 / m,
                                   float(r.get("at", settings.start))))  # fmt: skip
        self.loop_err = 0.0

    def body(self, name: str) -> Body:
        return self.world if name == S.WORLD else self.bodies[name]

    # -- one frame -------------------------------------------------------------------------------------------
    def step_frame(self, target_next: K.Pose) -> None:
        n = self.st.substeps
        h = 1.0 / self.fps / n
        t0, t1 = dict(self.target), dict(target_next.values)
        for k in range(n):
            s = (k + 1) / n
            goal = {jid: K._lerp(t0[jid], t1[jid], s) for jid in t1 if jid in t0}
            self._substep(h, goal)
        if self.st.project:
            self.project(goal if n else {})
        self.target = t1
        self.frame += 1

    def _substep(self, h: float, goal: dict) -> None:
        g = GRAVITY if self.st.gravity else np.zeros(3)
        for b in self.bodies.values():
            b.x_prev, b.q_prev = b.x.copy(), b.q.copy()
            b.v = b.v + h * g
            b.x = b.x + h * b.v
            b.q = b.q + 0.5 * h * qmul(np.array([0.0, *b.w]), b.q)
            b.q /= np.linalg.norm(b.q)
            b.sync()
        now = self.frame + 0.0
        for r in self.rocks:
            if not r.live and now >= r.at:
                r.live = True
            if not r.live:
                continue
            r.x_prev = r.x.copy()
            r.v = r.v + h * g
            r.x = r.x + h * r.v
        lam: dict = {}
        self._joints(h, goal, lam)
        self._contacts(h)
        for b in self.bodies.values():
            b.v = (b.x - b.x_prev) / h
            dq = qmul(b.q, qconj(b.q_prev))
            b.w = 2.0 * dq[1:] / h * (1.0 if dq[0] >= 0 else -1.0)
        for r in self.rocks:
            if r.live:
                v = (r.x - r.x_prev) / h
                cap = float(np.linalg.norm(r.v)) + MAX_PUSH  # pushing out of a deep overlap adds no more than this
                sp = float(np.linalg.norm(v))
                r.v = v if sp <= cap else v * (cap / sp)

    def _ends(self, j: dict) -> tuple[Body, Body]:
        return self.body(j.get("parent", S.WORLD)), self.body(j["child"])

    def project(self, goal: dict | None = None) -> None:
        """Put every part exactly back on its joints, keeping its speed (post-stabilisation in joint space).

        A substep leaves the parts a little off their joints (more so down a long chain of heavy and light
        parts); here each joint's value is read off the parts, the tree is posed from those values exactly, and
        the loops (rams, pins) are closed by the kinematic solver with the rams at their measured lengths. A part
        whose joint broke stays where the sim put it, and so does everything hanging on it. A motor that is not at
        its limit holds its keyed value exactly (it is stiff), so its joint takes that value."""
        sv = self.solver
        ch = measured(self)
        for jid, v in (goal or {}).items():
            if (
                jid in sv.free
                and jid in ch
                and jid not in self.broken
                and not self.capped.get(jid)
                and sv.by_id[jid]["kind"] != "spring"
            ):  # a spring is not a motor: it sits where it settled
                ch[jid] = sv.clamp(jid, v)
        for j in self.rig["joints"]:
            if j["kind"] == "ball" and j["id"] not in self.broken:
                b1, b2 = self._ends(j)
                ch[j["id"]] = K.to_euler(b1.R.T @ b2.R)
        roots = {}
        for name, b in self.bodies.items():
            j = sv.parent_joint.get(name)
            if j is None or j["id"] in self.broken:
                roots[name] = b.transform()
        skip = {jid for jid in self.broken} | {j["id"] for j in sv.loops if j["kind"] in ("aim", "ik")}
        ch = {**{k: v for k, v in sv.rest_values().items() if k not in ch}, **ch}
        solved = [s for s in sv.solved if sv.driven[s] not in skip]
        if solved and any(j["id"] not in skip for j in sv.loops):
            x, _ = sv._lm(ch, self.frame, self.fps, sv._pack(ch), 20, roots, skip, couple=False)
            ch = sv._unpack(x, ch)
        T = sv.fk(ch, roots)
        live = [r for r in self.rocks if r.live]
        for name, b in self.bodies.items():
            if name in roots:
                continue
            R, t = T[name]
            R0, t0 = b.transform()
            for r in live:  # a rock resting on the part rides the correction (it gains no speed from it)
                y = R0.T @ (r.x - t0)
                if self.geo.shapes.get(name) and float(self.geo.distance(name, y[None])[0]) < r.r + 0.01:
                    r.x = R @ y + t
                    r.x_prev = R @ (R0.T @ (r.x_prev - t0)) + t
            b.x, b.q = R @ b.c0 + t, qfrom(R)
            if float(b.q @ b.q_prev) < 0:
                b.q = -b.q
            b.sync()

    def _joints(self, h: float, goal: dict, lam: dict, measure: bool = True) -> None:
        driven = self.solver.driven
        keep = (dict(self.forces), dict(self.stall), dict(self.capped), set(self.broken)) if not measure else None
        for j in self.rig["joints"]:
            jid, k = j["id"], j["kind"]
            if jid in self.broken:
                continue
            force = torque = 0.0
            if k in S.TREE:
                b1, b2 = self._ends(j)
                a = np.asarray(j["anchor"], np.float64)
                p1, p2 = b1.world(a), b2.world(a)
                if k in ("slider", "spring", "screw"):
                    u1 = b1.R @ np.asarray(j["axis"], np.float64)
                    d = p2 - p1
                    along = float(d @ u1)
                    want = 0.0
                    if k == "screw":
                        ang = self._hinge_angle(j, b1, b2)
                        want = np.degrees(ang) / 360.0 * float(j.get("lead", 0.0))
                        D = d - want * u1
                    else:
                        D = d - along * u1
                    l1, _ = positional(b1, b2, p1, p2, D, 0.0, h)
                    force = max(force, abs(l1) / h / h)
                else:
                    l1, _ = positional(b1, b2, p1, p2, p2 - p1, 0.0, h)
                    force = max(force, abs(l1) / h / h)
                # orientation
                twist = 0.0
                if k in ("fixed", "slider", "spring"):
                    twist, _ = angular(b1, b2, rotvec(b2.R @ b1.R.T), 0.0, h)
                elif k in ("hinge", "screw"):
                    u = np.asarray(j["axis"], np.float64)
                    a1, a2 = b1.R @ u, b2.R @ u
                    twist, _ = angular(b1, b2, np.cross(a1, a2), 0.0, h)
                torque = max(abs(twist) / h / h, self._drive(j, b1, b2, h, goal, driven))
            elif k == "piston":
                ba, bb = self.body(j["a"].get("body", S.WORLD)), self.body(j["b"].get("body", S.WORLD))
                pa, pb = ba.world(j["a"]["point"]), bb.world(j["b"]["point"])
                d = pb - pa
                L = float(np.linalg.norm(d))
                lo, hi = K.limits_of(j, self.solver.rest)
                if j.get("solves"):
                    want = float(np.clip(goal.get(jid, L), lo, hi))
                else:
                    want = float(np.clip(L, lo, hi))
                if abs(L - want) > 0 and L > 1e-9:
                    cap = float((j.get("motor") or {}).get("limit", 0.0))
                    l1, capped = positional(ba, bb, pa, pb, (L - want) * d / L, 0.0, h, 0.0, cap)
                    force = abs(l1) / h / h
                    self._stall(jid, capped, abs(L - want) > STALL_TRAVEL, h)
                self.err[jid] = abs(L - want)
            elif k == "pin":
                ba, bb = self.body(j["a"].get("body", S.WORLD)), self.body(j["b"].get("body", S.WORLD))
                pa, pb = ba.world(j["a"]["point"]), bb.world(j["b"]["point"])
                l1, _ = positional(ba, bb, pa, pb, pb - pa, 0.0, h)
                force = abs(l1) / h / h
            self.forces[jid] = force
            brk = j.get("break") or {}
            if float(brk.get("force", 0.0)) > 0 and force > float(brk["force"]):
                self.broken.add(jid)
            if float(brk.get("torque", 0.0)) > 0 and torque > float(brk["torque"]):
                self.broken.add(jid)
        if keep is not None:  # settling passes move parts only: forces, stalls and breaks are the substeps'
            self.forces, self.stall, self.capped, self.broken = keep

    def _hinge_angle(self, j: dict, b1: Body, b2: Body) -> float:
        """The joint's angle (radians), unwound: a pinion that has turned 300° reads 300°, not -60°."""
        u = np.asarray(j["axis"], np.float64)
        ref = _perp(u)
        a = _signed_angle(b1.R @ ref, b2.R @ ref, b1.R @ u)
        prev = self.turns.get(j["id"])
        if prev is not None:
            a = prev + (a - prev + np.pi) % (2 * np.pi) - np.pi
        self.turns[j["id"]] = a
        return a

    def _drive(self, j: dict, b1: Body, b2: Body, h: float, goal: dict, driven: dict) -> float:
        """Drives joint ``j`` to its target; answers the torque the hinge motor or limit applied (N m)."""
        jid, k = j["id"], j["kind"]
        if k == "fixed":
            return 0.0
        by = driven.get(jid) or ""
        by_kind = self.solver.by_id[by]["kind"] if by else ""
        lo, hi = K.limits_of(j, self.solver.rest)
        cap = float((j.get("motor") or {}).get("limit", 0.0))
        if by_kind in ("piston", "pin"):
            target = None  # turns freely: the ram or the link moves it
        elif by_kind in ("gear", "belt", "rack"):
            c = self.solver.by_id[by]
            src = self.solver.by_id[c["driver"]]
            if src["id"] in self.broken:
                target = None
            else:
                sb1, sb2 = self._ends(src)
                ang = np.degrees(self._hinge_angle(src, sb1, sb2)) if src["kind"] in ("hinge", "screw") else 0.0
                if by_kind == "gear":
                    target = -self.solver.rest.ratios[by] * ang + float(c.get("offset", 0.0))
                elif by_kind == "belt":
                    target = self.solver.rest.ratios[by] * ang + float(c.get("offset", 0.0))
                else:
                    target = np.radians(ang) * self.solver.rest.radii[by] + float(c.get("offset", 0.0))
        else:
            target = goal.get(jid)
        torque = 0.0
        if k in ("hinge", "screw"):
            ang = self._hinge_angle(j, b1, b2)
            want = None
            if target is not None:
                want = np.radians(float(np.clip(target, lo, hi)))
            elif np.degrees(ang) < lo or np.degrees(ang) > hi:
                want = np.radians(float(np.clip(np.degrees(ang), lo, hi)))
            if want is not None:
                e = ang - want
                u1 = b1.R @ np.asarray(j["axis"], np.float64)
                lam, capped = angular(b1, b2, e * u1, 0.0, h, 0.0, cap if target is not None else 0.0)
                torque = abs(lam) / h / h
                if target is not None:
                    self._stall(jid, capped, abs(e) > STALL_ANGLE, h)
                    self.err[jid] = abs(e)
        elif k in ("slider", "spring"):
            u1 = b1.R @ np.asarray(j["axis"], np.float64)
            a = np.asarray(j["anchor"], np.float64)
            p1, p2 = b1.world(a), b2.world(a)
            s = float((p2 - p1) @ u1)
            if k == "spring":
                stiff, damp = float(j.get("stiffness", 0.0)), float(j.get("damping", 0.0))
                pre = float(j.get("preload", 0.0))
                rest = float(j["rest"]) if "rest" in j else float(target or 0.0)
                s0 = float((_prev_world(b2, a) - _prev_world(b1, a)) @ u1)  # travel at the substep's start
                if stiff > 0:  # XPBD compliance 1/k: exactly a linear spring, its zero force at rest - preload/k
                    positional(b1, b2, p1, p2, (s - (rest - pre / stiff)) * u1, 1.0 / stiff, h)
                if damp > 0:  # compliance h/c on this substep's travel: the force is c times the speed
                    s = float((b2.world(a) - b1.world(a)) @ u1)
                    positional(b1, b2, b1.world(a), b2.world(a), (s - s0) * u1, h / damp, h)
                if s < lo or s > hi:
                    positional(b1, b2, p1, p2, (s - float(np.clip(s, lo, hi))) * u1, 0.0, h)
                return 0.0
            want = (
                float(np.clip(target, lo, hi))
                if target is not None
                else (float(np.clip(s, lo, hi)) if (s < lo or s > hi) else None)
            )
            if want is not None:
                _, capped = positional(b1, b2, p1, p2, (s - want) * u1, 0.0, h, 0.0, cap if target is not None else 0.0)
                if target is not None:
                    self._stall(jid, capped, abs(s - want) > STALL_TRAVEL, h)
                    self.err[jid] = abs(s - want)
        elif k == "ball" and target is not None:
            Rj = K.euler(target)
            phi = rotvec(b2.R @ Rj.T @ b1.R.T)
            lam, capped = angular(b1, b2, phi, 0.0, h, 0.0, cap)
            torque = abs(lam) / h / h
            self._stall(jid, capped, float(np.linalg.norm(phi)) > STALL_ANGLE, h)
        return torque

    def _stall(self, jid: str, capped: bool | np.bool_, off: bool | np.bool_, h: float) -> None:
        if capped and off:
            self.stall[jid] = self.stall.get(jid, 0.0) + h
        elif not off:
            self.stall[jid] = 0.0
        self.capped[jid] = bool(capped)

    # -- contacts --------------------------------------------------------------------------------------------
    def _contacts(self, h: float) -> None:
        live = [r for r in self.rocks if r.live]
        if not live:
            return
        floor = self.st.floor
        for r in live:
            if floor is not None and r.x[2] - r.r < floor:
                pen = floor - (r.x[2] - r.r)
                r.x = r.x + np.array([0, 0, pen])
                dp = r.x - r.x_prev
                t = dp - dp[2] * np.array([0, 0, 1.0])
                tn = float(np.linalg.norm(t))
                if tn > 0:
                    r.x = r.x - t * min(1.0, FRICTION * pen / tn)
        # rock on rock
        if len(live) > 1:
            X = np.array([r.x for r in live])
            for i in range(len(live)):
                d = X[i + 1 :] - X[i]
                dist = np.linalg.norm(d, axis=1)
                for jj in np.nonzero(dist < np.array([live[i].r + live[i + 1 + k].r for k in range(len(d))]))[0]:
                    a, b = live[i], live[i + 1 + jj]
                    dv = b.x - a.x
                    dd = float(np.linalg.norm(dv))
                    if dd < 1e-9:
                        continue
                    pen = a.r + b.r - dd
                    n = dv / dd
                    wa, wb = a.inv_mass, b.inv_mass
                    a.x = a.x - n * pen * wa / (wa + wb)
                    b.x = b.x + n * pen * wb / (wa + wb)
                    X[i], X[i + 1 + jj] = a.x, b.x
        # rocks on the parts (each body's own field, in its rest frame) and on the world's solid
        for name in [*self.bodies, S.WORLD]:
            if name not in self.geo.shapes or not self.geo.shapes[name]:
                continue
            b = self.body(name)
            if name == S.WORLD:
                R, x, c0, rad = np.eye(3), np.zeros(3), np.zeros(3), np.inf
            else:
                R, x, c0, rad = b.R, b.x, b.c0, self.geo.radius[name]
            P = np.array([r.x for r in live])
            Y = (P - x) @ R + c0
            near = (
                np.linalg.norm(Y - c0, axis=1) < rad + np.array([r.r for r in live])
                if np.isfinite(rad)
                else np.ones(len(live), bool)
            )
            if not near.any():
                continue
            idx = np.nonzero(near)[0]
            d = self.geo.distance(name, Y[idx])
            for i, di in zip(idx, d, strict=True):
                rk = live[i]
                if di >= rk.r:
                    continue
                nr = self.geo.normal(name, Y[i][None])[0]
                n = R @ nr
                pen = rk.r - di
                rock = Body("rock", rk.inv_mass, np.zeros((3, 3)), np.zeros(3), rk.x.copy(), np.array([1.0, 0, 0, 0]))
                contact = rk.x - n * di
                positional(rock, b, rock.x.copy(), contact, n * pen, 0.0, h)
                moved = rock.x - rk.x
                rk.x = rock.x
                dp = rk.x - rk.x_prev
                if name != S.WORLD:
                    dp = dp - (b.x - b.x_prev)
                t = dp - (dp @ n) * n
                tn = float(np.linalg.norm(t))
                if tn > 0:
                    rk.x = rk.x - t * min(1.0, FRICTION * float(np.linalg.norm(moved)) / tn)

    # -- reading ---------------------------------------------------------------------------------------------
    def transforms(self) -> dict[str, K.Xf]:
        return {k: b.transform() for k, b in self.bodies.items()}

    def tension(self, j: dict) -> float:
        """Spring ``j``'s pull now (N): preload + stiffness (travel - rest) + damping speed; + is stretched."""
        b1, b2 = self._ends(j)
        a = np.asarray(j["anchor"], np.float64)
        u = b1.R @ np.asarray(j["axis"], np.float64)
        p1, p2 = b1.world(a), b2.world(a)
        v1 = b1.v + np.cross(b1.w, p1 - b1.x) if b1.inv_mass else np.zeros(3)
        v2 = b2.v + np.cross(b2.w, p2 - b2.x) if b2.inv_mass else np.zeros(3)
        goal = self.target.get(j["id"], 0.0)
        rest = float(j["rest"]) if "rest" in j else float(goal) if isinstance(goal, (int, float)) else 0.0
        return (
            float(j.get("preload", 0.0))
            + float(j.get("stiffness", 0.0)) * (float((p2 - p1) @ u) - rest)
            + float(j.get("damping", 0.0)) * float((v2 - v1) @ u)
        )

    def rows(self) -> list[dict]:
        out = []
        for j in self.rig["joints"]:
            jid = j["id"]
            row = {"id": jid, "kind": j["kind"], "state": "ok", "force": round(self.forces.get(jid, 0.0), 3)}
            if jid in self.broken:
                row["state"] = "broken"
                row["reason"] = "pulled past its break force: its parts came apart along their seam"
            elif self.stall.get(jid, 0.0) >= STALL_TIME:
                row["state"] = "stalled"
                row["reason"] = "the motor is at its limit and can't reach the keyed value"
            elif self.capped.get(jid):
                row["state"] = "at motor limit"
            if jid in self.err:
                row["error"] = round(float(self.err[jid]), 6)
            if j["kind"] == "spring" and jid not in self.broken:
                row["tension"] = round(self.tension(j), 3)
            out.append(row)
        return out

    def rock_nodes(self) -> dict:
        return {f"rig_rock_{i}": {"kind": "sphere", "radius": r.r, "transform": {"translate": [float(v) for v in r.x]}}
                for i, r in enumerate(self.rocks) if r.live}  # fmt: skip


def measured(sim: Sim) -> dict:
    """Each moving joint's value as the sim has it (degrees or metres), for the report and the export."""
    out = {}
    for j in sim.rig["joints"]:
        k = j["kind"]
        if k in ("hinge", "screw"):
            b1, b2 = sim._ends(j)
            out[j["id"]] = float(np.degrees(sim._hinge_angle(j, b1, b2)))
        elif k in ("slider", "spring"):
            b1, b2 = sim._ends(j)
            a = np.asarray(j["anchor"], np.float64)
            out[j["id"]] = float((b2.world(a) - b1.world(a)) @ (b1.R @ np.asarray(j["axis"], np.float64)))
        elif k == "piston":
            ba, bb = sim.body(j["a"].get("body", S.WORLD)), sim.body(j["b"].get("body", S.WORLD))
            out[j["id"]] = float(np.linalg.norm(bb.world(j["b"]["point"]) - ba.world(j["a"]["point"])))
    return out
