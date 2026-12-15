# SPDX-License-Identifier: GPL-3.0-or-later
"""Posing a rig: forward kinematics down the body tree, then couplings and drivers, then the closed-loop
linkage solver for pistons, pins, aims and IK chains.

A body's transform maps the rest field (as modelled) to the posed one: ``x' = R x + t``. A tree joint moves its
child about the joint's rest ``anchor``: a hinge turns it about ``axis``, a slider slides it along ``axis``, a screw
does both (``lead`` metres per turn), a ball turns it by X, Y, Z degrees.

Loops: a piston's length is the input (keyed like any channel) and the joints it ``solves`` are found so its two
ends sit that far apart; a pin's two ends must meet (a bucket link's far end); an aim turns its joints until the
body's axis points at the target; an IK chain turns its joints until its end reaches the target (its channel).
All of them go into one damped least-squares solve (Levenberg-Marquardt) with every solved joint kept inside its
limits, started from the rest pose and walked there in steps when the move is large, so one frame never depends
on the frame before it (scrubbing gives the same pose as playing).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import spec as S

Xf = tuple[np.ndarray, np.ndarray]  # (R, t)
IDENT: Xf = (np.eye(3), np.zeros(3))
LOOP_TOL = 1e-6  # m: a loop closes better than this or the joint says how far it is open
NEAR = 0.05  # margin (fraction of the range) under which a joint reads "near its limit"


def rot(axis, deg: float) -> np.ndarray:
    """Rotation by ``deg`` about a unit axis (right hand)."""
    a = np.asarray(axis, np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    th = np.radians(float(deg))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def euler(deg_xyz) -> np.ndarray:
    from splatchar.model import sdf

    return sdf.rotation_matrix(deg_xyz)


def to_euler(R: np.ndarray) -> list[float]:
    from splatchar.model.gesture import _euler_xyz

    return _euler_xyz(R)


def compose(a: Xf, b: Xf) -> Xf:
    return a[0] @ b[0], a[0] @ b[1] + a[1]


def apply(T: Xf, p) -> np.ndarray:
    return T[0] @ np.asarray(p, np.float64) + T[1]


def min_rot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The smallest rotation taking direction u to direction v."""
    u = u / max(np.linalg.norm(u), 1e-12)
    v = v / max(np.linalg.norm(v), 1e-12)
    c = float(np.clip(u @ v, -1.0, 1.0))
    ax = np.cross(u, v)
    s = float(np.linalg.norm(ax))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        perp = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
        return rot(perp, 180.0)
    return rot(ax / s, np.degrees(np.arctan2(s, c)))


@dataclass
class Rest:
    """What the rest field tells a rig: pistons' rest lengths, gears' radii."""

    lengths: dict[str, float] = field(default_factory=dict)
    ratios: dict[str, float] = field(default_factory=dict)
    radii: dict[str, float] = field(default_factory=dict)


def rest_of(rig: dict, radius_of: Callable[[str], float] | None = None) -> Rest:
    out = Rest()
    for j in rig["joints"]:
        k = j["kind"]
        if k in ("piston", "pin"):
            out.lengths[j["id"]] = float(np.linalg.norm(np.subtract(j["b"]["point"], j["a"]["point"])))
        elif k in ("gear", "belt"):
            if j.get("ratio") is not None:
                out.ratios[j["id"]] = float(j["ratio"])
            else:
                if radius_of is None:
                    raise S.RigError(f"{k} {j['id']}: the gears' radii need the field")
                r1, r2 = radius_of(j["driver_shape"]), radius_of(j["driven_shape"])
                if r2 <= 0:
                    raise S.RigError(f"{k} {j['id']}: {j['driven_shape']} has no radius")
                out.ratios[j["id"]] = r1 / r2
        elif k == "rack":
            if j.get("radius"):
                out.radii[j["id"]] = float(j["radius"])
            else:
                if radius_of is None:
                    raise S.RigError(f"rack {j['id']}: the pinion's radius needs the field")
                out.radii[j["id"]] = radius_of(j["shape"])
    return out


def limits_of(j: dict, rest: Rest) -> tuple[float, float]:
    return S.default_limits(j, rest.lengths.get(j["id"]))


@dataclass
class Pose:
    """A posed rig: each body's transform, every joint's channel, and a row per joint (value, room, state)."""

    T: dict[str, Xf]
    values: dict[str, object]
    rows: list[dict]
    loop_error: float = 0.0
    extra: dict = field(default_factory=dict)  # barrel and rod bodies (pistons)

    def transform(self, body: str) -> Xf:
        if body == S.WORLD:
            return IDENT
        return self.extra.get(body) or self.T.get(body, IDENT)

    def point(self, end: dict) -> np.ndarray:
        return apply(self.transform(end.get("body", S.WORLD)), end["point"])


class Solver:
    """Poses one rig on one rest field; build once, call ``pose`` per frame."""

    def __init__(self, rig: dict, rest: Rest):
        self.rig = rig
        self.rest = rest
        self.by_id = {j["id"]: j for j in rig["joints"]}
        self.parent_joint = {j["child"]: j for j in rig["joints"] if j["kind"] in S.TREE}
        self.order = self._order()
        self.driven = S.driven_by(rig)
        self.free = S.free_channels(rig)
        self.loops = [j for j in rig["joints"] if j["kind"] in S.LOOPS and not (j["kind"] == "ik" and j.get("fk"))]
        self.solved = [jid for jid, by in self.driven.items() if self.by_id[by]["kind"] in S.LOOPS]
        self.couplings = [j for j in rig["joints"] if j["kind"] in S.COUPLINGS]
        self._exprs = {}
        self.depth = {b: i for i, b in enumerate(self.order)}
        self._variants: dict[frozenset, Solver] = {}
        self._straights: dict[str, float | None] = {}

    # -- IK / FK ---------------------------------------------------------------------------------------------
    def fk_of(self, values: dict | None) -> frozenset:
        """The IK chains posed as FK for these channel values (``<ik>.fk`` >= 0.5, else the rig's own setting)."""
        out = set()
        for j in S.iks(self.rig):
            v = (values or {}).get(S.fk_channel(j["id"]))
            on = bool(j.get("fk")) if v is None else float(v[0] if isinstance(v, list) else v) >= 0.5
            if on:
                out.add(j["id"])
        return frozenset(out)

    def at(self, values: dict | None) -> Solver:
        """This solver, or the one for the same rig with the chains these values switch to FK."""
        fk = self.fk_of(values)
        mine = frozenset(j["id"] for j in S.iks(self.rig) if j.get("fk"))
        if fk == mine:
            return self
        sv = self._variants.get(fk)
        if sv is None:
            import copy

            rig = copy.deepcopy(self.rig)
            for j in S.iks(rig):
                j["fk"] = j["id"] in fk
            sv = self._variants[fk] = Solver(rig, self.rest)
        return sv

    def _order(self) -> list[str]:
        depth: dict[str, int] = {}

        def d(b: str) -> int:
            if b in depth:
                return depth[b]
            j = self.parent_joint.get(b)
            depth[b] = 0 if j is None or j.get("parent", S.WORLD) == S.WORLD else d(j["parent"]) + 1
            return depth[b]

        return sorted(self.rig["bodies"], key=lambda b: (d(b), b))

    # -- channels ------------------------------------------------------------------------------------------
    def rest_values(self) -> dict:
        return {
            j["id"]: S.rest_value(j, self.rest.lengths.get(j["id"])) for j in self.rig["joints"] if S.has_channel(j)
        }

    def clamp(self, jid: str, v):
        j = self.by_id[jid]
        if j["kind"] == "ik":
            return [float(x) for x in v]
        lo, hi = limits_of(j, self.rest)
        if j["kind"] == "ball":
            return [float(np.clip(x, lo, hi)) for x in v]
        return float(np.clip(float(v), lo, hi))

    def _couple(self, ch: dict, frame: float, fps: float) -> None:
        for _ in range(3):  # a coupling may read one set by a later one: a few passes settle short chains
            for j in self.couplings:
                k, d = j["kind"], j["driven"]
                if k == "driver":
                    ch[d] = self.clamp(d, self._expr(j, ch, frame, fps))
                    continue
                src = ch.get(j["driver"], 0.0)
                src = float(src if not isinstance(src, list) else src[0])
                if k == "gear":
                    v = -self.rest.ratios[j["id"]] * src + float(j.get("offset", 0.0))
                elif k == "belt":
                    v = self.rest.ratios[j["id"]] * src + float(j.get("offset", 0.0))
                else:  # rack: travel = arc length the pinion rolls
                    v = np.radians(src) * self.rest.radii[j["id"]] + float(j.get("offset", 0.0))
                ch[d] = self.clamp(d, v)

    def _expr(self, j: dict, ch: dict, frame: float, fps: float) -> float:
        from ..core import animation as A

        e = self._exprs.get(j["id"])
        if e is None:
            try:
                e = self._exprs[j["id"]] = A.parse(j["expr"])
            except A.AnimationError as err:
                raise S.RigError(f"driver {j['id']}: {err}") from None

        def chan(ref: str) -> float:
            if ref not in ch:
                raise A.RefError(f"driver {j['id']}: no joint channel {ref!r}")
            v = ch[ref]
            return float(v[0] if isinstance(v, list) else v)

        try:
            return float(
                e.evaluate(
                    {
                        "F": frame,
                        "T": frame / fps,
                        "FPS": fps,
                        "value": float(ch.get(j["driven"], 0.0) if not isinstance(ch.get(j["driven"]), list) else 0.0),
                    },
                    chan,
                )
            )
        except (A.AnimationError, A.RefError) as err:
            raise S.RigError(f"driver {j['id']}: {err}") from None

    # -- forward kinematics ----------------------------------------------------------------------------------
    def local(self, j: dict, v) -> Xf:
        k = j["kind"]
        a = np.asarray(j["anchor"], np.float64)
        if k == "fixed":
            return IDENT
        if k == "ball":
            R = euler(v)
            return R, a - R @ a
        u = np.asarray(j["axis"], np.float64)
        u = u / np.linalg.norm(u)
        if k in ("slider", "spring"):
            return np.eye(3), float(v) * u
        R = rot(u, float(v))
        t = a - R @ a
        if k == "screw":
            t = t + float(v) / 360.0 * float(j.get("lead", 0.0)) * u
        return R, t

    def fk(self, ch: dict, roots: dict | None = None) -> dict[str, Xf]:
        """Each body's transform from the channels. ``roots`` pins bodies where they are (a body whose parent
        joint broke in Physical mode falls free: its children follow it)."""
        T: dict[str, Xf] = {}
        for b in self.order:
            j = self.parent_joint.get(b)
            if roots and b in roots:
                T[b] = roots[b]
                continue
            if j is None:
                T[b] = IDENT
                continue
            p = j.get("parent", S.WORLD)
            T[b] = compose(T[p] if p != S.WORLD else IDENT, self.local(j, ch.get(j["id"], 0.0)))
        return T

    def _pt(self, T: dict, end: dict) -> np.ndarray:
        b = end.get("body", S.WORLD)
        return apply(T[b] if b != S.WORLD else IDENT, end["point"])

    def _pivot(self, T: dict, body: str) -> np.ndarray:
        j = self.parent_joint.get(body)
        if j is None:
            return apply(T[body], np.zeros(3))
        return apply(T[body], j["anchor"])

    def residual(self, T: dict, ch: dict, skip: set | None = None) -> np.ndarray:
        out = []
        for j in self.loops:
            k = j["kind"]
            if skip and j["id"] in skip:
                continue
            if k == "piston":
                if j.get("solves"):
                    out.append([np.linalg.norm(self._pt(T, j["b"]) - self._pt(T, j["a"])) - float(ch[j["id"]])])
            elif k == "pin":
                out.append(self._pt(T, j["b"]) - self._pt(T, j["a"]))
            elif k == "aim":
                d = T[j["body"]][0] @ np.asarray(j["axis"], np.float64)
                to = self._pt(T, j["target"]) - self._pivot(T, j["body"])
                out.append(d - to / max(np.linalg.norm(to), 1e-12))
            else:  # ik
                goal = np.asarray(ch[j["id"]], np.float64)
                out.append(self._pt(T, j["end"]) - goal)
                if j.get("pole") is not None:
                    out.append(self._pole_error(T, j, goal))
        return np.concatenate([np.atleast_1d(np.asarray(o, np.float64)) for o in out]) if out else np.zeros(0)

    def _straight(self, j: dict) -> float | None:
        """An IK chain's reach (m) when it is straight at rest (it can't start to fold by itself), else None."""
        key = j["id"]
        if key not in self._straights:
            js = self.chain_order(j)
            T = self.fk(self.rest_values())
            root = self._pivot(T, js[0]["child"])
            end = self._pt(T, j["end"])
            L = float(sum(np.linalg.norm(self._pivot(T, b["child"]) - self._pivot(T, a["child"]))
                          for a, b in zip(js, js[1:], strict=False)) + np.linalg.norm(end - self._pivot(T, js[-1]["child"])))  # fmt: skip
            self._straights[key] = L if abs(float(np.linalg.norm(end - root)) - L) < 1e-6 * max(L, 1e-9) else None
        return self._straights[key]

    def _stuck_straight(self, ch: dict, x: np.ndarray) -> bool:
        """A straight-at-rest IK chain whose target is within reach but not reached: worth starting bent."""
        T = self.fk(self._unpack(x, ch))
        for j in self.loops:
            if j["kind"] != "ik" or len(j["chain"]) < 2:
                continue
            L = self._straight(j)
            if L is None:
                continue
            root = self._pivot(T, self.chain_order(j)[0]["child"])
            goal = np.asarray(ch[j["id"]], np.float64)
            if (
                float(np.linalg.norm(goal - root)) < L * (1 - 1e-6)
                and float(np.linalg.norm(self._pt(T, j["end"]) - goal)) > LOOP_TOL
            ):
                return True
        return False

    def chain_order(self, j: dict) -> list[dict]:
        """An IK chain's joints from the root down (by how deep each child hangs)."""
        js = [self.by_id[c] for c in j["chain"]]
        return sorted(js, key=lambda x: self.depth.get(x["child"], 0))

    def _pole_error(self, T: dict, j: dict, goal: np.ndarray) -> np.ndarray:
        """How far the chain's knee (its second joint) points away from the pole, across the root-to-goal line
        (metres, a 3-vector): zero when the knee bends towards the pole."""
        js = self.chain_order(j)
        if len(js) < 2:
            return np.zeros(3)
        root = self._pivot(T, js[0]["child"])
        knee = self._pivot(T, js[1]["child"]) - root
        a = goal - root
        a = a / max(float(np.linalg.norm(a)), 1e-12)
        k = knee - (knee @ a) * a
        p = self._pt(T, j["pole"]) - root
        p = p - (p @ a) * a
        pn = float(np.linalg.norm(p))
        if pn < 1e-12:
            return np.zeros(3)
        return k - float(np.linalg.norm(k)) * (p / pn)

    # -- the solve ----------------------------------------------------------------------------------------------
    def _unpack(self, x: np.ndarray, ch: dict) -> dict:
        ch = dict(ch)
        i = 0
        for jid in self.solved:
            if self.by_id[jid]["kind"] == "ball":
                ch[jid] = [float(v) for v in x[i : i + 3]]
                i += 3
            else:
                ch[jid] = float(x[i])
                i += 1
        return ch

    def _pack(self, ch: dict) -> np.ndarray:
        out = []
        for jid in self.solved:
            v = ch[jid]
            out += list(v) if isinstance(v, list) else [v]
        return np.asarray(out, np.float64)

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = [], []
        for jid in self.solved:
            a, b = limits_of(self.by_id[jid], self.rest)
            n = 3 if self.by_id[jid]["kind"] == "ball" else 1
            lo += [a] * n
            hi += [b] * n
        return np.asarray(lo), np.asarray(hi)

    def _steps(self) -> np.ndarray:
        out = []
        for jid in self.solved:
            k = self.by_id[jid]["kind"]
            out += [1e-3] * (3 if k == "ball" else 1) if k in S.ANGULAR else [1e-6]
        return np.asarray(out)

    def _lm(
        self,
        ch: dict,
        frame: float,
        fps: float,
        x0: np.ndarray,
        iters: int = 60,
        roots: dict | None = None,
        skip: set | None = None,
        couple: bool = True,
    ) -> tuple[np.ndarray, float]:
        lo, hi = self._bounds()
        eps = self._steps()

        def res(x):
            c = self._unpack(x, ch)
            if couple:
                self._couple(c, frame, fps)
            return self.residual(self.fk(c, roots), c, skip)

        x = np.clip(x0, lo, hi)
        r = res(x)
        cost = float(r @ r)
        mu = 1e-3
        for _ in range(iters):
            if cost < LOOP_TOL**2 * 1e-2:
                break
            J = np.empty((len(r), len(x)))
            for i in range(len(x)):
                dx = np.zeros_like(x)
                dx[i] = eps[i] if x[i] + eps[i] <= hi[i] else -eps[i]
                J[:, i] = (res(x + dx) - r) / dx[i]
            A = J.T @ J
            g = J.T @ r
            improved = False
            for _ in range(12):
                try:
                    step = -np.linalg.solve(A + mu * np.diag(np.diag(A) + 1e-12), g)
                except np.linalg.LinAlgError:
                    mu *= 10
                    continue
                xn = np.clip(x + step, lo, hi)
                rn = res(xn)
                cn = float(rn @ rn)
                if cn < cost:
                    x, r, cost = xn, rn, cn
                    mu = max(mu / 3, 1e-9)
                    improved = True
                    break
                mu *= 4
            if not improved:
                break
        return x, float(np.sqrt(cost))

    def pose(self, values: dict | None = None, frame: float = 0.0, fps: float = 24.0) -> Pose:
        sv = self.at(values)
        if sv is not self:
            return sv.pose(values, frame, fps)
        rest = self.rest_values()
        ch = dict(rest)
        clamped = set()
        for jid, v in (values or {}).items():
            if jid in self.free:
                c = self.clamp(jid, v)
                if c != v and not isinstance(v, list):
                    clamped.add(jid)
                ch[jid] = c
        self._couple(ch, frame, fps)
        err = 0.0
        if self.solved:
            x0 = self._pack(rest)
            # walk from the rest pose in steps when the move is big, so a linkage stays on its own branch
            for n in (1, 4, 16):
                x = x0
                for s in range(1, n + 1):
                    t = s / n
                    stepped = {k: _lerp(rest[k], ch[k], t) for k in self.free}
                    c = {**ch, **stepped}
                    x, err = self._lm(c, frame, fps, x)
                if err < LOOP_TOL:
                    break
            if err >= LOOP_TOL and self._stuck_straight(ch, x):
                # a chain straight at rest can't start to bend (its pull along itself has no slope): start it a
                # little bent each way in turn, the same every time (scrubbing stays exact)
                ang = np.asarray(
                    [
                        1.0 if self.by_id[jid]["kind"] in S.ANGULAR else 0.0
                        for jid in self.solved
                        for _ in range(3 if self.by_id[jid]["kind"] == "ball" else 1)
                    ]
                )
                lo, hi = self._bounds()
                best = (err, x)
                for k in range(1, 7):
                    sign = np.where(np.arange(len(x0)) % 2 == k % 2, 1.0, -1.0) * (1 if k <= 3 else -1)
                    xs = np.clip(x0 + ang * sign * 6.0 * (1 + (k - 1) % 3), lo, hi)
                    xt = xs
                    for s in range(1, 5):
                        stepped = {kk: _lerp(rest[kk], ch[kk], s / 4) for kk in self.free}
                        xt, e2 = self._lm({**ch, **stepped}, frame, fps, xt)
                    if e2 < best[0]:
                        best = (e2, xt)
                    if e2 < LOOP_TOL:
                        break
                err, x = best
            ch = self._unpack(x, ch)
            self._couple(ch, frame, fps)
        T = self.fk(ch)
        extra = self._piston_parts(T)
        for j in self.loops:  # a passive piston reads its length off the bodies
            if j["kind"] == "piston" and not j.get("solves"):
                ch[j["id"]] = float(np.linalg.norm(self._pt(T, j["b"]) - self._pt(T, j["a"])))
        return Pose(T, ch, self._rows(ch, T, err, clamped), err, extra)

    def _piston_parts(self, T: dict) -> dict[str, Xf]:
        out = {}
        for j in self.loops:
            if j["kind"] != "piston":
                continue
            a0, b0 = np.asarray(j["a"]["point"], np.float64), np.asarray(j["b"]["point"], np.float64)
            a, b = self._pt(T, j["a"]), self._pt(T, j["b"])
            for key, end, here, there, there0 in (("barrel", j["a"], a, b, b0), ("rod", j["b"], b, a, a0)):
                body = j.get(key)
                if not body:
                    continue
                Rh = T.get(end.get("body", S.WORLD), IDENT)[0] if end.get("body", S.WORLD) != S.WORLD else np.eye(3)
                here0 = np.asarray(end["point"], np.float64)
                R = min_rot(Rh @ (there0 - here0), there - here) @ Rh
                out[body] = (R, here - R @ here0)
        return out

    def _rows(self, ch: dict, T: dict, err: float, clamped: set) -> list[dict]:
        rows = []
        for j in self.rig["joints"]:
            jid, k = j["id"], j["kind"]
            row = {"id": jid, "kind": k, "state": "ok", "by": self.driven.get(jid, "")}
            if S.has_channel(j):
                v = ch.get(jid)
                row["value"] = v
                if k != "ik":
                    lo, hi = limits_of(j, self.rest)
                    row["limits"] = [lo, hi]
                    vals = v if isinstance(v, list) else [v]
                    span = max(hi - lo, 1e-12)
                    xs = [float(x) for x in vals if x is not None] or [lo]
                    m = min(min(x - lo, hi - x) for x in xs) / span
                    row["margin"] = round(float(np.clip(m, 0.0, 0.5)), 4)
                    if jid in clamped or m <= 1e-4:
                        row["state"] = "at limit"
                    elif m < NEAR:
                        row["state"] = "near limit"
            sv = row.get("value")
            if k == "spring" and isinstance(sv, (int, float)):  # held still: no speed, no damping
                rest = float(j.get("rest", 0.0))
                row["tension"] = round(float(j.get("preload", 0.0)) + float(j.get("stiffness", 0.0)) * (sv - rest), 3)
            if k in S.LOOPS and err > LOOP_TOL and (k != "piston" or j.get("solves")):
                row["state"] = "open"
                row["reason"] = f"the loop stays {err * 1000:.2f} mm open: a joint it solves is at a limit"
            if k == "ik" and err > LOOP_TOL:
                row["state"] = "out of reach"
            rows.append(row)
        return rows


def _lerp(a, b, t: float):
    if isinstance(a, list):
        return [x + (y - x) * t for x, y in zip(a, b, strict=True)]
    return float(a) + (float(b) - float(a)) * t


def channel_at(chan: dict, frame: float):
    """One channel of a Pose node at a frame: ``{"value": v, "keys": [[frame, v, interp], ...]}``; a vector
    channel (ball, IK target) keys each component."""
    from ..core import animation as A

    keys = chan.get("keys")
    if not keys:
        return chan.get("value")
    if isinstance(keys[0][1], list):
        n = len(keys[0][1])
        return [A.evaluate_keys([[k[0], k[1][i], k[2] if len(k) > 2 else "smooth"] for k in keys], frame)
                for i in range(n)]  # fmt: skip
    return A.evaluate_keys([[k[0], k[1], k[2] if len(k) > 2 else "smooth"] for k in keys], frame)


def values_at(channels: dict, frame: float) -> dict:
    return {jid: channel_at(c, frame) for jid, c in channels.items() if channel_at(c, frame) is not None}
