# SPDX-License-Identifier: GPL-3.0-or-later
"""Force objects (wind, vortex, magnet, push, drag...: ``scene.forces``, docs/FORCES.md) as numbers every simulation can read.

``ForceField`` turns the scene's force objects into records for one moment of the shot. A simulation asks it for the air
at its points (``air``: velocity, how much of the drag to apply, how fast it carries material along bodily) and for what
acts on the mass there itself (``act``: acceleration, damping, bending of the path), either here in numpy or in its own
shader from ``buffer`` (simkit/shaders/forces.slang, the same formulas).

Every object has a row in a table of weights, one number per force (``row``): how strongly that force acts on it. A
magnet's is 0 for what is not iron.

Wind and vortex are moving air: the caller works out its own drag towards that velocity, so light things fly and heavy
ones stay. Out of a force's reach the drag weight is 0 and nothing changes.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from ..scene.scene import ForceObject, Scene

# who feels a force: one bit each, in the order of the object's switches
FEELS = {"solids": 1, "cloth": 2, "hair": 4, "sand": 8, "water": 16, "smoke": 32, "particles": 64}
KIND = {"wind": 0, "vortex": 1, "magnet": 2, "push": 3, "turbulence": 4, "drag": 5, "spring": 6, "bend": 7}
AIR = (0, 1, 4)  # the kinds that are moving air; the others act on mass
FROM = {"point": 0, "line": 1, "plane": 2, "direction": 3}
ZONE = {"sphere": 0, "tube": 1, "cone": 2}
SIDE = {"both": 0, "front": 1, "back": -1}
SHAPE = {"everywhere": 0, "beam": 1, "ball": 2}
# floats of the buffer: a head (count, time, waves, where the weights start, weights per row), the gust waves, REC floats per
# force, then the weights, a row per object:
# 0 kind, 1 who feels it, 2 shape, 3 grip, 4-6 position, 7 reach (0: none), 8-10 axis, 11 radius, 12 speed, 13 inflow,
# 14 lift, 15 height, 16 gusts, 17 1 / gust size, 18 gust seed offset, 19 gust phase, 20 stir, 21 tan(spread),
# 24 pole strength [T m^2], 25 half length, 26 pole softening^2, 27 boost (negative: repels), 28 largest acceleration,
# 29 its place in the rows of weights, 30 zone, 31 side, 32 falloff, 33 near, 34 far, 35 across near, 36 across far,
# 37 across falloff, 38 push, 39 stiffness, 40 rest length, 41 damping [1/s], 42 drag [1/m], 43 bend [1/s], 44 gusts keep
# still in the world, 45 what it acts from, 46 moves bodies, 47 turns them, 48 slip,
# 49 how many gust sizes the wind has carried its gusts
HEAD, WAVE, WAVES, REC = 8, 8, 8, 52
MU0 = 4.0e-7 * math.pi
SATURATION = 1.71e6  # A/m, magnetisation of saturated iron
IRON = 7870.0  # kg/m^3
AIR_DENSITY = 1.2  # kg/m^3, as the gas solver's box drag
BOX_DRAG = 1.05  # drag coefficient of a box
MAX_PULL = 5000.0  # m/s^2: a pole face is no harder to simulate than this
MAGNETIC = {"iron", "steel", "cast_iron", "spring_steel", "sheet_steel"}  # materials a magnet pulls by itself
PLAIN, IRON_ROW = 0, 1  # the rows of what has no name of its own (particles): not iron, iron
STEP = 1.0 / 240.0  # s: simulations that take a force between their own steps do so at least this often


def _waves() -> np.ndarray:
    """The gusts: waves with their amplitude square to their direction, so the sum has no divergence; each velocity
    component has a root mean square of about 1 (exactly, over the three). Half of them are twice as fine and half as strong."""
    rng = np.random.default_rng(1941)
    out = np.zeros((WAVES, WAVE))
    for m in range(WAVES):
        fine = 2.0 if m % 2 else 1.0
        k = rng.normal(size=3)
        k *= fine * 2.0 * math.pi * rng.uniform(0.7, 1.3) / np.linalg.norm(k)
        a = np.cross(k, rng.normal(size=3))
        out[m] = (*k, rng.uniform(0.0, 2.0 * math.pi), *(a / (np.linalg.norm(a) * fine)), rng.uniform(-1.0, 1.0) * fine)
    out[:, 4:7] *= math.sqrt(3.0 / (0.5 * (out[:, 4:7] ** 2).sum()))
    return out


GUSTS = _waves()


def _rotate(deg) -> np.ndarray:
    """Rotation matrix of XYZ Euler angles in degrees (X first)."""
    (cx, sx), (cy, sy), (cz, sz) = ((math.cos(math.radians(a)), math.sin(math.radians(a))) for a in deg)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]]) @ np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
            @ np.array([[1.0, 0, 0], [0, cx, -sx], [0, sx, cx]]))


def _matrix(q) -> np.ndarray:
    x, y, z, w = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def at_frame(f: ForceObject, frame: float) -> dict:
    """The force's numbers at a frame: its own, with the keyframed ones played (``anim``)."""
    from ..core.animation import evaluate_keys, split_channel

    p = dict(vars(f))
    for chan, keys in (f.anim or {}).items():
        name, comp = split_channel(chan)
        if name not in p or not keys:
            continue
        v = evaluate_keys(keys, frame)
        if comp is None:
            p[name] = v
        else:
            vec = list(p[name])
            vec[comp] = v
            p[name] = tuple(vec)
    return p


def pose(p: dict, frames: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """World position and rotation matrix of a force; ``frames``: name -> (position, quaternion) of what it can ride."""
    x, R = np.asarray(p["position"], float), _rotate(p["rotation"])
    ride = (frames or {}).get(p["attach_to"]) if p["attach_to"] else None
    if ride is not None:
        B = _matrix(ride[1])
        x, R = np.asarray(ride[0], float) + B @ x, B @ R
    return x, R


def gust_rates(p: dict) -> np.ndarray:
    """How fast a force's gusts are carried along [gust sizes / s] and change by themselves [1/s]."""
    size = max(float(p["gust_size"]), 1e-3)
    own = 2.0 * abs(float(p["speed"])) / size if p["type"] in ("vortex", "turbulence") else 0.0
    return np.array([float(p["speed"]) / size if p["type"] == "wind" else 0.0, float(p["churn"]) + own])


class GustClock:
    """What ``gust_rates`` add up to since the shot began. With a keyframed speed the rates change, and rate times time would
    race through the gusts; the sum is over a fixed grid of times, so it is the same however the run got there."""

    PER_FRAME = 4

    def __init__(self, f: ForceObject, fps: float):
        from ..core.animation import split_channel

        self.f, self.step = f, 1.0 / (self.PER_FRAME * fps)
        self.keyed = any(keys and split_channel(c)[0] in ("speed", "gust_size", "churn") for c, keys in (f.anim or {}).items())
        self.rates = [self._rate(0)]
        self.sums = [np.zeros(2)]

    def _rate(self, k: int) -> np.ndarray:
        return gust_rates(at_frame(self.f, k / self.PER_FRAME))

    def at(self, t: float) -> np.ndarray:
        if not self.keyed or t <= 0.0:
            return self.rates[0] * t
        k = int(t / self.step + 1e-6)
        while len(self.sums) < k + 2:
            self.rates.append(self._rate(len(self.rates)))
            self.sums.append(self.sums[-1] + 0.5 * self.step * (self.rates[-2] + self.rates[-1]))
        part = t / self.step - k
        return self.sums[k] + part * (self.sums[k + 1] - self.sums[k])


def record(p: dict, x: np.ndarray, R: np.ndarray, place: int = 0, drift=(0.0, 0.0)) -> np.ndarray:
    """``drift``: a ``GustClock``'s sums now."""
    r = np.zeros(REC)
    radius = max(float(p["radius"]), 1e-4)
    size = max(float(p["gust_size"]), 1e-3)
    r[0], r[1] = KIND[p["type"]], sum(bit for k, bit in FEELS.items() if p[k])
    r[2], r[3] = SHAPE[p["shape"]], p["grip"]
    r[4:7], r[7], r[8:11], r[11] = x, p["reach"], R[:, 2], radius
    r[12], r[13], r[14], r[15] = p["speed"], p["inflow"], p["lift"], p["height"]
    r[16], r[17], r[18] = p["gusts"], 1.0 / size, 7.31 * (int(p["seed"]) % 997)
    r[49], r[19] = drift
    r[20], r[21] = p["stir"], math.tan(math.radians(p["spread"]))
    r[28], r[29] = MAX_PULL, place
    r[30], r[31] = ZONE[p["zone"]], SIDE[p["side"]]
    r[32:38] = [p[k] for k in ("falloff", "near", "far", "across_near", "across_far", "across_falloff")]
    r[38:44] = [p[k] for k in ("push", "stiffness", "rest", "damping", "drag", "bend")]
    r[44], r[45], r[46], r[47], r[48] = p["world_gusts"], FROM[p["acts_from"]], p["moves"], p["turns"], p["slip"]
    if p["type"] == "magnet":
        r[24] = 0.25 * p["strength"] * radius**2  # a pole's charge: far off, a uniformly magnetised bar
        r[25] = 0.5 * max(float(p["height"]), radius)
        r[26] = 0.25 * radius**2  # its face field then peaks at 0.4 of the strength, as a bar's does
        r[27] = p["boost"] * (-1.0 if p["repel"] else 1.0)
    return r


# -- the formulas (forces.slang has the same) ------------------------------------------------------------------------------
def _fade(t: np.ndarray) -> np.ndarray:
    return np.where(t >= 1.0, 0.0, (1.0 - np.minimum(t, 1.0) ** 2) ** 2)


def _smooth(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gusts(q: np.ndarray, phase: float = 0.0) -> np.ndarray:
    """Gust velocity (n, 3) at gust coordinates ``q``: root mean square 1 per component on average, no divergence."""
    return np.cos(q @ GUSTS[:, :3].T + GUSTS[:, 3] + GUSTS[:, 7] * phase) @ GUSTS[:, 4:7]


def _share(r: np.ndarray, d: np.ndarray, h: np.ndarray, s: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """What a force's falloff leaves of it (0 to 1). ``d`` from its place, ``h`` along its axis and ``s`` square to it,
    ``dist`` from what it acts from."""
    zone, side, power, near, far, a_near, a_far, a_power = r[30:38]
    along = dist if zone == 0 else np.abs(h)
    out = np.ones(len(d))
    if side:
        out = np.where(h * side >= 0.0, 1.0, 0.0)
    if power > 0.0:
        out = out * (1.0 + np.maximum(along - near, 0.0)) ** -power
    if far > 0.0:
        out = out * (1.0 - _smooth(0.9, 1.0, along / far))
    if zone > 0:
        across = s if zone == 1 else np.degrees(np.arctan2(s, np.abs(h)))
        if a_power > 0.0:
            out = out * (1.0 + np.maximum(across - a_near, 0.0)) ** -a_power
        if a_far > 0.0:
            out = out * (1.0 - _smooth(0.9, 1.0, across / a_far))
    return out


def _weight(wt, r: np.ndarray):
    """A force's weight for each point (or all). ``wt``: rows of the table, None for full weight."""
    return 1.0 if wt is None else wt[..., int(r[29])]


def air_at(recs: np.ndarray, x: np.ndarray, who: int, wt=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Air of the forces ``who`` feels at points ``x``: velocity (n, 3), drag weight (n,), stirring rate (n,). ``wt``: the
    points' weights (``ForceField.weights``)."""
    x = np.asarray(x, float).reshape(-1, 3)
    U, W, S = np.zeros_like(x), np.zeros(len(x)), np.zeros(len(x))
    for r in recs:
        if r[0] not in AIR or not int(r[1]) & who:
            continue
        d, axis = x - r[4:7], r[8:11]
        h = d @ axis
        out = d - h[:, None] * axis
        s, edge = np.linalg.norm(out, axis=1), np.ones(len(x))
        if r[0] == 0:
            speed = np.full(len(x), r[12])
            if r[2] == 1:
                wide = r[11] + r[21] * np.maximum(h, 0.0)
                edge = np.where(h < 0.0, 0.0, 1.0 - _smooth(0.75, 1.25, s / wide))
                if r[7] > 0.0:
                    edge = edge * _fade(np.abs(h) / r[7])
                speed = speed * r[11] / wide
            elif r[2] == 2:
                edge = _fade(np.linalg.norm(d, axis=1) / r[11])
            u = speed[:, None] * axis
            if r[16] > 0.0:
                u = u + (np.abs(speed) * r[16])[:, None] * gusts((x if r[44] else d) * r[17] - axis * r[49] + r[18], r[19])
        elif r[0] == 4:
            u = r[12] * gusts((x if r[44] else d) * r[17] + r[18], r[19])
        else:
            q = s / r[11]
            b = 1.0 + q * q
            e = np.where((s > 1e-6 * r[11])[:, None], out / np.maximum(s, 1e-30)[:, None], 0.0)
            swirl = np.where(q > 1e-3, 1.3980 * (1.0 - np.exp(-1.2564 * q * q)) / np.maximum(q, 1e-3), 1.7565 * q)
            u = (r[12] * swirl)[:, None] * np.cross(axis, e) - (r[13] * 2.0 * q / b)[:, None] * e + (r[14] / b**2)[:, None] * axis
            if r[7] > 0.0:
                edge = _fade(s / r[7])
            if r[15] > 0.0:
                edge = edge * _smooth(-0.1, 0.0, h / r[15]) * (1.0 - _smooth(0.8, 1.0, h / r[15]))
            if r[16] > 0.0:
                u = u + (abs(r[12]) * swirl * r[16])[:, None] * gusts((x if r[44] else d) * r[17] + r[18], r[19])
        edge = edge * _share(r, d, h, s, np.linalg.norm(d, axis=1))
        w = np.broadcast_to(np.asarray(_weight(wt, r), float), len(x))
        hold = w != 0.0  # a weight is a share of the air's speed; what is left out feels no air at all
        U += (edge * w)[:, None] * u
        W = np.maximum(W, (1.0 - (1.0 - edge) ** 4) * r[3] * hold)
        S = np.maximum(S, edge * r[20] * hold)
    return U, W, S


def slip_at(recs: np.ndarray, x: np.ndarray, who: int, wt=None) -> np.ndarray:
    """Share (n,) of the wind along a sheet at points ``x`` that slides past it: that of the force that asks for most."""
    out = np.zeros(len(x))
    for r in recs:
        if r[48] > 0.0:
            out = np.maximum(out, r[48] * np.minimum(air_at(r[None], x, who, wt)[1] / max(r[3], 1e-9), 1.0))
    return out


def _magnet(r: np.ndarray, d: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Acceleration (n, 3) a magnet gives iron: M grad|B| / density."""
    edge = _fade(np.linalg.norm(d, axis=1) / r[7]) if r[7] > 0.0 else np.ones(len(d))
    d1, d2 = d - r[25] * axis, d + r[25] * axis
    q1, q2 = (d1**2).sum(1) + r[26], (d2**2).sum(1) + r[26]
    c1, c2 = r[24] / q1**1.5, r[24] / q2**1.5
    B = c1[:, None] * d1 - c2[:, None] * d2
    size = np.linalg.norm(B, axis=1)
    e = B / np.maximum(size, 1e-30)[:, None]
    grad = (c1 - c2)[:, None] * e - 3.0 * ((c1 / q1 * (d1 * e).sum(1))[:, None] * d1
                                           - (c2 / q2 * (d2 * e).sum(1))[:, None] * d2)
    m = 3.0 / MU0 * size
    return np.where(size > 1e-12, r[27] * edge * m / (1.0 + m / SATURATION) / IRON, 0.0)[:, None] * grad


def act_at(recs: np.ndarray, x: np.ndarray, v: np.ndarray, who: int, wt=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the forces that act on mass do to it at points ``x`` with velocities ``v``: acceleration (n, 3) [m/s^2], damping
    (n,) [1/s] and the turning rate of its path (n, 3) [1/s]. ``kick`` applies them."""
    x = np.asarray(x, float).reshape(-1, 3)
    A, C, S = np.zeros_like(x), np.zeros(len(x)), np.zeros_like(x)
    for r in recs:
        if r[0] in AIR or not int(r[1]) & who:
            continue
        d, axis = x - r[4:7], r[8:11]
        h = d @ axis
        out = d - h[:, None] * axis
        s = np.linalg.norm(out, axis=1)
        src = d if r[45] in (0, 3) else out if r[45] == 1 else h[:, None] * axis  # from the point, line or plane it acts from
        far = np.linalg.norm(src, axis=1)
        share = _share(r, d, h, s, far) * _weight(wt, r)
        if r[0] == 2:
            a = _magnet(r, d, axis)
        elif r[0] == 3:
            a = r[38] * (np.broadcast_to(axis, d.shape) if r[45] == 3 else src / np.maximum(far, r[11])[:, None])
            if r[16] > 0.0:
                a = a + abs(r[38]) * r[16] * gusts((x if r[44] else d) * r[17] + r[18], r[19])
        elif r[0] == 6:
            a = -r[39] * (1.0 - r[40] / np.maximum(far, max(r[40], 1e-6) * 1e-3))[:, None] * src
        else:
            a = np.zeros_like(x)
        big = np.linalg.norm(a, axis=1)
        A += (share * np.minimum(1.0, r[28] / np.maximum(big, 1e-30)))[:, None] * a
        C += np.maximum(share, 0.0) * (r[41] + r[42] * np.linalg.norm(v, axis=1))
        if r[0] == 7:
            S += (share * r[43])[:, None] * axis
    return A, C, S


def turn(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``v`` (n, 3) turned by the rotation vectors ``w``."""
    a = np.linalg.norm(w, axis=1)
    k = w / np.maximum(a, 1e-30)[:, None]
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    return v * c + np.cross(k, v) * s + k * (k * v).sum(1)[:, None] * (1.0 - c)


def kick(v: np.ndarray, act: tuple, dt: float) -> np.ndarray:
    """Velocities (n, 3) after ``dt`` seconds of ``act_at``'s forces: damping is taken at the end of the step, so however strong
    it is it only stops things, and a bent path keeps its speed."""
    a, c, s = act
    return turn((v + dt * a) / (1.0 + dt * c)[:, None], dt * s)


class ForceField:
    """The scene's force objects now. One is shared by every simulation; the Force Solver moves it on in time."""

    def __init__(self, forces: list[ForceObject], fps: float = 24.0, things=()):
        """``things``: the scene's objects, for the weights that name them and for which of them are iron."""
        self.fps = float(fps)
        self.time = 0.0
        self.recs = np.zeros((0, REC))
        # not walked by checkpoints: made from the scene
        self._in = SimpleNamespace(forces=list(forces), clocks=[GustClock(f, self.fps) for f in forces], bufs={}, gas=None, gas_who=0, water=None,
                                   rows={o.name: i + 2 for i, o in enumerate(things)}, table=weight_table(forces, things))
        self.advance(0.0)

    def advance(self, t: float, frames: dict | None = None) -> None:
        """The forces at ``t`` seconds; ``frames``: where the boxes they ride on are."""
        self.time = float(t)
        rows = []
        for k, f in enumerate(self._in.forces):
            p = at_frame(f, self.time * self.fps)
            if p["on"]:
                rows.append(record(p, *pose(p, frames), k, self._in.clocks[k].at(self.time)))
        self.recs = np.array(rows).reshape(-1, REC)
        self._upload()

    def after_restore(self) -> None:
        """The copies on the simulations' devices follow the records of a resumed run."""
        self._upload()
        if self._in.water is not None:
            self._in.water.forget()

    def _upload(self) -> None:
        for buf in self._in.bufs.values():
            buf.copy_from_numpy(self._flat().view(np.uint8))

    def _flat(self) -> np.ndarray:
        table = self._in.table
        recs = HEAD + WAVE * WAVES
        start = recs + REC * max(len(self._in.forces), 1)
        f = np.zeros(start + max(table.size, 1), np.float32)
        f[:5] = len(self.recs), self.time, WAVES, start, table.shape[1]
        f[HEAD:recs] = GUSTS.ravel()
        f[recs:][: self.recs.size] = self.recs.ravel()
        f[start:][: table.size] = table.ravel()
        return f

    def buffer(self, dev):
        """The records on a sim device, kept up to date in place (its address stays the same)."""
        from ..simkit.prims import buffer

        key = id(dev)
        if key not in self._in.bufs:
            self._in.bufs[key] = buffer(dev, 0, self._flat())
        return self._in.bufs[key]

    # -- what there is to feel ---------------------------------------------------------------------------------------
    def _mine(self, who: int) -> np.ndarray:
        return self.recs[(self.recs[:, 1].astype(int) & who) != 0]

    def row(self, obj) -> int:
        """An object's row of weights (``obj``: it or its name)."""
        return self._in.rows.get(obj if isinstance(obj, str) else obj.name, PLAIN)

    def weights(self, rows) -> np.ndarray:
        """The weights (.., forces) of a row, or of an array of rows."""
        return self._in.table[rows]

    def _live(self, who: int, rows=None) -> np.ndarray:
        """The records ``who`` feels that weigh anything for ``rows`` (None: whoever they are)."""
        r = self._mine(who)
        if rows is None or not len(r):
            return r
        return r[(np.atleast_2d(self.weights(rows)) != 0.0).any(0)[r[:, 29].astype(int)]]

    def has_air(self, who: int) -> bool:
        return bool(np.isin(self._mine(who)[:, 0], AIR).any())

    def has_pull(self, who: int, rows=None) -> bool:
        """Whether a force acts on the mass of what has these rows."""
        return bool((~np.isin(self._live(who, rows)[:, 0], AIR)).any())

    def _air(self, who: int) -> np.ndarray:
        r = self._mine(who)
        return r[np.isin(r[:, 0], AIR)]

    def _most(self, r: np.ndarray) -> np.ndarray:
        """The largest weight any object has for each record, 1 at least."""
        return np.maximum(np.abs(self._in.table).max(0, initial=1.0), 1.0)[r[:, 29].astype(int)] if len(r) else np.zeros(0)

    def stirs(self, who: int) -> bool:
        return bool((self._air(who)[:, 20] > 0.0).any())

    def top_speed(self, who: int) -> float:
        """The fastest air there can be [m/s], for step limits."""
        r = self._air(who)
        noise = np.where(r[:, 0] == 4, 1.0, r[:, 16])
        fast = np.sqrt(r[:, 12] ** 2 + (r[:, 0] == 1) * (r[:, 13] ** 2 + r[:, 14] ** 2)) + 3.0 * np.abs(r[:, 12]) * noise
        return float((fast * self._most(r)).sum())

    def top_grip(self, who: int) -> float:
        return float(self._air(who)[:, 3].max(initial=0.0))

    def top_pull(self, who: int, lo=None, hi=None) -> float:
        """The strongest acceleration there can be [m/s^2]: at magnets' faces, at a spring's longest in the box ``lo`` to
        ``hi``."""
        r = self._mine(who)
        r = r[~np.isin(r[:, 0], AIR)]
        top = 0.0
        for q, w in zip(r, self._most(r), strict=True):
            if q[0] == 2:
                a = q[11] / 2.0  # the softened pole's field peaks within half a radius of it
                near = np.array([q[4:7] + s * (q[25] + k * a) * q[8:11] for s in (-1, 1) for k in (0.25, 0.5, 1.0, 1.5)])
                most = 2.0 * np.linalg.norm(act_at(q[None], near, 0 * near, who)[0], axis=1).max()
            elif q[0] == 3:
                most = abs(q[38]) * (1.0 + 3.0 * q[16])
            elif q[0] == 6:
                far = q[28] if lo is None else np.linalg.norm(np.maximum(np.abs(np.asarray(lo) - q[4:7]), np.abs(np.asarray(hi) - q[4:7])))
                most = q[39] * max(far, q[40])
            else:
                most = 0.0
            top += w * min(most, q[28])
        return float(top)

    def air(self, x: np.ndarray, who: int, rows=PLAIN) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return air_at(self.recs, x, who, self.weights(rows))

    def act(self, x: np.ndarray, v: np.ndarray, who: int, rows=PLAIN) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``act_at`` for points of these rows; ``kick`` applies it."""
        return act_at(self.recs, x, v, who, self.weights(rows))

    def pull(self, x: np.ndarray, who: int, rows=IRON_ROW) -> np.ndarray:
        """The acceleration alone, of what is at rest."""
        x = np.asarray(x, float).reshape(-1, 3)
        return self.act(x, np.zeros_like(x), who, rows)[0]

    def acts_on(self, who: int) -> bool:
        """Whether any of the forces is meant for ``who`` at all, now or later."""
        name = next(k for k, bit in FEELS.items() if bit == who)
        return any(getattr(f, name) for f in self._in.forces)

    # -- who else brings the wind, or keeps it off ---------------------------------------------------------------------
    def use_gas(self, gas, who: int) -> None:
        """A gas solver whose moving air the simulations ``who`` feel: inside its smoke that air already carries the wind
        of the forces smoke feels, so they leave those out there."""
        self._in.gas, self._in.gas_who = gas, int(who)

    def use_water(self, water) -> None:
        """A ``coupling.forces_gpu.Water``: no wind blows on what is under it."""
        self._in.water = water

    def in_mixture(self, name: str) -> bool:
        """Whether the gas gave solver ``name``'s loose material its air in its last step, this wind included."""
        m = getattr(self._in.gas, "mixture", None)
        return m is not None and bool(m.carries) and name in m.sources()

    def outside_gas(self, x: np.ndarray, who: int) -> np.ndarray:
        if self._in.gas is None or not self._in.gas_who & who:
            return np.ones(len(x), bool)
        return ~self._in.gas.simulated(x)

    def dry(self, x: np.ndarray) -> np.ndarray:
        """Share (0 to 1) of each point's surroundings that is not water."""
        return np.ones(len(x)) if self._in.water is None else 1.0 - self._in.water.share(x)

    def wind(self, x: np.ndarray, who: int, points=None, rows=PLAIN, only=None) -> tuple[np.ndarray, np.ndarray]:
        """The moving air a solver brings to points ``x`` itself: velocity (n, 3) and drag weight (n,), without what a gas
        carries there already. ``points``: a ``PointForces`` that does the sums (for points of one row); ``only``: a column
        of the records that must not be 0."""
        x, wt = np.asarray(x, float).reshape(-1, 3), self.weights(rows)
        recs = self.recs if only is None else self.recs[self.recs[:, only] != 0.0]
        u, w, _ = air_at(recs, x, who, wt) if points is None or np.ndim(rows) or only is not None else points.air(x, rows)
        inside = ~self.outside_gas(x, who)
        if inside.any():
            rest = recs[(recs[:, 1].astype(int) & FEELS["smoke"]) == 0]
            u[inside], w[inside], _ = air_at(rest, x[inside], who, wt[inside] if np.ndim(rows) else wt)
        return u, w


def pulled(f: ForceObject) -> set[str]:
    return {n.strip() for n in f.pulls.split(",") if n.strip()} if f.type == "magnet" else set()


def read_weights(text: str) -> tuple[dict[str, float], float]:
    """A force's Weights, "flag 0.5, crate 0, * 2": by name, and that of everything not named (``*``)."""
    out: dict[str, float] = {}
    for part in text.split(","):
        if not part.strip():
            continue
        name, _, number = part.strip().rpartition(" ")
        try:
            w = float(number)
        except ValueError:
            w = math.nan
        if not name.strip() or not abs(w) <= 1000.0:
            raise ValueError(f"weights must be names with a number each, -1000 to 1000 (flag 0.5, crate 0, * 1); got {part.strip()!r}")
        out[name.strip()] = w
    return out, out.pop("*", 1.0)


def rename_weights(text: str, new) -> str:
    """``text`` with each name put through ``new``."""
    w, rest = read_weights(text)
    return ", ".join([*(f"{new(n)} {v:g}" for n, v in w.items()), *([f"* {rest:g}"] if rest != 1.0 else [])])


def weight_table(forces, things) -> np.ndarray:
    """How strongly each force acts on each object: rows PLAIN and IRON_ROW, then ``things``."""
    out = np.ones((2 + len(things), len(forces)))
    for k, f in enumerate(forces):
        w, rest = read_weights(f.weights)
        out[:, k] = [rest, rest, *(w.get(o.name, rest) for o in things)]
        if f.type == "magnet":
            names = pulled(f)  # a solid by its material; loose material, water, cloth and hair only when named
            out[:, k] *= [0.0, 1.0, *(float(o.name in names or (hasattr(o, "sound_material") and is_iron(o))) for o in things)]
    return out


def feels(f: ForceObject, objects) -> bool:
    """Whether cloth, hair or loose material of ``objects`` can feel a force at all: weighed at 0, or not named by a magnet,
    it does not."""
    return bool(f.on and len(objects) and weight_table([f], objects)[2:].any())


def lengths(f: ForceObject) -> tuple[str, ...]:
    """The settings of a force that are sizes and grow with it."""
    return ("radius", "reach", "height", "gust_size", "rest", "near", "far",
            *(("across_near", "across_far") if f.zone == "tube" else ()))


def things(scene: Scene) -> list:
    """The objects a force can have a weight for."""
    return [*scene.rigid_boxes, *scene.breakables, *scene.garments, *scene.straps, *scene.hair, *scene.mpm_bodies,
            *scene.liquid_bodies, *scene.gas_domains]


def is_iron(obj) -> bool:
    """Whether an object's material is one a magnet pulls."""
    name = getattr(obj, "material", None)
    if name is None:
        from ..audio.modal.render import guess_material

        tag = getattr(obj, "sound_material", "auto") or "auto"
        name = guess_material(obj.density) if tag == "auto" else tag
    return name in MAGNETIC


def check_scene(scene: Scene, seen: set) -> None:
    """Validation (core/validate.py): names, kinds, numbers in range, what they ride on and pull."""
    from ..core import params as P
    from ..core.validate import check_choice, check_name

    boxes = {b.name for b in (*scene.rigid_boxes, *scene.animated_boxes)}
    for f in scene.forces:
        check_name(f.name)
        if f.name in seen:
            raise ValueError(f"object {f.name!r} appears twice")
        seen.add(f.name)
        check_choice(f.solver, ("force",), "solver")
        for k, spec in P.SPECS["force"].items():
            try:
                spec.check(k, getattr(f, k))
            except ValueError as e:
                raise ValueError(f"force {f.name!r}: {e}") from None
        if f.attach_to and f.attach_to not in boxes:
            raise ValueError(f"force {f.name!r} rides on {f.attach_to!r}, which is not a rigid or animated box")
        try:
            read_weights(f.weights)
        except ValueError as e:
            raise ValueError(f"force {f.name!r}: {e}") from None
        if not isinstance(f.anim, dict):
            raise ValueError(f"force {f.name!r}: anim must be {{channel: keys}}")
        try:
            at_frame(f, 0.0)
        except (ValueError, TypeError, IndexError) as e:
            raise ValueError(f"force {f.name!r}: keyframes: {e}") from None
