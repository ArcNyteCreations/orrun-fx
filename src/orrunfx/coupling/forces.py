# SPDX-License-Identifier: GPL-3.0-or-later
"""Force objects (wind, vortex, magnet: ``scene.forces``, docs/FORCES.md) as numbers every simulation can read.

``ForceField`` turns the scene's force objects into records for one moment of the shot. A simulation asks it for the air
at its points (``air``: velocity, how much of the drag to apply, how fast it carries material along bodily) and for the
acceleration magnets give iron there (``pull``), either here in numpy or in its own shader from ``buffer``
(simkit/shaders/forces.slang, the same formulas).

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
KIND = {"wind": 0, "vortex": 1, "magnet": 2}
SHAPE = {"everywhere": 0, "beam": 1, "ball": 2}
# floats of the buffer: a head (count, time, waves), the gust waves, then REC floats per force:
# 0 kind, 1 who feels it, 2 shape, 3 grip, 4-6 position, 7 reach (0: none), 8-10 axis, 11 radius, 12 speed, 13 inflow,
# 14 lift, 15 height, 16 gusts, 17 1 / gust size, 18 gust seed offset, 19 gust rate, 20 stir, 21 tan(spread),
# 24 pole strength [T m^2], 25 half length, 26 pole softening^2, 27 boost (negative: repels), 28 largest acceleration,
# 29 this magnet's bit in the masks that say which magnets pull a thing
HEAD, WAVE, WAVES, REC = 8, 8, 8, 32
MU0 = 4.0e-7 * math.pi
SATURATION = 1.71e6  # A/m, magnetisation of saturated iron
IRON = 7870.0  # kg/m^3
AIR_DENSITY = 1.2  # kg/m^3, as the gas solver's box drag
BOX_DRAG = 1.05  # drag coefficient of a box
MAX_PULL = 5000.0  # m/s^2: a pole face is no harder to simulate than this
MAGNETIC = {"iron", "steel", "cast_iron", "spring_steel", "sheet_steel"}  # materials a magnet pulls by itself
ALL = 2**24 - 1  # the mask of iron: every magnet pulls it (magnets past the 24th share the last bit)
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


def record(p: dict, x: np.ndarray, R: np.ndarray, bit: int = 1) -> np.ndarray:
    r = np.zeros(REC)
    radius = max(float(p["radius"]), 1e-4)
    size = max(float(p["gust_size"]), 1e-3)
    r[0], r[1] = KIND[p["type"]], sum(bit for k, bit in FEELS.items() if p[k])
    r[2], r[3] = SHAPE[p["shape"]], p["grip"]
    r[4:7], r[7], r[8:11], r[11] = x, p["reach"], R[:, 2], radius
    r[12], r[13], r[14], r[15] = p["speed"], p["inflow"], p["lift"], p["height"]
    r[16], r[17], r[18] = p["gusts"], 1.0 / size, 7.31 * (int(p["seed"]) % 997)
    r[19] = 2.0 * abs(float(p["speed"])) / size
    r[20], r[21] = p["stir"], math.tan(math.radians(p["spread"]))
    if p["type"] == "magnet":
        r[24] = 0.25 * p["strength"] * radius**2  # a pole's charge: far off, a uniformly magnetised bar
        r[25] = 0.5 * max(float(p["height"]), radius)
        r[26] = 0.25 * radius**2  # its face field then peaks at 0.4 of the strength, as a bar's does
        r[27] = p["boost"] * (-1.0 if p["repel"] else 1.0)
        r[28], r[29] = MAX_PULL, bit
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


def air_at(recs: np.ndarray, t: float, x: np.ndarray, who: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Air of the forces ``who`` feels at points ``x``: velocity (n, 3), drag weight (n,), stirring rate (n,)."""
    x = np.asarray(x, float).reshape(-1, 3)
    U, W, S = np.zeros_like(x), np.zeros(len(x)), np.zeros(len(x))
    for r in recs:
        if r[0] == 2 or not int(r[1]) & who:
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
                u = u + (np.abs(speed) * r[16])[:, None] * gusts((d - axis * (r[12] * t)) * r[17] + r[18])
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
                u = u + (abs(r[12]) * swirl * r[16])[:, None] * gusts(d * r[17] + r[18], r[19] * t)
        U += edge[:, None] * u
        W = np.maximum(W, (1.0 - (1.0 - edge) ** 4) * r[3])
        S = np.maximum(S, edge * r[20])
    return U, W, S


def pull_at(recs: np.ndarray, x: np.ndarray, who: int, mask=ALL) -> np.ndarray:
    """Acceleration (n, 3) [m/s^2] magnets give iron at points ``x``: M grad|B| / density. ``mask``: which magnets pull,
    one for all points or one each (``ForceField.magnets``)."""
    x = np.asarray(x, float).reshape(-1, 3)
    out = np.zeros_like(x)
    for r in recs:
        if r[0] != 2 or not int(r[1]) & who:
            continue
        d, axis = x - r[4:7], r[8:11]
        edge = _fade(np.linalg.norm(d, axis=1) / r[7]) if r[7] > 0.0 else np.ones(len(x))
        d1, d2 = d - r[25] * axis, d + r[25] * axis
        q1, q2 = (d1**2).sum(1) + r[26], (d2**2).sum(1) + r[26]
        c1, c2 = r[24] / q1**1.5, r[24] / q2**1.5
        B = c1[:, None] * d1 - c2[:, None] * d2
        size = np.linalg.norm(B, axis=1)
        e = B / np.maximum(size, 1e-30)[:, None]
        grad = (c1 - c2)[:, None] * e - 3.0 * ((c1 / q1 * (d1 * e).sum(1))[:, None] * d1
                                               - (c2 / q2 * (d2 * e).sum(1))[:, None] * d2)
        m = 3.0 / MU0 * size
        g = (r[27] * edge * m / (1.0 + m / SATURATION) / IRON)[:, None] * grad
        big = np.linalg.norm(g, axis=1)
        out += np.where((size > 1e-12) & ((np.asarray(mask) & int(r[29])) != 0), np.minimum(1.0, r[28] / np.maximum(big, 1e-30)), 0.0)[:, None] * g
    return out


class ForceField:
    """The scene's force objects now. One is shared by every simulation; the Force Solver moves it on in time."""

    def __init__(self, forces: list[ForceObject], fps: float = 24.0):
        self.fps = float(fps)
        self.time = 0.0
        self.recs = np.zeros((0, REC))
        # not walked by checkpoints: made from the scene
        self._in = SimpleNamespace(forces=list(forces), bufs={}, gas=None, gas_who=0, water=None,
                                   bits=magnet_bits(forces))
        self.advance(0.0)

    def advance(self, t: float, frames: dict | None = None) -> None:
        """The forces at ``t`` seconds; ``frames``: where the boxes they ride on are."""
        self.time = float(t)
        rows = []
        for f, bit in zip(self._in.forces, self._in.bits, strict=True):
            p = at_frame(f, self.time * self.fps)
            if p["on"]:
                rows.append(record(p, *pose(p, frames), bit))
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
        f = np.zeros(HEAD + WAVE * WAVES + REC * max(len(self._in.forces), 1), np.float32)
        f[0], f[1], f[2] = len(self.recs), self.time, WAVES
        f[HEAD : HEAD + WAVE * WAVES] = GUSTS.ravel()
        f[HEAD + WAVE * WAVES :][: self.recs.size] = self.recs.ravel()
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

    def has_air(self, who: int) -> bool:
        r = self._mine(who)
        return bool((r[:, 0] != 2).any())

    def has_pull(self, who: int) -> bool:
        r = self._mine(who)
        return bool((r[:, 0] == 2).any())

    def stirs(self, who: int) -> bool:
        r = self._mine(who)
        return bool(((r[:, 0] != 2) & (r[:, 20] > 0.0)).any())

    def top_speed(self, who: int) -> float:
        """The fastest air there can be [m/s], for step limits."""
        r = self._mine(who)
        r = r[r[:, 0] != 2]
        fast = np.sqrt(r[:, 12] ** 2 + (r[:, 0] == 1) * (r[:, 13] ** 2 + r[:, 14] ** 2)) + 3.0 * np.abs(r[:, 12]) * r[:, 16]
        return float(fast.sum())

    def top_grip(self, who: int) -> float:
        r = self._mine(who)
        return float(r[r[:, 0] != 2][:, 3].max(initial=0.0))

    def top_pull(self, who: int) -> float:
        """The strongest pull there can be [m/s^2] (at the poles' faces)."""
        r = self._mine(who)
        r = r[r[:, 0] == 2]
        if not len(r):
            return 0.0
        a = r[:, 11] / 2.0  # the softened pole's field peaks within half a radius of it
        near = [r[:, 4:7] + s * (r[:, 25] + k * a)[:, None] * r[:, 8:11] for s in (-1, 1) for k in (0.25, 0.5, 1.0, 1.5)]
        return float(2.0 * np.linalg.norm(pull_at(r, np.concatenate(near), who), axis=1).max())

    def air(self, x: np.ndarray, who: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return air_at(self.recs, self.time, x, who)

    def pull(self, x: np.ndarray, who: int, mask=ALL) -> np.ndarray:
        return pull_at(self.recs, x, who, mask)

    def magnets(self, obj) -> int:
        """Which magnets pull an object: all of them if it is iron, else those that name it under Also pulls."""
        if hasattr(obj, "sound_material") and is_iron(obj):  # a solid; loose material and water only when named
            return ALL
        return sum({bit for f, bit in zip(self._in.forces, self._in.bits, strict=True) if obj.name in pulled(f)})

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

    def wind(self, x: np.ndarray, who: int, points=None) -> tuple[np.ndarray, np.ndarray]:
        """The moving air a solver brings to points ``x`` itself: velocity (n, 3) and drag weight (n,), without what a gas
        carries there already. ``points``: a ``PointForces`` that does the sums."""
        x = np.asarray(x, float).reshape(-1, 3)
        u, w, _ = self.air(x, who) if points is None else points.air(x)
        inside = ~self.outside_gas(x, who)
        if inside.any():
            rest = self.recs[(self.recs[:, 1].astype(int) & FEELS["smoke"]) == 0]
            u[inside], w[inside], _ = air_at(rest, self.time, x[inside], who)
        return u, w


def magnet_bits(forces) -> list[int]:
    out, k = [], 0
    for f in forces:
        out.append(1 << min(k, 23) if f.type == "magnet" else 0)
        k += f.type == "magnet"
    return out


def pulled(f: ForceObject) -> set[str]:
    return {n.strip() for n in f.pulls.split(",") if n.strip()} if f.type == "magnet" else set()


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
        if not isinstance(f.anim, dict):
            raise ValueError(f"force {f.name!r}: anim must be {{channel: keys}}")
        try:
            at_frame(f, 0.0)
        except (ValueError, TypeError, IndexError) as e:
            raise ValueError(f"force {f.name!r}: keyframes: {e}") from None
