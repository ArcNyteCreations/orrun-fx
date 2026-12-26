# SPDX-License-Identifier: GPL-3.0-or-later
"""Taps, hoses and drains: water that comes into the full water and goes out of it through shapes, while they move, turn and
open and shut (docs/LIQUID.md "Taps, hoses and drains").

A metered inflow, or one with a speed, gives particles at the shape's surface wherever its water runs outwards. Each is born
at its own moment and has already gone the way since then when the substep starts, so a stream has no gaps or lumps, and
``litres`` a second come in to a particle whatever the steps. An inflow at rest is kept full. A metered outflow takes as many
particles as it is due, evenly out of its shape; any other takes all that enters. The pressure solve is told of both
(``TapSim.src``): a jet under water pushes the rest away, a pump draws it in.

New water goes into spare particles, so the arrays grow only when those run out. All random numbers come from counters: a run
that is resumed goes on bit for bit from the few numbers kept here (``state``, ``free``, ``calls``).

Drops (melted metal, any points with a mass and a time) fall in as well: ``Drops`` makes each the particles its mass is worth.
"""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import numpy as np

from .shapes import KINDS, Shape

ENTRIES = ("ft_tick", "ft_next", "ft_empty", "ft_spare", "ft_short", "ft_want", "ft_place", "ft_fill", "ft_push", "ft_take", "ft_in", "ft_out")
TAP = 40  # flip.slang: floats per flow and substep
GOLDEN = 0.5 * (math.sqrt(5.0) - 1.0)
JUMP = 200.0  # m/s: a shape that moves faster was put somewhere else, not swung
STATE = 15  # numbers kept per flow: its particles so far, the share of the next one, up to when it has given, set: 1, middle 3, turn 4,
# half size 3, rate
OFF, FULL, TAKES_ALL, TAKES = 0, 1, 2, 3


def quat(R) -> np.ndarray:
    """The quaternion (x, y, z, w) of a rotation matrix."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(np.asarray(R, np.float64)).as_quat()


def turn(q, v) -> np.ndarray:
    """``v`` turned by the quaternions ``q`` (both (m, 3 or 4), or one for all)."""
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def morton(p: np.ndarray) -> np.ndarray:
    """The order that keeps neighbours together."""
    lo, hi = p.min(0), p.max(0)
    g = ((p - lo) / np.maximum(hi - lo, 1e-12).max() * 1023.0).astype(np.uint64)
    key = np.zeros(len(p), np.uint64)
    for bit in range(10):
        for a in range(3):
            key |= ((g[:, a] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + a)
    return np.argsort(key, kind="stable")


class Flow:
    """One inflow or outflow. ``at(t)`` gives its numbers at a time: ``middle`` (world), ``turn`` (quaternion), ``half`` extents,
    ``on``, ``rate`` [m^3/s] or None (not metered), and an inflow's ``velocity`` (world), ``speed`` along its Z, ``push``,
    ``inherit``, ``spread`` [degrees]. ``shape(half)`` makes its shape."""

    def __init__(self, out: bool, at, shape, seed: int = 0):
        self.out, self.at, self.shape, self.seed = bool(out), at, shape, int(seed)


class Drops(Flow):
    """Water that comes in as drops: ``rows`` of (seconds, x, y, z, m^3), each a ball of particles at rest but for ``velocity``.
    What a drop has over whole particles goes to the next, so together they come in to a particle."""

    def __init__(self, rows, dx: float, velocity=(0.0, 0.0, 0.0), seed: int = 0):
        from .shapes import Shape

        rows = np.asarray(rows, np.float64).reshape(-1, 5)
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        done = np.floor(np.cumsum(rows[:, 4]) * 8.0 / dx**3 + 0.5).astype(np.int64)
        many = np.diff(done, prepend=0)
        which = np.repeat(np.arange(len(rows)), many)
        n = len(which)
        rng = np.random.default_rng([int(seed), 0xD209])
        way = rng.normal(size=(n, 3))
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-12)[:, None]
        # a ball as big as the drop's particles; one alone stays where the drop is
        radius = np.where(many[which] > 1, np.cbrt(3.0 / (4.0 * math.pi) * many[which] * dx**3 / 8.0), 0.0)
        self.x = rows[which, 1:4] + way * (radius * np.cbrt(rng.uniform(size=n)))[:, None]
        self.born = rows[which, 0]
        self.velocity = np.asarray(velocity, np.float64)
        here = {"middle": rows[0, 1:4] if len(rows) else np.zeros(3), "turn": np.array([0.0, 0.0, 0.0, 1.0]), "half": np.full(3, dx),
                "on": True, "rate": None, "velocity": self.velocity, "speed": 0.0, "push": 0.0, "inherit": 0.0, "spread": 0.0}
        super().__init__(False, lambda t: here, lambda half: Shape("box", half), seed)

    def by(self, t: float) -> int:
        """How many particles have come by ``t``."""
        return int(np.searchsorted(self.born, t, side="right"))


class Taps:
    """Joins ``core`` to its ``flows``. ``most``: particles there may be."""

    def __init__(self, core, flows: list[Flow], most: int = 50_000_000):
        from ..simkit.prims import Kernels, buffer

        self.core, self.flows, self.most = core, list(flows), int(most)
        self.k = Kernels.get(core.rp, "flip.slang", ENTRIES)
        self._buffer = buffer
        # made again from the flows, so not checkpointed: buffers, sizes, shapes, what this call does
        self._now = SimpleNamespace(b={}, parts=0, room=0, wants=0, places=0, held=0, meters=[], shapes={}, mouths={}, full={}, call=None,
                                    grids={}, last=None)
        core.bufs["tap_info"] = buffer(core.dev, 256)
        self._now.b["count"] = buffer(core.dev, 32)
        core.taps = self
        self.fit_cells()
        self.reset()

    def reset(self) -> None:
        self.time, self.calls = 0.0, 0
        self.late = 0.0  # seconds the water stood frozen out of view: what still has to fall comes that much later
        self.free = max(self.core.n - len(self.core._x0[0]), 0)  # (the core keeps what it has grown to)
        self.speed = 0.0  # the fastest water about to come in, or shape about to move
        self.state = np.zeros((len(self.flows), STATE))
        self.given = self.taken = self.missing = 0  # particles so far; those there was no room for
        self.was_on = np.zeros(len(self.flows), bool)
        self.busy = False  # water came in or went out in the last call
        self._last_step = 0.0  # s, the last call's substep

    # -- buffers ----------------------------------------------------------------------------------------------------
    def fit_cells(self) -> None:
        """The table over the grid's cells, at the pool's size."""
        c = self.core
        self._now.b["src"] = self._buffer(c.dev, 0, np.zeros(64 * max(c.cap, 1), np.int32))
        self._write_info()

    def _hold(self, name: str, data: np.ndarray) -> None:
        """Copy ``data`` into the buffer ``name``, made bigger when it does not fit."""
        b, raw = self._now.b, np.ascontiguousarray(data).view(np.uint8).ravel()
        if name not in b or b[name].size < raw.size:
            b[name] = self._buffer(self.core.dev, max(2 * raw.size, 256))
        if raw.size:
            b[name].copy_from_numpy(raw)

    def _fit(self) -> None:
        from ..simkit.prims import Scan

        c, now = self.core, self._now
        if c.n != now.parts:
            now.parts = c.n
            for name in ("spare", "spare_sum"):
                now.b[name] = self._buffer(c.dev, 4 * c.n)
            now.scan_spare = Scan(c.rp, c.n)
            c._drop_recordings()
        wants = now.room + now.places
        if wants != now.wants:
            now.wants = wants
            for name in ("want", "want_sum", "place"):
                now.b[name] = self._buffer(c.dev, 4 * wants)
            now.scan_want = Scan(c.rp, wants)
            c._drop_recordings()

    def _write_info(self) -> None:
        c, now = self.core, self._now
        raw = struct.pack("<15Q4i", *[c._addr(now.b.get(k)) for k in (
            "rows", "born", "first", "places", "cells", "held", "who", "grid", "spare", "spare_sum", "want", "want_sum", "place",
            "src", "count")], len(self.flows), now.room, now.places, now.held)
        c.bufs["tap_info"].copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    # -- a call: aim (how fast, and room), begin (its substeps), [more, make_room], end -----------------------------------
    def aim(self, dt: float) -> None:
        """What the flows do over the next ``dt`` seconds, and room for the water that takes."""
        now, c = self._now, self.core
        rows, fast, need = [], 0.0, 0.0
        for i, f in enumerate(self.flows):
            now_, q, s = f.at(self.time), f.at(self.time + dt), self.state[i]
            q = {**q, "on": now_["on"], "rate": q["rate"] if q["rate"] is None else 0.5 * (q["rate"] + now_["rate"])}
            mid, half = np.asarray(q["middle"], np.float64), np.asarray(q["half"], np.float64)
            rot = np.asarray(q["turn"], np.float64)
            was, was_rot = (s[4:7].copy(), s[7:11].copy()) if s[3] else (
                np.asarray(now_["middle"], np.float64), np.asarray(now_["turn"], np.float64))
            if float(was_rot @ rot) < 0.0:
                was_rot = -was_rot
            v = (mid - was) / dt
            if float(np.linalg.norm(v)) > JUMP:
                was, was_rot, v = mid, rot, np.zeros(3)
            # the turn between the two, as a spin
            u = was_rot[3] * rot[:3] - rot[3] * was_rot[:3] + np.cross(was_rot[:3], rot[:3])
            size = float(np.linalg.norm(u))
            spin = u / size * 2.0 * math.atan2(size, float(was_rot @ rot)) / dt if size > 1e-12 else np.zeros(3)
            r = SimpleNamespace(q=q, mid=mid, rot=rot, was=was, was_rot=was_rot, v=v, spin=spin, half=half, kind=OFF, rate=0.0, mouth=None)
            moving = float(np.linalg.norm(v)) + float(np.linalg.norm(spin)) * float(np.linalg.norm(half))
            if isinstance(f, Drops):
                many = max(f.by(self.time - self.late + dt) - int(s[0]), 0)
                need += many
                if many:
                    fast = max(fast, float(np.linalg.norm(f.velocity)) + dt * float(np.linalg.norm(c.gravity)))
            elif q["on"]:
                if f.out:
                    r.kind, r.rate = (TAKES_ALL, 0.0) if q["rate"] is None else (TAKES, max(float(q["rate"]), 0.0))
                else:
                    self._pour(i, f, r)
                    if r.mouth is not None:
                        fast = max(fast, r.fast + abs(float(q["inherit"])) * moving)
                        need += r.rate * dt * 8.0 / c.dx**3 + 2.0
                    elif r.kind == FULL:
                        fast = max(fast, abs(float(q["inherit"])) * moving)
                        need += len(self._places(i, half)[0]) if s[3] == 0 else 0
            rows.append(r)
        self.speed = fast
        now.call = SimpleNamespace(rows=rows)
        if not c.n:
            need = max(need, 1.0)
        if need > self.most:
            raise ValueError(f"water: {need:,.0f} particles would come in at once; use a bigger cell or fewer litres a second")
        if need > self.free:
            self._grow(int(need) - self.free)
            if getattr(getattr(c.ocean, "_now", None), "written", False):  # its list of the spare ones is as long as there are particles
                c.ocean.refit()

    def _grow(self, short: int) -> None:
        c = self.core
        n = min(c.n + max(int(1.25 * short), c.n // 2, 4096), self.most)
        self.free += max(n - c.n, 0)
        c.grow(n)

    def _shape_of(self, i: int, half) -> SimpleNamespace:
        """The flow's shape at this size, with what is worked out from it once."""
        now, key = self._now, np.round(np.asarray(half, np.float64), 9).tobytes()
        kept = now.shapes.get(i)
        if kept is None or kept.key != key:
            shape = self.flows[i].shape(half)
            kept = now.shapes[i] = SimpleNamespace(key=key, shape=shape, mouth=None, places=None)
        return kept

    def _places(self, i: int, half):
        kept = self._shape_of(i, half)
        if kept.places is None:
            kept.places = places(kept.shape, self.core.dx)
        return kept.places

    def _pour(self, i: int, f: Flow, r) -> None:
        """How an inflow's water leaves it: ``r.rate`` [m^3/s] through ``r.mouth``, or ``r.kind`` FULL."""
        q, kept = r.q, self._shape_of(i, r.half)
        rate = q["rate"]
        back = r.rot * np.array([-1.0, -1.0, -1.0, 1.0])
        flow = turn(back, np.asarray(q["velocity"], np.float64)) + np.array([0.0, 0.0, float(q["speed"])])  # in the shape's frame
        push = float(q["push"])
        if rate is not None and not rate > 0.0:
            return
        still = not float(np.abs(flow).max()) > 0.0 and push == 0.0
        if still and rate is None:
            r.kind = FULL
            return
        if still:
            flow = np.array([0.0, 0.0, 1.0])
        if kept.mouth is None:
            p, n, a = kept.shape.surface()
            o = morton(p)
            kept.mouth = (p[o], n[o], a[o])
        p, n, a = kept.mouth
        through = np.maximum(n @ flow + push, 0.0) * a
        total = float(through.sum())
        if not total > 0.0:
            return
        narrow = 1.0
        if rate is None:
            rate = total
        elif still or rate > total:  # as fast as that much needs
            flow, push, through = flow * (rate / total), push * (rate / total), through * (rate / total)
        elif push == 0.0 and kept.shape.kind != "model":  # less than the whole mouth carries at that speed: a thinner stream
            # (a model may be a ring or a row of holes: its water comes from all of it, in drops)
            narrow = math.sqrt(rate / total)
        r.rate = float(rate)
        r.mouth = SimpleNamespace(p=p, n=n, a=a, sums=np.cumsum(through), flow=flow, push=push, narrow=narrow,
                                  middle=(p * through[:, None]).sum(0) / through.sum())
        r.fast = (float(np.linalg.norm(flow)) + abs(push)) / math.cos(math.radians(min(float(q["spread"]), 80.0)))

    def begin(self, dt: float, k: int) -> None:
        """The call's ``k`` substeps: what comes in and where every shape is in each."""
        c, now = self.core, self._now
        rows, h = now.call.rows, dt / k
        born, step_of = [], []
        table = np.zeros((k, len(rows), TAP), np.float32)
        self._layout(rows)
        for i, r in enumerate(rows):
            s = self.state[i]
            at = (np.arange(k) * h / dt)[:, None]
            mid = r.was + at * (r.mid - r.was)
            rot = r.was_rot + at * (r.rot - r.was_rot)
            rot /= np.linalg.norm(rot, axis=1)[:, None]
            t = table[:, i]
            kept = self._shape_of(i, r.half)
            t[:, 0:3], t[:, 3:7], t[:, 7:10] = mid, rot, kept.shape.half
            t[:, 10], t[:, 11], t[:, 12] = KINDS.index(kept.shape.kind), kept.shape.skin, r.kind
            if r.kind == FULL:
                t[:, 14:17], t[:, 17:20] = float(r.q["inherit"]) * r.v, float(r.q["inherit"]) * r.spin
                t[:, 20:24] = now.full[i]
            if i in now.grids:
                t[:, 24:29] = now.grids[i]
            t[:, 29] = np.array([(self.calls * 4096 + 7919 * i + self.flows[i].seed) & 0x3FFFFFFF], np.uint32).view(np.float32)[0]
            per = 8.0 / c.dx**3  # particles in a cubic metre
            if r.kind == TAKES:
                due = np.floor(s[1] + r.rate * per * h * np.arange(k + 1))
                t[:, 13] = np.diff(due)
            if r.mouth is not None or isinstance(self.flows[i], Drops):
                x, step = self._births(i, r, dt, h, k) if r.mouth is not None else self._falls(i, r, dt, h, k)
                born.append(x)
                step_of.append(step)
        step = np.concatenate(step_of) if step_of else np.zeros(0, np.int64)
        order = np.argsort(step, kind="stable")
        x = np.concatenate(born)[order] if born else np.zeros((0, 6))
        first = np.searchsorted(step[order], np.arange(k + 1)).astype(np.uint32)
        room = int(np.max(np.diff(first)))
        if room > now.room or not now.room:
            now.room = 1 << max(6, math.ceil(math.log2(max(room, 1))))
        now.call.k = k
        self._fit()
        self._hold("rows", table)
        self._hold("born", x.astype(np.float32))
        self._hold("first", first)
        self._write_info()
        c._write_info()  # (it points at the flows from the first call on)
        self.rewind()

    def _layout(self, rows) -> None:
        """The places the inflows at rest keep full, the models' grids and which outflows are metered: written when they
        change."""
        now, c = self._now, self.core
        full = [i for i, r in enumerate(rows) if r.kind == FULL]
        key = tuple((i, self._shape_of(i, r.half).key if i in full or self.flows[i].out else b"", r.kind == TAKES) for i, r in enumerate(rows))
        if key == now.last:
            return
        now.last = key
        places, cells, off, buckets, now.full = [], [], 0, 0, {}
        for i in full:
            p, table, n, many = self._places(i, rows[i].half)
            p = p.copy()
            p[:, 3] += buckets
            p[:, 6] = i
            places.append(p)
            cells.append(np.where(table > 0, table + buckets, 0))
            now.full[i] = np.array([off, *n], np.float32)
            if off >= 1 << 24:
                raise ValueError("water: an inflow's shape is too big for its cells; use a bigger cell")
            off += table.size
            buckets += many
        now.held = buckets
        count = sum(len(p) for p in places)
        if count != now.places:
            now.places = count
            c._drop_recordings()
        self._hold("places", np.concatenate(places).astype(np.int32) if places else np.zeros(8, np.int32))
        self._hold("cells", np.concatenate(cells).astype(np.uint32) if cells else np.zeros(1, np.uint32))
        self._hold("held", np.zeros(buckets + 2 * len(rows), np.uint32))
        grids, off, now.grids = [], 0, {}
        for i, r in enumerate(rows):
            shape = self._shape_of(i, r.half).shape
            if self.flows[i].out and shape.kind == "model":
                v, n, step = shape.grid()
                now.grids[i] = np.array([off, *n, step], np.float32)
                grids.append(v)
                off += len(v)
        self._hold("grid", np.concatenate(grids) if grids else np.zeros(1, np.float32))
        meters = [i for i, r in enumerate(rows) if r.kind == TAKES]
        if len(meters) != len(now.meters):
            c._drop_recordings()
        now.meters = meters
        self._hold("who", np.array(meters or [0], np.uint32))

    def _births(self, i: int, r, dt: float, h: float, k: int):
        """((m, 6) places and velocities at the start of the substep each comes in at, (m,) those substeps)."""
        c, s, m, q = self.core, self.state[i], r.mouth, r.q
        T = self.time
        # up to the start of the last substep: what is born during it comes in at the next call's first
        begin, end = (max(s[2], T - self._last_step), T + dt - h) if s[3] else (T, T + dt - h)
        per = r.rate * 8.0 / c.dx**3
        carry = s[1] + per * max(end - begin, 0.0)
        n = int(math.floor(carry + 1e-9))
        born = begin + (np.arange(n) + 1.0 - s[1]) / per
        r.after = (s[0] + n, max(carry - n, 0.0), max(end, begin))
        j = s[0] + np.arange(n, dtype=np.float64)
        rng = np.random.default_rng([self.flows[i].seed, i, int(s[0])])
        pick = np.minimum(np.searchsorted(m.sums, np.mod((j + 0.5) * GOLDEN, 1.0) * m.sums[-1], side="right"), len(m.p) - 1)
        p, nrm = m.p[pick], m.n[pick]
        jit = rng.uniform(-0.5, 0.5, (n, 3)) * np.sqrt(m.a[pick])[:, None]
        p = p + jit - (jit * nrm).sum(1)[:, None] * nrm
        if m.narrow < 1.0:
            along = m.flow / np.linalg.norm(m.flow)
            off = p - m.middle
            flat = off - (off @ along)[:, None] * along
            p = p - (1.0 - m.narrow) * flat
        at = ((born - T) / dt)[:, None]
        rot = r.was_rot + at * (r.rot - r.was_rot)
        rot /= np.linalg.norm(rot, axis=1)[:, None]
        arm = turn(rot, p)
        x = r.was + at * (r.mid - r.was) + arm
        v = turn(rot, m.flow + m.push * nrm)
        if float(q["spread"]) > 0.0:
            size = np.linalg.norm(v, axis=1)[:, None]
            d = v / np.maximum(size, 1e-12)
            a = np.cross(d, np.where(np.abs(d[:, :1]) < 0.7, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]))
            a /= np.maximum(np.linalg.norm(a, axis=1)[:, None], 1e-12)
            z = rng.uniform(0.0, 1.0, (n, 2))
            rad, phi = (np.sqrt(z[:, :1]) * math.tan(math.radians(float(q["spread"]))), 2.0 * math.pi * z[:, 1:])
            v = v + size * rad * (np.cos(phi) * a + np.sin(phi) * np.cross(d, a))
        v = v + float(q["inherit"]) * (r.v + np.cross(np.broadcast_to(r.spin, arm.shape), arm))
        step = np.clip(np.ceil((born - T) / h - 1e-9), 0, k - 1).astype(np.int64)
        age = (T + step * h - born)[:, None]
        g = np.asarray(c.gravity)
        return np.column_stack([x + v * age + 0.5 * g * age**2, v + g * age]), step

    def _falls(self, i: int, r, dt: float, h: float, k: int):
        """``_births`` of drops: each comes in at the first substep that starts once it is there."""
        f, s, T = self.flows[i], self.state[i], self.time
        assert isinstance(f, Drops)
        first = int(s[0])
        due = slice(first, max(f.by(T - self.late + dt - h), first))  # (one born during the last substep comes in at the next call's first)
        r.after = (float(due.stop), 0.0, T + dt - h)
        born = np.maximum(f.born[due] + self.late, T - self._last_step)  # (older: they were there before the shot began)
        step = np.clip(np.ceil((born - T) / h - 1e-9), 0, k - 1).astype(np.int64)
        age = np.maximum(T + step * h - born, 0.0)[:, None]
        g = np.asarray(self.core.gravity)
        return np.column_stack([f.x[due] + f.velocity * age + 0.5 * g * age**2, f.velocity + g * age]), step

    def rewind(self) -> None:
        """The call's counts back to its start."""
        self._now.b["count"].copy_from_numpy(np.zeros(32, np.uint8))

    def _counts(self) -> np.ndarray:
        from ..simkit.readback import fetch

        return fetch(self.core.dev, self._now.b["count"]).view(np.uint32)[:8].copy()

    def more(self) -> bool:
        """Whether water had no spare particle to go into (the call is then done again, with more of them)."""
        self._now.seen = self._counts()
        return bool(self._now.seen[2]) and self.core.n < self.most

    def make_room(self) -> None:
        c = self.core
        self._grow(int(self._now.seen[2]))
        self._fit()
        if c.ocean is not None:  # (it keeps lists of the spare ones too)
            c.ocean.refit()
        self._write_info()

    def end(self, dt: float, k: int) -> None:
        seen = self._now.seen
        self.free = int(seen[5])
        self.missing += int(seen[2])
        came = int(seen[6]) - int(seen[2])
        self.given += came
        self.taken += int(seen[4])
        self.busy = bool(came or seen[4])
        self._keep(dt, dt / k)

    def skip(self) -> None:
        """A call in which no water was simulated."""
        self.busy = False

    def _keep(self, dt: float, h: float) -> None:
        for i, (s, r) in enumerate(zip(self.state, self._now.call.rows, strict=True)):
            self.was_on[i] = bool(r.q["on"])
            if hasattr(r, "after"):
                s[0], s[1], s[2] = r.after
            else:
                s[1] = (s[1] + r.rate * 8.0 / self.core.dx**3 * dt) % 1.0 if r.kind == TAKES else 0.0
                s[2] = self.time + dt - h
            s[3], s[4:7], s[7:11], s[11:14], s[14] = 1.0, r.mid, r.rot, r.half, r.rate if r.kind == TAKES else 0.0
        self._last_step = h
        self.time += dt
        self.calls += 1

    def stirs(self, t: float) -> bool:
        """Whether sleeping water has to wake for a tap or drain at ``t``: one pours, or was moved, turned on or resized since."""
        for i, f in enumerate(self.flows):
            q, s = f.at(t), self.state[i]
            if isinstance(f, Drops):
                if f.by(t - self.late) > int(s[0]):
                    return True
                continue
            if not q["on"]:
                continue
            still = bool(s[3]) and np.allclose(q["middle"], s[4:7], atol=1e-9) and abs(float(np.dot(q["turn"], s[7:11]))) > 1.0 - 1e-12 \
                and np.allclose(q["half"], s[11:14], atol=1e-9)
            if not still or not self.was_on[i]:
                return True
            pours = q["rate"] > 0 if q["rate"] is not None else (
                bool(np.any(np.asarray(q["velocity"]))) or q["speed"] != 0 or q["push"] != 0)
            if pours and (not f.out or q["rate"] is not None and q["rate"] > s[14] * (1.0 + 1e-9)):  # (a pump that turned up)
                return True
        return False

    def pause(self, t: float) -> None:
        """The water slept until ``t``: go on from there."""
        if abs(float(t) - self.time) > 1e-6:
            self.state[:, 3] = 0.0  # (where a shape was when it fell asleep says nothing of its speed now)
        self.time = float(t)

    # -- the substep ------------------------------------------------------------------------------------------------
    def _go(self, rec, kernel: str, count: int, h: float) -> None:
        from .core import CHUNK

        for off in range(0, count, CHUNK):
            rec.dispatch(self.k[kernel], min(CHUNK, count - off), self.core._push(h, off), barrier=off + CHUNK >= count)

    def record_in(self, rec, h: float) -> None:
        c, now = self.core, self._now
        b = now.b
        self._go(rec, "ft_tick", 1, h)
        if now.places:
            self._go(rec, "ft_empty", now.held + 2 * len(self.flows), h)
        self._go(rec, "ft_spare", c.n, h)
        self._go(rec, "ft_short", now.places, h)
        self._go(rec, "ft_want", now.wants, h)
        now.scan_spare.record(rec, b["spare"], b["spare_sum"], c.n)
        now.scan_want.record(rec, b["want"], b["want_sum"], now.wants)
        self._go(rec, "ft_place", now.wants, h)
        self._go(rec, "ft_fill", c.n, h)

    def record_out(self, rec, h: float) -> None:
        c, now = self.core, self._now
        self._go(rec, "ft_push", now.room, h)
        if any(f.out for f in self.flows):
            self._go(rec, "ft_take", c.n, h)
        for _ in now.meters:
            self._go(rec, "ft_in", c.n, h)
            now.scan_spare.record(rec, now.b["spare"], now.b["spare_sum"], c.n)
            self._go(rec, "ft_out", c.n, h)
            self._go(rec, "ft_next", 1, h)

    # -- checkpoints ------------------------------------------------------------------------------------------------
    def after_restore(self) -> None:
        now = self._now
        now.parts = now.wants = now.room = 0  # its buffers may be of another size than the saved run's
        now.last = None
        now.places = 0
        now.meters = []
        self.fit_cells()


def places(shape: Shape, dx: float):
    """The places ``shape`` is kept full at: ((m, 8) rows of flip.slang's ``places``, its lattice's cells as bucket + 1, the
    lattice's size, how many buckets there are). A bucket is a cell of water, eight places where all of it is inside."""
    from ..core.validate import MAX_PARTICLES

    c = shape.lattice(0.5 * dx, MAX_PARTICLES)
    half = np.ceil(shape.half / (0.5 * dx)).astype(np.int64)
    half += half % 2  # (whole cells to each side)
    n, q = 2 * half, c + half
    big = q >> 1
    used, bucket, size = np.unique(big[:, 0] + half[0] * (big[:, 1] + half[1] * big[:, 2]), return_inverse=True, return_counts=True)
    rank = np.empty(len(c), np.int64)
    rank[np.argsort(bucket, kind="stable")] = np.arange(len(c)) - np.repeat(np.cumsum(size) - size, size)
    rows = np.zeros((len(c), 8), np.int64)
    rows[:, :3], rows[:, 3], rows[:, 4], rows[:, 5], rows[:, 7] = c, bucket, rank, size[bucket], len(c)
    table = np.zeros(int(np.prod(n)), np.int64)
    table[q[:, 0] + n[0] * (q[:, 1] + n[1] * q[:, 2])] = bucket + 1
    return rows, table, n, len(used)
