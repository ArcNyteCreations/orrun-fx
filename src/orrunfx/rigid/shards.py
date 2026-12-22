# SPDX-License-Identifier: GPL-3.0-or-later
"""Shards of cracks for the Slang rigid solver (simkit/shaders/rigid_shards.slang): as many per square metre of crack as
asked for, laid over the crack, flying and piling up as balls. Renders draw them as shapes (destruction/looks.py)."""

from __future__ import annotations

import struct

import numpy as np

from ..simkit.prims import HashGrid, Kernels, buffer
from ..simkit.readback import fetch

ENTRIES = ("rb_shard_place", "rb_shard_emit", "rb_shard_move", "rb_shard_see", "rb_shard_near", "rb_shard_apply")
# name -> (numbers per bond or shard, type)
PER_BOND = {"n": (1, np.int32), "facet": (4, np.float32), "bond_kind": (1, np.int32), "first": (1, np.uint32)}
PER_SHARD = {"x": (3, np.float32), "v": (3, np.float32), "r": (1, np.float32), "q": (4, np.float32), "w": (3, np.float32),
             "rho": (1, np.float32), "quiet": (1, np.float32), "move": (6, np.float32), "gx": (3, np.float32),
             "state": (1, np.int32), "host": (1, np.int32), "kind": (1, np.int32)}
POINTERS = "n facet bond_kind x v r q w rho quiet move gx state host kind count first".split()
INFO = struct.Struct(f"<{len(POINTERS) + 1}Q3if")
STATE = "x v r q w rho quiet state host kind".split()
MOST = 200_000  # shards in a scene; a scene asking for more gets fewer per crack
PILE_EVERY = 4  # substeps between looks at the neighbours in a pile

PILE_ROUNDS = 4  # rounds of pushing apart at each look


def sizes(piece: float) -> tuple[float, float]:
    """Smallest and largest shard radius [m] of cracks between pieces of size ``piece``."""
    hi = float(np.clip(0.09 * piece, 0.004, 0.03))
    return max(0.14 * hi, 0.0015), hi


class RigidShards:
    def __init__(self, core, n, facet, kind, seed: int = 0, room: int = 0, largest: float = 0.0):
        """``n`` shards per bond, ``facet`` (bonds, 4) and ``kind`` as in the shader. ``room``: for how many in all;
        ``largest``: the biggest radius [m] cracks to come may give."""
        n = np.asarray(n, float)
        self.thin = min(1.0, MOST / max(n.sum(), 1.0))
        n = n * self.thin
        n = np.floor(n).astype(np.int32)
        self.core, self.dev, self.nbond = core, core.dev, len(n)
        self.capacity = max(int(max(room, n.sum())), 1)
        self.k = Kernels.get(core.rp, "rigid_shards.slang", ENTRIES)
        self.b = {}
        for name, a in (("n", n), ("facet", facet), ("bond_kind", kind), ("first", np.zeros(len(n)))):
            a = np.ascontiguousarray(np.asarray(a, PER_BOND[name][1])).ravel()
            self.b[name] = buffer(self.dev, max(16, a.nbytes), a)
        for name, (w, t) in PER_SHARD.items():
            self.b[name] = buffer(self.dev, max(16, 4 * w * self.capacity), np.zeros(max(4, w * self.capacity), t))
        self.b["count"] = buffer(self.dev, 16, np.zeros(4, np.int32))
        self.cell = 2.0 * float(np.max(np.asarray(facet, float).reshape(-1, 4)[:, 2], initial=max(0.004, largest)))
        side = 64 if self.capacity > 20000 else 32
        self.grid = HashGrid(core.rp, side, side, side, self.capacity)
        self.info = buffer(self.dev, INFO.size, np.frombuffer(INFO.pack(
            *[self.b[k].device_address for k in POINTERS], self.grid.info.device_address, self.nbond, self.capacity, int(seed),
            self.cell), np.uint8).copy())
        self.ckpt = np.zeros(0, np.uint8)
        core.shards = self
        core.want_bvh()
        core.touch()

    def record(self, rec, go, step: int) -> None:
        """A substep of the shards, the bodies' own done. ``go(kernel, threads)`` dispatches with the solver's push."""
        n = self.capacity
        go(self.k["rb_shard_place"], 1)
        go(self.k["rb_shard_emit"], self.nbond)
        go(self.k["rb_shard_move"], n)
        if step % PILE_EVERY == 0:
            go(self.k["rb_shard_see"], n)
            self.grid.record_build(rec, self.b["gx"], n, self.cell)
            for _ in range(PILE_ROUNDS):
                go(self.k["rb_shard_near"], n)
                go(self.k["rb_shard_apply"], n)

    SAVED = (*STATE, "count")  # what a step changes

    def set_bonds(self, n, facet, kind) -> None:
        """What each bond's crack gives, once pieces broke again (as many bonds as there is room for)."""
        n = np.floor(np.asarray(n, float) * self.thin)
        for name, a in (("n", n), ("facet", facet), ("bond_kind", kind)):
            self._write(name, np.asarray(a, PER_BOND[name][1]))

    def rehost(self, moved: dict, x: np.ndarray, q: np.ndarray) -> None:
        """Shards waiting in the cracks of pieces that broke up wait on their nearest part. ``moved``: body -> (its
        parts, where they are); ``x``, ``q``: the bodies' poses."""
        state, host = self._read("state"), self._read("host")
        on = np.isin(host, list(moved)) & (state > 0)
        if not on.any():
            return
        at = self._read("x")
        for p, (kids, kx) in moved.items():
            i = np.flatnonzero(on & (host == p) & (state == 3))
            if not len(i):
                continue
            turn = q[p] / np.linalg.norm(q[p])
            t = 2.0 * np.cross(turn[:3], at[i])
            world = x[p] + at[i] + turn[3] * t + np.cross(turn[:3], t)
            to = np.argmin(np.linalg.norm(world[:, None] - kx[None], axis=2), axis=1)
            d = world - kx[to]
            t = 2.0 * np.cross(-turn[:3], d)
            at[i], host[i] = d + turn[3] * t + np.cross(-turn[:3], t), kids[to]
        lying = on & (state != 3)
        host[lying] = -1
        state[lying & (state == 2)] = 1
        self._write("x", at)
        self._write("host", host)
        self._write("state", state)

    def _read(self, name: str) -> np.ndarray:
        w, t = PER_SHARD.get(name) or PER_BOND.get(name) or (1, np.int32)
        a = np.asarray(fetch(self.dev, self.b[name]), np.uint8).ravel().view(t).copy()
        return a.reshape(-1, w) if w > 1 else a

    def _write(self, name: str, a: np.ndarray) -> None:
        raw = np.zeros(self.b[name].size, np.uint8)
        a = np.ascontiguousarray(a).ravel().view(np.uint8)
        raw[: a.nbytes] = a
        self.b[name].copy_from_numpy(raw)

    def reset(self) -> None:
        for name in (*STATE, "count"):
            self._write(name, np.zeros(0))

    def before_checkpoint(self) -> None:
        count = self._read("count")
        c = int(count[0])
        self.ckpt = np.concatenate([count[:4].view(np.uint8)] + [self._read(n)[:c].copy().ravel().view(np.uint8) for n in STATE])

    def after_restore(self) -> None:
        if not len(self.ckpt):
            return
        blob = np.ascontiguousarray(self.ckpt, np.uint8).ravel()
        self._write("count", blob[:16])
        c, off = int(blob[:4].copy().view(np.int32)[0]), 16
        for name in STATE:
            size = 4 * c * PER_SHARD[name][0]
            self._write(name, blob[off:off + size])
            off += size

    def _out(self) -> np.ndarray:
        s = self._read("state")[: self.capacity]
        return (s == 1) | (s == 2)

    def chunks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions (N, 3), radii (N,) and velocities of the shards that are out of their cracks."""
        m = self._out()
        c = self.capacity
        return self._read("x")[:c][m], self._read("r")[:c][m], self._read("v")[:c][m]

    def turns(self) -> tuple[np.ndarray, np.ndarray]:
        m = self._out()
        return self._read("q")[: self.capacity][m], self._read("kind")[: self.capacity][m]

    def ids(self) -> np.ndarray:
        """Each one's number, the same all through a shot."""
        return np.flatnonzero(self._out())

    def dust(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)

    def counts(self) -> dict:
        s = self._read("state")[: self.capacity]
        return {"chunks": int(((s == 1) | (s == 2)).sum()), "resting": int((s == 2).sum()), "in_cracks": int((s == 3).sum()), "dust": 0}
