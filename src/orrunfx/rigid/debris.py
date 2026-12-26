# SPDX-License-Identifier: GPL-3.0-or-later
"""Debris chunks and dust for the rigid solver (rb_debris_* in shaders/rigid.slang), stepped with the bodies: small
fragments and dust points thrown out where a bond breaks. They do not push the pieces back."""

from __future__ import annotations

import struct

import numpy as np

from ..simkit.prims import buffer
from ..simkit.readback import fetch

POINTERS = "n_chunks n_dust size cx cv cr alive dx dv age count first cq cw kind bond_kind pit".split()
INFO = struct.Struct(f"<{len(POINTERS)}Q4i4f4f")
STATE = "cx cv cr alive cq cw kind dx dv age count".split()


class RigidDebris:
    def __init__(self, core, n_chunks, n_dust, chunk_size, floor_z: float, seed: int = 0, chunk_capacity: int = 20000,
                                 dust_capacity: int = 100000, dust_life: float = 4.0, kind=None, pit=None):
        """``pit``: the hole in the floor that fissured ground lies in (destruction.build.Pit), or None."""
        n = len(n_chunks)
        self.core, self.life = core, float(dust_life)
        self.chunk_capacity, self.dust_capacity = int(chunk_capacity), int(dust_capacity)
        nc, nd = self.chunk_capacity, self.dust_capacity
        self.dev = core.dev
        make = lambda a, t: buffer(core.dev, max(16, np.asarray(a, t).nbytes), np.asarray(a, t).ravel())  # noqa: E731
        self.b = {"n_chunks": make(n_chunks, np.int32), "n_dust": make(n_dust, np.int32), "size": make(chunk_size, np.float32),
                  "cx": make(np.zeros(3 * nc), np.float32), "cv": make(np.zeros(3 * nc), np.float32),
                  "cr": make(np.zeros(nc), np.float32), "alive": make(np.zeros(nc), np.int32),
                  "dx": make(np.zeros(3 * nd), np.float32), "dv": make(np.zeros(3 * nd), np.float32),
                  "age": make(-np.ones(nd), np.float32), "count": make(np.zeros(4), np.int32),
                  "first": make(np.zeros(2 * n), np.uint32),
                  "cq": make(np.zeros(4 * nc), np.float32), "cw": make(np.zeros(3 * nc), np.float32),
                  "kind": make(np.zeros(nc), np.int32),
                  "bond_kind": make(np.zeros(n) if kind is None else kind, np.int32)}  # fmt: skip
        edges = [np.zeros((0, 4))]  # of the hole's outlines: the normal out of it (x, y), where it is, which outline
        for i, o in enumerate(pit.outlines if pit is not None else ()):
            e = np.roll(o, -1, 0) - o
            out = np.stack([e[:, 1], -e[:, 0]], 1) / np.maximum(np.linalg.norm(e, axis=1), 1e-12)[:, None]
            edges.append(np.column_stack([out, (out * o).sum(1), np.full(len(o), i)]))
        self.b["pit"] = make(np.concatenate(edges), np.float32)
        raw = INFO.pack(*[self.b[k].device_address for k in POINTERS], n, nc, nd, int(seed), *core.gravity, float(floor_z),
                        self.life, float(pit.bottom) if pit is not None else 0.0, float(sum(map(len, edges))), 0.0)  # fmt: skip
        self.info = buffer(core.dev, INFO.size, np.frombuffer(raw, np.uint8).copy())
        self.ckpt = np.zeros(0, np.uint8)
        core.debris = self
        core.touch()

    def set_bonds(self, n_chunks, n_dust, size, kind) -> None:
        """What each bond's crack gives, once pieces broke again."""
        for name, a, t in (("n_chunks", n_chunks, np.int32), ("n_dust", n_dust, np.int32), ("size", size, np.float32),
                           ("bond_kind", kind, np.int32)):
            self._write(name, np.asarray(a, t))

    SAVED = STATE  # what a step changes

    def _read(self, name: str, dtype=np.float32) -> np.ndarray:
        return np.asarray(fetch(self.dev, self.b[name]), np.uint8).ravel().view(dtype).copy()

    def _write(self, name: str, a: np.ndarray) -> None:
        self.b[name].copy_from_numpy(a.view(np.uint8).ravel().copy())

    def reset(self) -> None:
        for name in STATE:
            self._write(name, np.full(self.b[name].size // 4, -1.0 if name == "age" else 0.0, np.float32))

    def _used(self, count: np.ndarray) -> dict[str, int]:
        """Numbers in use in each pool (they fill from the front until they are full)."""
        c, d = min(int(count[0]), self.chunk_capacity), min(int(count[1]), self.dust_capacity)
        return {"cx": 3 * c, "cv": 3 * c, "cr": c, "alive": c, "cq": 4 * c, "cw": 3 * c, "kind": c,
                "dx": 3 * d, "dv": 3 * d, "age": d, "count": 4}

    def before_checkpoint(self) -> None:
        used = self._used(self._read("count", np.int32))
        self.ckpt = np.concatenate([self._read(n, np.uint8)[: 4 * used[n]] for n in reversed(STATE)])  # count first

    def after_restore(self) -> None:
        if not len(self.ckpt):
            return
        self.reset()
        blob = np.ascontiguousarray(self.ckpt, np.uint8).ravel()
        used, off = self._used(blob[:16].copy().view(np.int32)), 0
        for name in reversed(STATE):
            full = self._read(name, np.uint8)
            n = 4 * used[name]
            full[:n] = blob[off:off + n]
            self._write(name, full)
            off += n

    def chunks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions (N, 3), radii (N,) and velocities of the chunks thrown so far."""
        alive = self._read("alive", np.int32)[: self.chunk_capacity] > 0
        return self._read("cx").reshape(-1, 3)[alive], self._read("cr")[alive], self._read("cv").reshape(-1, 3)[alive]

    def turns(self) -> tuple[np.ndarray, np.ndarray]:
        """Each chunk's rotation (N, 4; x, y, z, w) and the index of the breakable it came off, in ``chunks`` order."""
        alive = self._read("alive", np.int32)[: self.chunk_capacity] > 0
        return self._read("cq").reshape(-1, 4)[alive], self._read("kind", np.int32)[alive]

    def dust(self) -> tuple[np.ndarray, np.ndarray]:
        """Positions (N, 3) of live dust and their age as a share of the dust's life (0 new, 1 gone)."""
        age = self._read("age")
        live = (age >= 0) & (age <= self.life)
        return self._read("dx").reshape(-1, 3)[live], age[live] / self.life

    def counts(self) -> dict:
        alive, age = self._read("alive", np.int32), self._read("age")
        return {"chunks": int((alive > 0).sum()), "resting": int((alive == 2).sum()),
                "dust": int(((age >= 0) & (age <= self.life)).sum())}
