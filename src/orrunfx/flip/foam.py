# SPDX-License-Identifier: GPL-3.0-or-later
"""Foam, bubbles and fine spray on a ``FlipCore``'s water (docs/LIQUID.md "Foam", simkit/shaders/flip.slang ``fw_*``).

A layer the water carries and does not feel, after Ihmsen, Akinci, Akinci and Teschner (2012): air goes in where the
flow shears hard next to the surface and where droplets land; what is made is spray in the air, foam at the surface and
bubbles inside, by the water round it at each step. Call ``step(dt)`` after each ``core.run(dt)``.
"""

from __future__ import annotations

import struct

import numpy as np

from ..simkit.prims import Kernels, Scan, buffer
from .core import CHUNK

ENTRIES = ("fw_emit", "fw_move", "fw_pack", "fw_new", "fw_count")
WIDTH = 8  # floats per particle: x, v, seconds left, -
SHEAR = (0.3, 1.5)  # m/s across a cell: where air starts to go in, and where all it can does
SPEED = (0.6, 4.0)  # m/s: the same for the water's own speed (falling water starts to trap air near 1 m/s)
RATE = 60.0  # per second and water particle at full shear and speed, ``amount`` 1
RISE = 0.25  # m/s: how fast millimetre bubbles rise in water
KINDS = ("spray", "foam", "bubbles")


class Foam:
    """``amount`` scales how many are made, ``life`` [s] is how long foam and fine spray last (half to one and a half
    times it, each its own), ``cap`` the most there can be (more are turned away, ``turned_away``).
    ``speed`` [m/s]: slower water makes none. ``rise`` [m/s]: how fast bubbles come up."""

    def __init__(self, core, amount: float = 1.0, life: float = 3.0, cap: int = 200_000,
                 speed: float = SPEED[0], rise: float = RISE):
        self.core, self.amount, self.life, self.cap = core, float(amount), float(life), max(int(cap), 64)
        self.speed, self.rise = float(speed), float(rise)
        if not (self.amount >= 0 and self.life > 0):
            raise ValueError("foam: amount cannot be negative and its life must be more than 0")
        dev, rp = core.dev, core.rp
        self.k = Kernels.get(rp, "flip.slang", ENTRIES)
        self.bufs = {"a": buffer(dev, 4 * WIDTH * self.cap), "b": buffer(dev, 4 * WIDTH * self.cap)}
        for name, m in (("keep", self.cap), ("keep_sum", self.cap), ("count", 8)):
            self.bufs[name] = buffer(dev, 4 * m)
        core.bufs["foam_info"] = buffer(dev, 128)  # (the water's own info block points at it)
        core._write_info()
        self.scan_keep = Scan(rp, self.cap)
        self._fit(max(core.n, 1))
        self.ckpt = np.zeros((0, WIDTH), np.float32)
        self.reset()

    def _fit(self, n: int) -> None:
        """Room for what ``n`` water particles make."""
        for name in ("born", "born_sum"):
            self.bufs[name] = buffer(self.core.dev, 4 * n)
        self.scan_born, self.room = Scan(self.core.rp, n), n

    def reset(self) -> None:
        self.calls = 0
        self._set(np.zeros((0, WIDTH), np.float32))

    def _set(self, rows: np.ndarray) -> None:
        self.n = len(rows)
        self.kinds = dict.fromkeys(KINDS, 0)
        self.turned_away = self.made = 0
        if self.n:
            full = np.zeros((self.cap, WIDTH), np.float32)
            full[: self.n] = rows
            self.bufs["a"].copy_from_numpy(full.view(np.uint8).ravel())
        self.bufs["count"].copy_from_numpy(np.array([self.n] + [0] * 7, np.uint32).view(np.uint8))

    def _write_info(self) -> None:
        b = self.bufs
        raw = struct.pack("<7Q2i8f", *[b[k].device_address for k in ("a", "b", "keep", "keep_sum", "born", "born_sum",
                                                                     "count")],
                          self.cap, self.calls, RATE * self.amount, self.life, *SHEAR, self.speed, self.speed * SPEED[1] / SPEED[0],
                          self.rise, 0.0)
        self.core.bufs["foam_info"].copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    def step(self, dt: float) -> None:
        """Move the layer ``dt`` on, over the water as its last ``run`` left it."""
        c = self.core
        if c.n == 0:
            return
        if c.n > self.room:  # (open water makes room for more as its patches grow)
            self._fit(c.n)
        self._write_info()
        rec = c.rp.record()

        def go(kernel, count, off=0):
            chunks = range(0, max(count, 1), CHUNK)
            for o in chunks:
                rec.dispatch(self.k[kernel], min(CHUNK, count - o), c._push(dt, o + off), barrier=o == chunks[-1])

        go("fw_count", 1)
        go("fw_emit", c.n)
        go("fw_move", self.cap)
        self.scan_keep.record(rec, self.bufs["keep"], self.bufs["keep_sum"], self.cap)
        self.scan_born.record(rec, self.bufs["born"], self.bufs["born_sum"], c.n)
        go("fw_pack", self.cap)
        go("fw_new", c.n)
        go("fw_count", 1, 1)
        rec.end()
        rec.submit()
        got = self.bufs["count"].to_numpy().view(np.uint32)
        rec.free()
        self.bufs["a"], self.bufs["b"] = self.bufs["b"], self.bufs["a"]
        self.n, self.turned_away, self.made = int(got[0]), int(got[4]), int(got[5])
        self.kinds = {k: int(got[1 + i]) for i, k in enumerate(KINDS)}
        self.calls += 1

    def read(self) -> np.ndarray:
        """(n, 8): place, velocity, seconds left, what it is now (1 spray, 2 foam, 3 a bubble; 0 new)."""
        return self.bufs["a"].to_numpy().view(np.float32)[: WIDTH * self.n].reshape(-1, WIDTH).copy()

    def positions(self, spray: bool = True, bubbles: bool = True) -> np.ndarray:
        a = self.read()
        kind = a[:, 7]
        return a[(spray | (kind != 1)) & (bubbles | (kind != 3)), :3]

    def before_checkpoint(self) -> None:
        self.ckpt = self.read()

    def after_restore(self) -> None:
        self._fit(max(self.core.n, 1))  # (``room`` is the saved run's, the buffers are this one's)
        self._set(self.ckpt)
